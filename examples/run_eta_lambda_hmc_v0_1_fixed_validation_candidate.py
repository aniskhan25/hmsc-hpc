"""HMC candidate chains for `neural_hmsc_eta_lambda_hmc_v0_1` Fixed
Validation
(`docs/neural_hmsc_eta_lambda_hmc_v0_1_fixed_validation_plan_2026-09-20.md`,
stage 3).

Runs the augmented-sampler harness (`move_mode="hmc"`) across the real
`27` fixed-validation contexts, `8` chains/context (matching the
predecessor's own doubled-from-4 convention for this specific slow-
mixing block), at the same `15000`-sweep/chain budget
(`5000` transient + `1000` samples x `10` thin) Milestone 0's own
`classical_gibbs` baseline used -- same model scope, same budget, only
the sampler differs, for a direct efficiency comparison.

HMC configuration (`num_leapfrog_steps`, `hmc_initial_step_size`,
`hmc_adaptation_fraction`) starts from the disposable gate's calibrated
values (`docs/neural_hmsc_eta_lambda_hmc_v0_1_disposable_gate_result_2026-09-20.md`)
-- not assumed final; this script's own per-context acceptance-rate
output is checked against the Fixed Validation plan's healthy range
(`[0.30, 0.95]`) so a real-scale drift is caught, not silently ignored.

Opens `fixed_validation_contexts` (`850200001`-`850200027`, shared with
the gold-standard generation script) and `fixed_validation_teacher_chain_seeds`
(`850300001`-`850300216`) -- the candidate's own chains (not "teacher"
data in the training sense; this protocol trains nothing, see that
block's role_rules in the seed audit).

Eta/Lambda samples are saved per (context, chain) as compressed
`.npz` files under `--workdir` (the augmented harness has no built-in
posterior.h5 writer, unlike `HmscModel.sample()`'s native path) --
consumed by the separate scoring script.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pyhmsc import HmscModel
from pyhmsc.neural.eta_lambda_augmented_sampler import run_augmented_gibbs_sampler
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset
from hmsc.utils.export_native_utils import load_native_params

N_SITES = 100
N_SPECIES = 30
SIMULATOR_N_FACTORS = 2
N_FACTORS = 4
N_CHAINS = 8

FIXED_VALIDATION_CONTEXTS = list(range(850200001, 850200028))  # 27, shared with gold-standard generation
CANDIDATE_CHAIN_SEEDS = list(range(850300001, 850300217))  # 27 x 8

# Matches Milestone 0's own classical_gibbs baseline budget exactly
# (docs/neural_hmsc_targeted_block_v0_1_diagnostic_rerun_2026-09-07.json)
# for a direct, like-for-like efficiency comparison.
SWEEP_TRANSIENT = 5000
SWEEP_SAMPLES = 1000
SWEEP_THIN = 10

NUM_LEAPFROG_STEPS = 10
HMC_INITIAL_STEP_SIZE = 0.01
HMC_ADAPTATION_FRACTION = 0.8
HEALTHY_ACCEPTANCE_RANGE = (0.30, 0.95)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-seeds", type=str, default=None,
                         help="Comma-separated override for FIXED_VALIDATION_CONTEXTS "
                              "(e.g. a single seed, to let each context run as its own parallel job).")
    parser.add_argument("--workdir", type=Path,
                         default=Path("/private/tmp/eta_lambda_hmc_v0_1_fixed_validation_candidate"))
    parser.add_argument("--report", type=Path,
                         default=Path("docs/neural_hmsc_eta_lambda_hmc_v0_1_fixed_validation_candidate_2026-09-20.json"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    context_seeds = (
        [int(s) for s in args.context_seeds.split(",")] if args.context_seeds else FIXED_VALIDATION_CONTEXTS
    )
    args.workdir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "protocol": "neural_hmsc_eta_lambda_hmc_v0_1",
        "stage": "fixed_validation_candidate",
        "context_seeds": context_seeds,
        "n_chains": N_CHAINS,
        "sweep_transient": SWEEP_TRANSIENT, "sweep_samples": SWEEP_SAMPLES, "sweep_thin": SWEEP_THIN,
        "total_sweeps": SWEEP_TRANSIENT + SWEEP_SAMPLES * SWEEP_THIN,
        "num_leapfrog_steps": NUM_LEAPFROG_STEPS,
        "hmc_initial_step_size": HMC_INITIAL_STEP_SIZE,
        "hmc_adaptation_fraction": HMC_ADAPTATION_FRACTION,
        "healthy_acceptance_range": list(HEALTHY_ACCEPTANCE_RANGE),
        "n_sites": N_SITES, "n_species": N_SPECIES, "n_factors": N_FACTORS,
        "contexts": [],
    }

    for context_seed in context_seeds:
        context_index = (
            FIXED_VALIDATION_CONTEXTS.index(context_seed) if context_seed in FIXED_VALIDATION_CONTEXTS else 0
        )
        chain_seeds = CANDIDATE_CHAIN_SEEDS[context_index * N_CHAINS: (context_index + 1) * N_CHAINS]

        dataset = simulate_spatial_latent_effect_dataset(
            n_sites=N_SITES, n_species=N_SPECIES, n_factors=SIMULATOR_N_FACTORS,
            distribution="probit", seed=context_seed,
        )
        with TemporaryDirectory() as tmp:
            model = HmscModel(
                Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
                study_design=dataset.study_design,
                random_levels={
                    "plot": {
                        "column": "plot", "type": "spatial_full",
                        "coords": ["xcoord", "ycoord"], "nf": N_FACTORS,
                        "nfMin": N_FACTORS, "nfMax": N_FACTORS,
                    }
                },
            )
            compiled = model.compile(Path(tmp) / "compiled", chains=1)
            modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
                load_native_params(compiled.init_json)
            )

            context_dir = args.workdir / f"context_{context_seed}"
            context_dir.mkdir(parents=True, exist_ok=True)

            eta_chains, lambda_chains = [], []
            acceptance_rates, final_step_sizes = [], []
            any_nf_mismatch = None
            t0 = time.time()
            for chain_index, chain_seed in enumerate(chain_seeds):
                chain_t0 = time.time()
                samples = run_augmented_gibbs_sampler(
                    initParList[0], modelDims, modelData, priorHyperparams, rLHyperparams,
                    num_samples=SWEEP_SAMPLES, sample_burnin=SWEEP_TRANSIENT, sample_thining=SWEEP_THIN,
                    move_mode="hmc", expected_nf=N_FACTORS, on_nf_mismatch="fallback_to_classical",
                    num_leapfrog_steps=NUM_LEAPFROG_STEPS, hmc_initial_step_size=HMC_INITIAL_STEP_SIZE,
                    hmc_adaptation_fraction=HMC_ADAPTATION_FRACTION,
                    dtype=np.float64, rng_seed=chain_seed, verbose=0,
                )
                chain_wall_clock = time.time() - chain_t0
                if samples["nf_mismatch"] is not None:
                    any_nf_mismatch = samples["nf_mismatch"]
                    print(f"context {context_seed} chain {chain_index}: nf_mismatch={any_nf_mismatch}, skipping", flush=True)
                    continue

                eta_chains.append(samples["Eta"])
                lambda_chains.append(samples["Lambda"])
                hmc_log = samples["hmc_log"]
                accepted = np.array(hmc_log["accepted"])
                in_adapt = np.array(hmc_log["in_adaptation_phase"])
                stable_acceptance = float(accepted[~in_adapt].mean()) if (~in_adapt).any() else float("nan")
                acceptance_rates.append(stable_acceptance)
                final_step_sizes.append(float(hmc_log["step_size"][-1]))

                np.savez_compressed(
                    context_dir / f"chain_{chain_index}.npz",
                    Eta=samples["Eta"], Lambda=samples["Lambda"],
                )
                print(f"context {context_seed} chain {chain_index} (seed {chain_seed}): "
                      f"stable acceptance={stable_acceptance:.4f}, wall_clock={chain_wall_clock:.1f}s", flush=True)
            total_wall_clock = time.time() - t0

            context_result = {
                "context_seed": context_seed,
                "chain_seeds": chain_seeds,
                "any_nf_mismatch": any_nf_mismatch,
                "wall_clock_seconds": total_wall_clock,
                "workdir": str(context_dir),
            }
            if any_nf_mismatch is None:
                mean_acceptance = float(np.mean(acceptance_rates))
                healthy = HEALTHY_ACCEPTANCE_RANGE[0] <= mean_acceptance <= HEALTHY_ACCEPTANCE_RANGE[1]
                context_result.update({
                    "acceptance_rates": acceptance_rates,
                    "mean_acceptance": mean_acceptance,
                    "acceptance_healthy": healthy,
                    "final_step_sizes": final_step_sizes,
                })
                print(f"context {context_seed}: mean_acceptance={mean_acceptance:.4f} "
                      f"healthy={healthy} total_wall_clock={total_wall_clock:.1f}s", flush=True)

            report["contexts"].append(context_result)
            args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    valid_contexts = [c for c in report["contexts"] if c.get("any_nf_mismatch") is None]
    report["summary"] = {
        "n_contexts_run": len(report["contexts"]),
        "n_contexts_valid": len(valid_contexts),
        "n_contexts_nf_mismatch": sum(1 for c in report["contexts"] if c.get("any_nf_mismatch") is not None),
        "n_contexts_acceptance_healthy": sum(1 for c in valid_contexts if c["acceptance_healthy"]),
    }
    report["explicit_non_claims"] = (
        "This stage generates the HMC candidate's own chains only. It does not itself score "
        "parity or efficiency gates -- that is the scoring stage, which compares these against "
        "the gold-standard reference and the Milestone 0 classical_gibbs baseline."
    )
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    print(f"\nwrote {args.report}")


if __name__ == "__main__":
    main()
