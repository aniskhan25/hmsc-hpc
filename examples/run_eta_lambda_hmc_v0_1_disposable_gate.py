"""Disposable gate for `neural_hmsc_eta_lambda_hmc_v0_1`
(`docs/neural_hmsc_eta_lambda_hmc_v0_1_preregistration_2026-09-19.md`
stage 2): small-scale correctness validation, not training -- there is
no proposal network to train for this candidate.

Two real correctness properties are checked, per context:

1. **Stationarity / no-drift.** Does inserting the HMC move change the
   classical sampler's own marginal posterior? For each context, `4`
   chains run classical-Gibbs-only and `4` chains run classical-Gibbs
   plus the HMC move, all from the same compiled model. The induced
   `Eta @ Lambda` effect's posterior mean is compared *within* the
   classical-only group (chain-to-chain discrepancy -- the baseline
   level of ordinary MCMC noise) and *between* the two groups
   (classical-only mean vs classical+HMC mean). If the HMC move
   preserves the target distribution, the between-group discrepancy
   should not be systematically larger than the within-group baseline.
2. **Step-size / acceptance-rate behavior**, measured (not assumed) at
   a real (not tiny-fixture) sweep scale, to bound Fixed Validation's
   `num_leapfrog_steps`/`hmc_initial_step_size` configuration.

Opens `hmc_disposable_gate_contexts` (`850000001`-`850000008`) for the
`8` shared per-context datasets, and
`hmc_disposable_gate_reference_chain_seeds` (`850100001`-`850100032`,
`8` contexts x `4` chains) for the classical-only reference chains
specifically (the name this protocol's seed audit already gave that
block). The classical+HMC candidate chains use non-ledger seeds
(deterministic small integers, distinct per context/chain) --
deliberately different seeds from the reference chains for the same
reason the augmented-sampler's own original validation used different
seeds for its two compared runs: this checks the two conditions target
the same distribution, not that they consume randomness identically.
This is a disposable, throwaway diagnostic (explicitly not a claim
requiring ledger-protected data), so only the shared dataset identity
and the reference-chain block need ledger provenance.

Runs on LUMI's CPU partition (`small`), not `small-g`: a real local
timing measurement (20 sites/10 species/nf=4, this scale) found
~0.09s/sweep classical-only and ~0.18s/sweep classical+HMC -- already
cheap, so GPU is not needed for this correctness-focused stage. GPU is
reserved for consideration at Fixed Validation, where scale and a real
efficiency comparison make it more likely to matter.

Intended to run on LUMI (not local): see
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_augmented_sampler_validation_2026-09-14.md`'s
"In-Process `.compile()` Poisons Later Wishart Sampling" finding
(macOS/ARM64-specific, not expected to recur on LUMI).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pyhmsc import HmscModel
from pyhmsc.neural.eta_lambda_augmented_sampler import run_augmented_gibbs_sampler
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset
from hmsc.utils.export_native_utils import load_native_params

N_SITES = 20
N_SPECIES = 10
SIMULATOR_N_FACTORS = 2
N_FACTORS = 4

DISPOSABLE_GATE_CONTEXTS = list(range(850000001, 850000009))  # 8 contexts
DISPOSABLE_GATE_REFERENCE_CHAIN_SEEDS = list(range(850100001, 850100033))  # 8 x 4
N_CHAINS = 4

# Non-ledger, deterministic per (context_index, chain_index) -- see
# module docstring for why the candidate side deliberately does not
# reuse the reference chains' own seeds.
CANDIDATE_SEED_BASE = 900

SWEEP_BURNIN = 3000
SWEEP_SAMPLES = 1000
SWEEP_THIN = 1

NUM_LEAPFROG_STEPS = 10
HMC_INITIAL_STEP_SIZE = 0.01
HMC_ADAPTATION_FRACTION = 0.8


def _induced_effect_posterior_mean(eta_chain: np.ndarray, lambda_chain: np.ndarray) -> np.ndarray:
    n_draws = eta_chain.shape[0]
    half = n_draws // 2
    induced = np.einsum("dsf,dfk->dsk", eta_chain[half:], lambda_chain[half:])
    return induced.mean(axis=0)


def _relative_discrepancy(a: np.ndarray, b: np.ndarray) -> float:
    norm_reference = np.linalg.norm(a)
    return float(np.linalg.norm(a - b) / max(norm_reference, 1e-8))


def _run_chain(initParList0, modelDims, modelData, priorHyperparams, rLHyperparams, *, seed, use_hmc):
    kwargs = dict(
        num_samples=SWEEP_SAMPLES, sample_burnin=SWEEP_BURNIN, sample_thining=SWEEP_THIN,
        expected_nf=N_FACTORS, on_nf_mismatch="fallback_to_classical",
        dtype=np.float64, rng_seed=seed, verbose=0,
    )
    if use_hmc:
        kwargs.update(
            move_mode="hmc", num_leapfrog_steps=NUM_LEAPFROG_STEPS,
            hmc_initial_step_size=HMC_INITIAL_STEP_SIZE, hmc_adaptation_fraction=HMC_ADAPTATION_FRACTION,
        )
    return run_augmented_gibbs_sampler(
        initParList0, modelDims, modelData, priorHyperparams, rLHyperparams, **kwargs
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-seeds", type=str, default=None,
                         help="Comma-separated override for DISPOSABLE_GATE_CONTEXTS "
                              "(e.g. a single seed, to let each context run as its own parallel job).")
    parser.add_argument("--report", type=Path,
                         default=Path("docs/neural_hmsc_eta_lambda_hmc_v0_1_disposable_gate_2026-09-20.json"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    context_seeds = (
        [int(s) for s in args.context_seeds.split(",")] if args.context_seeds else DISPOSABLE_GATE_CONTEXTS
    )

    report = {
        "protocol": "neural_hmsc_eta_lambda_hmc_v0_1",
        "stage": "disposable_gate",
        "context_seeds": context_seeds,
        "n_chains_per_context": N_CHAINS,
        "sweep_burnin": SWEEP_BURNIN,
        "sweep_samples": SWEEP_SAMPLES,
        "sweep_thin": SWEEP_THIN,
        "num_leapfrog_steps": NUM_LEAPFROG_STEPS,
        "hmc_initial_step_size": HMC_INITIAL_STEP_SIZE,
        "hmc_adaptation_fraction": HMC_ADAPTATION_FRACTION,
        "n_sites": N_SITES, "n_species": N_SPECIES, "n_factors": N_FACTORS,
        "contexts": [],
    }

    for context_seed in context_seeds:
        context_index = DISPOSABLE_GATE_CONTEXTS.index(context_seed) if context_seed in DISPOSABLE_GATE_CONTEXTS else 0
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

            classical_eta, classical_lambda = [], []
            hmc_eta, hmc_lambda = [], []
            hmc_acceptance_rates, hmc_final_step_sizes = [], []
            any_nf_mismatch = None

            for chain_idx in range(N_CHAINS):
                reference_seed = DISPOSABLE_GATE_REFERENCE_CHAIN_SEEDS[context_index * N_CHAINS + chain_idx]
                candidate_seed = CANDIDATE_SEED_BASE + context_index * N_CHAINS + chain_idx

                classical_samples = _run_chain(
                    initParList[0], modelDims, modelData, priorHyperparams, rLHyperparams,
                    seed=reference_seed, use_hmc=False,
                )
                classical_eta.append(classical_samples["Eta"])
                classical_lambda.append(classical_samples["Lambda"])

                hmc_samples = _run_chain(
                    initParList[0], modelDims, modelData, priorHyperparams, rLHyperparams,
                    seed=candidate_seed, use_hmc=True,
                )
                if hmc_samples["nf_mismatch"] is not None:
                    any_nf_mismatch = hmc_samples["nf_mismatch"]
                    continue
                hmc_eta.append(hmc_samples["Eta"])
                hmc_lambda.append(hmc_samples["Lambda"])
                hmc_log = hmc_samples["hmc_log"]
                accepted = np.array(hmc_log["accepted"])
                in_adapt = np.array(hmc_log["in_adaptation_phase"])
                stable_acceptance = float(accepted[~in_adapt].mean()) if (~in_adapt).any() else float("nan")
                hmc_acceptance_rates.append(stable_acceptance)
                hmc_final_step_sizes.append(float(hmc_log["step_size"][-1]))

                print(f"context {context_seed} chain {chain_idx}: "
                      f"stable-phase acceptance={stable_acceptance:.4f}, "
                      f"final step_size={hmc_final_step_sizes[-1]:.5f}", flush=True)

            context_result = {
                "context_seed": context_seed,
                "any_nf_mismatch": any_nf_mismatch,
            }
            if any_nf_mismatch is None and len(hmc_eta) == N_CHAINS:
                classical_means = [
                    _induced_effect_posterior_mean(classical_eta[c], classical_lambda[c]) for c in range(N_CHAINS)
                ]
                hmc_means = [
                    _induced_effect_posterior_mean(hmc_eta[c], hmc_lambda[c]) for c in range(N_CHAINS)
                ]
                classical_pooled_mean = np.mean(classical_means, axis=0)
                hmc_pooled_mean = np.mean(hmc_means, axis=0)

                within_classical = [
                    _relative_discrepancy(classical_pooled_mean, classical_means[c]) for c in range(N_CHAINS)
                ]
                between_group = _relative_discrepancy(classical_pooled_mean, hmc_pooled_mean)

                context_result.update({
                    "within_classical_max_discrepancy": float(np.max(within_classical)),
                    "within_classical_discrepancy": within_classical,
                    "between_group_discrepancy": between_group,
                    "no_drift": bool(between_group <= max(within_classical) * 1.5),
                    "hmc_stable_acceptance_rates": hmc_acceptance_rates,
                    "hmc_final_step_sizes": hmc_final_step_sizes,
                })
                print(f"context {context_seed}: within-classical max discrepancy="
                      f"{context_result['within_classical_max_discrepancy']:.4f}, "
                      f"between-group discrepancy={between_group:.4f}, "
                      f"no_drift={context_result['no_drift']}", flush=True)

            report["contexts"].append(context_result)
            args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    valid_contexts = [c for c in report["contexts"] if c.get("any_nf_mismatch") is None and "no_drift" in c]
    report["summary"] = {
        "n_contexts_run": len(report["contexts"]),
        "n_contexts_valid": len(valid_contexts),
        "n_contexts_nf_mismatch": sum(1 for c in report["contexts"] if c.get("any_nf_mismatch") is not None),
        "n_contexts_no_drift_pass": sum(1 for c in valid_contexts if c["no_drift"]),
        "mean_stable_acceptance": (
            float(np.mean([r for c in valid_contexts for r in c["hmc_stable_acceptance_rates"]]))
            if valid_contexts else None
        ),
    }
    report["explicit_non_claims"] = (
        "This stage characterizes stationarity and step-size/acceptance behavior only, "
        "at a small scale (20 sites, 10 species) well below the frozen 100-site/30-species "
        "evaluation scope. It does not itself select Fixed Validation's final configuration "
        "or score any Fixed Validation gate."
    )
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    print(f"\nwrote {args.report}")


if __name__ == "__main__":
    main()
