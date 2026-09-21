"""Gold-standard reference generation for `neural_hmsc_eta_lambda_hmc_v0_1`
Fixed Validation
(`docs/neural_hmsc_eta_lambda_hmc_v0_1_fixed_validation_plan_2026-09-20.md`,
stage 3).

Purely classical (`classical_gibbs`, no HMC move) -- reuses the fast,
compiled `HmscModel.sample()` path exactly like the predecessor
protocol's own escalation and teacher-chain scripts, not the augmented-
sampler harness (only needed once the HMC move is involved). One call
per (context, chain), matching
`examples/run_eta_lambda_joint_proposal_v0_1_gold_standard_escalation.py`'s
own established calling convention exactly.

Uses the pre-calibrated budget (`360000` sweeps/chain: `120000`
transient + `1000` samples x `240` thin) directly -- the escalation
*methodology* is reused, not re-run per context, per the seed-audit
amendment
(`docs/neural_hmsc_eta_lambda_hmc_v0_1_seed_audit_amendment_2026-09-20.json.md`)
correcting the earlier, mistaken claim that the escalation run's own
chains could be reused as this protocol's actual reference data.

Convergence is checked two ways per context: the predecessor's own
actually-implemented relative-discrepancy-of-induced-effect metric
(tolerance `0.03`, matching precedent), and standard (non-split)
R-hat/ESS via `pyhmsc.posterior._rhat_array`/`_ess_array` -- a genuine
strengthening beyond precedent (the preregistration's literal "split
R-hat/ESS" wording was never actually implemented anywhere on this
branch; this closes part of that gap rather than repeating it).

Opens `fixed_validation_contexts` (`850200001`-`850200027`) and
`fixed_validation_gold_standard_chain_seeds` (`850700001`-`850700216`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset
from pyhmsc.posterior import _ess_array, _rhat_array

N_SITES = 100
N_SPECIES = 30
SIMULATOR_N_FACTORS = 2
N_FACTORS = 4
N_CHAINS = 8

FIXED_VALIDATION_CONTEXTS = list(range(850200001, 850200028))  # 27
GOLD_STANDARD_CHAIN_SEEDS = list(range(850700001, 850700217))  # 27 x 8

# Pre-calibrated budget (see module docstring) -- not escalated again.
TRANSIENT = 120000
THIN = 240
SAMPLES = 1000
TOTAL_SWEEPS = TRANSIENT + THIN * SAMPLES  # 360000
STABILIZATION_TOLERANCE = 0.03


def _induced_effect_posterior_mean(eta_samples: np.ndarray, lambda_samples: np.ndarray) -> np.ndarray:
    n_draws = eta_samples.shape[0]
    half = n_draws // 2
    induced = np.einsum("dsf,dfk->dsk", eta_samples[half:], lambda_samples[half:])
    return induced.mean(axis=0)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-seeds", type=str, default=None,
                         help="Comma-separated override for FIXED_VALIDATION_CONTEXTS "
                              "(e.g. a single seed, to let each context run as its own parallel job).")
    parser.add_argument("--workdir", type=Path,
                         default=Path("/private/tmp/eta_lambda_hmc_v0_1_gold_standard_generation"))
    parser.add_argument("--report", type=Path,
                         default=Path("docs/neural_hmsc_eta_lambda_hmc_v0_1_gold_standard_generation_2026-09-20.json"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    context_seeds = (
        [int(s) for s in args.context_seeds.split(",")] if args.context_seeds else FIXED_VALIDATION_CONTEXTS
    )

    report: dict = {
        "protocol": "neural_hmsc_eta_lambda_hmc_v0_1",
        "stage": "fixed_validation_gold_standard_generation",
        "context_seeds": context_seeds,
        "n_chains": N_CHAINS,
        "transient": TRANSIENT, "thin": THIN, "samples": SAMPLES, "total_sweeps": TOTAL_SWEEPS,
        "stabilization_tolerance": STABILIZATION_TOLERANCE,
        "n_sites": N_SITES, "n_species": N_SPECIES, "n_factors": N_FACTORS,
        "contexts": [],
    }

    args.workdir.mkdir(parents=True, exist_ok=True)

    for context_seed in context_seeds:
        context_index = (
            FIXED_VALIDATION_CONTEXTS.index(context_seed) if context_seed in FIXED_VALIDATION_CONTEXTS else 0
        )
        chain_seeds = GOLD_STANDARD_CHAIN_SEEDS[context_index * N_CHAINS: (context_index + 1) * N_CHAINS]

        dataset = simulate_spatial_latent_effect_dataset(
            n_sites=N_SITES, n_species=N_SPECIES, n_factors=SIMULATOR_N_FACTORS,
            distribution="probit", seed=context_seed,
        )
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

        context_workdir = args.workdir / f"context_{context_seed}"
        induced_means, eta_chains, lambda_chains = [], [], []
        t0 = time.time()
        for chain_index, chain_seed in enumerate(chain_seeds):
            fit = model.sample(
                samples=SAMPLES, transient=TRANSIENT, thin=THIN, chains=1,
                init="python-native", verbose=TOTAL_SWEEPS,
                workdir=context_workdir / f"chain_{chain_index}",
                rng_seed=chain_seed,
            )
            eta = fit.eta_samples()[0]  # [draws, n_sites, nf]
            lam = fit.lambda_samples()[0]  # [draws, nf, n_species]
            if eta.shape[-1] != N_FACTORS or lam.shape[-2] != N_FACTORS:
                raise RuntimeError(
                    f"context {context_seed} chain {chain_index} (seed {chain_seed}): Eta has "
                    f"{eta.shape[-1]} factors, Lambda has {lam.shape[-2]}, expected "
                    f"N_FACTORS={N_FACTORS} for both -- nfMin/nfMax pinning did not hold."
                )
            eta_chains.append(eta)
            lambda_chains.append(lam)
            induced_means.append(_induced_effect_posterior_mean(eta, lam))
            print(f"context {context_seed} chain {chain_index} (seed {chain_seed}) done "
                  f"({time.time()-t0:.1f}s elapsed)", flush=True)
        wall_clock = time.time() - t0

        induced_stack = np.stack(induced_means, axis=0)
        across_chain_mean = induced_stack.mean(axis=0)
        norm_reference = np.linalg.norm(across_chain_mean)
        per_chain = [
            float(np.linalg.norm(induced_stack[c] - across_chain_mean) / max(norm_reference, 1e-8))
            for c in range(N_CHAINS)
        ]
        max_discrepancy = float(np.max(per_chain))
        stabilized = max_discrepancy < STABILIZATION_TOLERANCE

        eta_by_chain = np.stack(eta_chains, axis=0)  # [chains, draws, n_sites, nf]
        lambda_by_chain = np.stack(lambda_chains, axis=0)  # [chains, draws, nf, n_species]
        eta_rhat = _rhat_array(eta_by_chain)
        eta_ess = _ess_array(eta_by_chain)
        lambda_rhat = _rhat_array(lambda_by_chain)
        lambda_ess = _ess_array(lambda_by_chain)

        context_result = {
            "context_seed": context_seed,
            "chain_seeds": chain_seeds,
            "wall_clock_seconds": wall_clock,
            "per_chain_relative_discrepancy": per_chain,
            "max_relative_discrepancy": max_discrepancy,
            "stabilized": stabilized,
            "eta_max_rhat": float(np.max(eta_rhat)),
            "eta_min_ess": float(np.min(eta_ess)),
            "lambda_max_rhat": float(np.max(lambda_rhat)),
            "lambda_min_ess": float(np.min(lambda_ess)),
            "workdir": str(context_workdir),
        }
        report["contexts"].append(context_result)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"context {context_seed}: max_relative_discrepancy={max_discrepancy:.4f} "
              f"stabilized={stabilized} eta_max_rhat={context_result['eta_max_rhat']:.3f} "
              f"eta_min_ess={context_result['eta_min_ess']:.2f} wall_clock={wall_clock:.1f}s", flush=True)

    n_stabilized = sum(1 for c in report["contexts"] if c["stabilized"])
    report["summary"] = {
        "n_contexts_run": len(report["contexts"]),
        "n_contexts_stabilized": n_stabilized,
    }
    report["explicit_non_claims"] = (
        "This stage generates the gold-standard reference only. It does not itself run or "
        "score the HMC candidate against these contexts -- that is the scoring stage."
    )
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    print(f"\nwrote {args.report}")


if __name__ == "__main__":
    main()
