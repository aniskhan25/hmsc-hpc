"""Gold-standard-reference sweep-budget escalation for
`neural_hmsc_eta_lambda_joint_proposal_v0_1` Fixed Validation
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_fixed_validation_plan_2026-09-14.md`,
stage 2).

Purely classical (`classical_gibbs`, no M-H move) -- reuses the fast,
compiled `HmscModel.sample()` path exactly like every prior teacher-chain
escalation in this protocol, not the new eager augmented-sampler harness
(which is only needed once an M-H move is involved). Non-ledger seeds
only; no seed from the sealed `840M` block is opened.

Starts from the production teacher-chain budget already validated to
work well on real production contexts
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_production_training_smoketest_diagnosis_2026-09-09.md`'s
re-calibration: `180000` sweeps/chain, `4/4` real contexts eligible at
`<=3.2%` discrepancy) and escalates further with `8` chains (double the
production teacher-chain count) and a stricter `3%` stabilization
tolerance, reflecting this role's job as Fixed Validation's ground truth,
not merely a training-corpus diversity source.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

N_SITES = 100
N_SPECIES = 30
# SIMULATOR_N_FACTORS: the true, ground-truth generative factor count
# (kept at 2, this protocol's original simulated-data convention) is a
# different thing from N_FACTORS below (the classical inference model's
# nf, which converges to 4 regardless of the true generative value) --
# see docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_nf_scope_amendment_2026-09-15.md.
# Conflating the two was a real mistake caught while retraining the
# production checkpoint (a fingerprint check against already-real data
# failed immediately) -- kept separate here too for consistency even
# though this script's own dataset has no prior fingerprint to match.
SIMULATOR_N_FACTORS = 2
# Amended from 2 to 4: nfMin=nfMax=N_FACTORS is pinned explicitly below
# (not left to the compiler's own nfMax=4 default).
N_FACTORS = 4
N_CHAINS = 8

# Non-ledger, below-one-million seeds, distinct from every seed already
# used by this protocol's own non-ledger fixtures (disposable-gate seeds
# 1-3; escalation seeds 1, 11-14; ordinary-fixture seeds 555, 777, 2001,
# 111, 222, 12345).
DATASET_SEED = 501
CHAIN_SEEDS = [511, 512, 513, 514, 515, 516, 517, 518]

ESCALATION_LEVELS = [
    {"transient": 60000, "thin": 120, "samples": 1000},   # 180000 total (production's own validated budget)
    {"transient": 90000, "thin": 180, "samples": 1000},   # 270000 total
    {"transient": 120000, "thin": 240, "samples": 1000},  # 360000 total
]
STABILIZATION_TOLERANCE = 0.03  # stricter than production's 5%: this is the ground-truth reference


def _induced_effect_posterior_mean(eta_samples: np.ndarray, lambda_samples: np.ndarray) -> np.ndarray:
    n_draws = eta_samples.shape[0]
    half = n_draws // 2
    induced = np.einsum("dsf,dfk->dsk", eta_samples[half:], lambda_samples[half:])
    return induced.mean(axis=0)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workdir", type=Path,
        default=Path("/private/tmp/eta_lambda_joint_proposal_v0_1_gold_standard_escalation"),
    )
    parser.add_argument(
        "--report", type=Path,
        default=Path("docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_gold_standard_escalation_2026-09-14.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    dataset = simulate_spatial_latent_effect_dataset(
        n_sites=N_SITES, n_species=N_SPECIES, n_factors=SIMULATOR_N_FACTORS,
        distribution="probit", seed=DATASET_SEED,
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

    workdir_root = args.workdir
    workdir_root.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "protocol": "neural_hmsc_eta_lambda_joint_proposal_v0_1",
        "stage": "gold_standard_reference_escalation",
        "dataset_seed": DATASET_SEED,
        "chain_seeds": CHAIN_SEEDS,
        "n_sites": N_SITES, "n_species": N_SPECIES, "n_factors": N_FACTORS,
        "stabilization_tolerance": STABILIZATION_TOLERANCE,
        "levels": [],
    }

    for level_index, level in enumerate(ESCALATION_LEVELS):
        transient, thin, samples = level["transient"], level["thin"], level["samples"]
        total_sweeps = transient + thin * samples
        print(f"[level {level_index}] total {total_sweeps} sweeps/chain, {N_CHAINS} chains", flush=True)
        induced_means = []
        t0 = time.time()
        for chain_index, chain_seed in enumerate(CHAIN_SEEDS):
            fit = model.sample(
                samples=samples, transient=transient, thin=thin, chains=1,
                init="python-native", verbose=total_sweeps,
                workdir=workdir_root / f"level_{level_index}" / f"chain_{chain_index}",
                rng_seed=chain_seed,
            )
            eta = fit.eta_samples()[0]
            lam = fit.lambda_samples()[0]
            if eta.shape[-1] != N_FACTORS or lam.shape[-2] != N_FACTORS:
                raise RuntimeError(
                    f"chain {chain_index} (seed {chain_seed}): Eta has {eta.shape[-1]} factors, "
                    f"Lambda has {lam.shape[-2]}, expected N_FACTORS={N_FACTORS} for both -- "
                    "nfMin/nfMax pinning did not hold as expected."
                )
            induced_means.append(_induced_effect_posterior_mean(eta, lam))
            print(f"  chain {chain_index} (seed {chain_seed}) done ({time.time()-t0:.1f}s elapsed)", flush=True)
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

        report["levels"].append({
            "level_index": level_index, "transient": transient, "thin": thin, "samples": samples,
            "total_sweeps": total_sweeps, "wall_clock_seconds": wall_clock,
            "per_chain_relative_discrepancy": per_chain, "max_relative_discrepancy": max_discrepancy,
            "stabilized": stabilized,
        })
        print(f"[level {level_index}] max_relative_discrepancy={max_discrepancy:.4f} "
              f"stabilized={stabilized} wall_clock={wall_clock:.1f}s", flush=True)

        report_path = args.report
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

        if stabilized:
            print(f"Stabilized at level {level_index}; stopping escalation.", flush=True)
            break

    report["explicit_non_claims"] = (
        "This stage is operational/diagnostic only. It selects the gold-standard-reference "
        "sweep budget for Fixed Validation; it does not itself run or score any candidate."
    )
    report_path = Path("docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_gold_standard_escalation_2026-09-14.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nwrote {report_path}")


if __name__ == "__main__":
    main()
