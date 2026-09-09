"""Teacher-chain-length escalation procedure for
`neural_hmsc_eta_lambda_joint_proposal_v0_1`'s production training,
per the preregistration's Frozen Training Objective section: "teacher-chain
length is set by an empirical escalation procedure during the disposable
gate: extend transient/thin across multiple independently-initialized
chains until between-chain agreement (not just within-chain R-hat)
stabilizes."

Purely classical -- no neural network. Uses only non-ledger, below-one-
million seeds; no seed from the sealed `840M` block is opened.

Convergence is assessed on the *identified* induced random effect
`Eta @ Lambda` (an `[n_sites, n_species]` matrix), not on raw `Eta`/
`Lambda` individually: `Eta`/`Lambda` are only identified up to a
rotation/sign/permutation of factors, so two independently-initialized
chains can validly disagree on raw `Eta`/`Lambda` even after perfect
convergence -- their PRODUCT is what the likelihood actually constrains
and what downstream use of this block (its contribution to the linear
predictor) actually depends on. Between-chain agreement is measured as
the relative Frobenius-norm discrepancy between each chain's own
posterior-mean induced effect (second half of its draws) and the
across-chains average, at each escalating sweep budget.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

N_SITES = 100
N_SPECIES = 30
N_FACTORS = 2
N_CHAINS = 4

# Non-ledger, below-one-million seeds, distinct from the sealed 840M block.
DATASET_SEED = 1
CHAIN_SEEDS = [11, 12, 13, 14]

# Escalating sweep budgets to test. transient == thin*samples in each case
# (equal split), matching the convention used throughout this project's
# other teacher-MCMC settings.
ESCALATION_LEVELS = [
    {"transient": 5000, "thin": 10, "samples": 1000},   # 15000 total (Milestone 0's own budget)
    {"transient": 15000, "thin": 30, "samples": 1000},  # 45000 total
    {"transient": 30000, "thin": 60, "samples": 1000},  # 90000 total
    {"transient": 60000, "thin": 120, "samples": 1000}, # 180000 total
]
STABILIZATION_TOLERANCE = 0.05  # relative discrepancy considered "stable"


def _induced_effect_posterior_mean(beta_samples_unused, eta_samples, lambda_samples) -> np.ndarray:
    """``eta_samples``: ``[draws, n_sites, nf]``; ``lambda_samples``:
    ``[draws, nf, n_species]``. Second-half draws only (discard first half
    as this chain's own burn-in beyond the already-applied transient).
    Returns the posterior-mean induced effect, ``[n_sites, n_species]``."""
    n_draws = eta_samples.shape[0]
    half = n_draws // 2
    eta_half = eta_samples[half:]
    lambda_half = lambda_samples[half:]
    induced = np.einsum("dsf,dfk->dsk", eta_half, lambda_half)
    return induced.mean(axis=0)


def main() -> None:
    rng = np.random.default_rng(DATASET_SEED)
    dataset = simulate_spatial_latent_effect_dataset(
        n_sites=N_SITES,
        n_species=N_SPECIES,
        n_factors=N_FACTORS,
        distribution="probit",
        seed=DATASET_SEED,
    )
    model = HmscModel(
        Y=dataset.Y,
        X=dataset.X,
        x_formula="~ x1 + x2",
        distr="probit",
        study_design=dataset.study_design,
        random_levels={
            "plot": {
                "column": "plot",
                "type": "spatial_full",
                "coords": ["xcoord", "ycoord"],
                "nf": N_FACTORS,
            }
        },
    )

    workdir_root = Path("/private/tmp/eta_lambda_joint_proposal_v0_1_escalation")
    workdir_root.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "protocol": "neural_hmsc_eta_lambda_joint_proposal_v0_1",
        "stage": "teacher_chain_escalation",
        "dataset_seed": DATASET_SEED,
        "chain_seeds": CHAIN_SEEDS,
        "n_sites": N_SITES,
        "n_species": N_SPECIES,
        "n_factors": N_FACTORS,
        "stabilization_tolerance": STABILIZATION_TOLERANCE,
        "levels": [],
    }

    for level_index, level in enumerate(ESCALATION_LEVELS):
        transient, thin, samples = level["transient"], level["thin"], level["samples"]
        total_sweeps = transient + thin * samples
        print(
            f"[level {level_index}] transient={transient} thin={thin} samples={samples} "
            f"(total {total_sweeps} sweeps/chain)",
            flush=True,
        )
        induced_means = []
        t0 = time.time()
        for chain_index, chain_seed in enumerate(CHAIN_SEEDS):
            fit = model.sample(
                samples=samples,
                transient=transient,
                thin=thin,
                chains=1,
                init="python-native",
                verbose=total_sweeps,
                workdir=workdir_root / f"level_{level_index}" / f"chain_{chain_index}",
                rng_seed=chain_seed,
            )
            eta = fit.eta_samples()[0]  # [draws, n_sites, nf]
            lam = fit.lambda_samples()[0]  # [draws, nf, n_species]
            induced_means.append(_induced_effect_posterior_mean(None, eta, lam))
            print(
                f"  chain {chain_index} (seed {chain_seed}) done "
                f"({time.time() - t0:.1f}s elapsed so far)",
                flush=True,
            )
        wall_clock = time.time() - t0

        induced_stack = np.stack(induced_means, axis=0)  # [chains, n_sites, n_species]
        across_chain_mean = induced_stack.mean(axis=0)
        norm_reference = np.linalg.norm(across_chain_mean)
        per_chain_relative_discrepancy = [
            float(np.linalg.norm(induced_stack[c] - across_chain_mean) / max(norm_reference, 1e-8))
            for c in range(len(CHAIN_SEEDS))
        ]
        max_relative_discrepancy = float(np.max(per_chain_relative_discrepancy))
        stabilized = max_relative_discrepancy < STABILIZATION_TOLERANCE

        report["levels"].append(
            {
                "level_index": level_index,
                "transient": transient,
                "thin": thin,
                "samples": samples,
                "total_sweeps": total_sweeps,
                "wall_clock_seconds": wall_clock,
                "per_chain_relative_discrepancy": per_chain_relative_discrepancy,
                "max_relative_discrepancy": max_relative_discrepancy,
                "stabilized": stabilized,
            }
        )
        print(
            f"[level {level_index}] max_relative_discrepancy={max_relative_discrepancy:.4f} "
            f"stabilized={stabilized} wall_clock={wall_clock:.1f}s",
            flush=True,
        )

        report_path = Path(
            "docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_teacher_chain_escalation_2026-09-09.json"
        )
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

        if stabilized:
            print(f"Stabilized at level {level_index}; stopping escalation.", flush=True)
            break

    report["explicit_non_claims"] = (
        "This stage is operational/diagnostic only. It selects a teacher-"
        "chain sweep budget for production training; it does not itself "
        "train, evaluate, or qualify any neural candidate."
    )
    report_path = Path(
        "docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_teacher_chain_escalation_2026-09-09.json"
    )
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nwrote {report_path}")


if __name__ == "__main__":
    main()
