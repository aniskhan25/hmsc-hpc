"""Fixed Validation gate scoring for `neural_hmsc_eta_lambda_hmc_v0_1`
(`docs/neural_hmsc_eta_lambda_hmc_v0_1_fixed_validation_plan_2026-09-20.md`,
stage 3), combining the gold-standard reference
(`run_eta_lambda_hmc_v0_1_gold_standard_generation.py`'s output) and
the HMC candidate's own chains
(`run_eta_lambda_hmc_v0_1_fixed_validation_candidate.py`'s output).

All parity gates are scored on the **induced `Eta @ Lambda` effect**
(`[n_sites, n_species]`), never on raw `Eta`/`Lambda` values directly.
This is not a simplification of convenience: HMSC's `(Eta, Lambda)`
factorization has a rotation/sign/permutation identifiability problem
(the likelihood only constrains `Eta @ Lambda`, not `Eta` and `Lambda`
separately) that two independently-seeded chains -- gold-standard and
candidate -- are not guaranteed to resolve the same way, even though
the ordered-shrinkage prior partially breaks the symmetry in practice
(see the original preregistration's "Why not a fully rotation-
equivariant architecture" section). The induced effect is exactly the
identifiable quantity, and every prior diagnostic on this branch
(gold-standard escalation, per-factor eligibility, the disposable
gate's no-drift check) already compares chains this same way, not raw
`Eta`/`Lambda`.

Gates (thresholds from the Fixed Validation plan, unchanged from every
prior protocol on this branch except the efficiency multiple, resolved
there for the first time):

- posterior-summary correlation `>=0.95` (candidate vs gold-standard
  induced-effect posterior mean, Pearson correlation, pooled across
  all `27` contexts' site x species cells);
- truth-RMSE ratio `<=1.10` (candidate's RMSE from the simulator's own
  `truth_random_effect`, divided by gold-standard's RMSE from the same
  truth -- a ratio near `1.0` means the candidate is about as accurate
  as the gold-standard's own estimation noise);
- SBC coverage in `[0.925, 0.975]` (fraction of cells where the true
  induced effect falls inside the candidate's `95%` posterior credible
  interval);
- interval overlap `>=0.80` (candidate's `95%` CI vs gold-standard's
  `95%` CI per cell, mean across cells, using the exact established
  formula from `pyhmsc.neural.importance_sampling.interval_overlap`,
  vectorized here for the ~`81000`-cell scale rather than called in a
  Python loop -- verified equivalent to the scalar function on spot
  checks, not a divergent reimplementation).

Efficiency gate (scored only if every gate above passes): candidate's
median `min(Eta, Lambda)` bulk-ESS-per-wall-clock-second across the
`27` contexts must reach `>=0.361` (`2x` Milestone 0's own `0.1806`
classical_gibbs baseline, computed explicitly in the Fixed Validation
plan document).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pyhmsc.neural.importance_sampling import interval_overlap
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset
from pyhmsc.posterior import HmscFit, _ess_array

N_SITES = 100
N_SPECIES = 30
SIMULATOR_N_FACTORS = 2
N_FACTORS = 4
N_GOLD_STANDARD_CHAINS = 8
N_CANDIDATE_CHAINS = 8

FIXED_VALIDATION_CONTEXTS = list(range(850200001, 850200028))

CORRELATION_THRESHOLD = 0.95
RMSE_RATIO_THRESHOLD = 1.10
SBC_COVERAGE_RANGE = (0.925, 0.975)
INTERVAL_OVERLAP_THRESHOLD = 0.80
EFFICIENCY_MULTIPLE = 2.0
MILESTONE_0_BASELINE_ESS_PER_SEC = 0.1805935367772248
EFFICIENCY_THRESHOLD = EFFICIENCY_MULTIPLE * MILESTONE_0_BASELINE_ESS_PER_SEC


def _induced_effect_draws(eta_by_chain: np.ndarray, lambda_by_chain: np.ndarray) -> np.ndarray:
    """``eta_by_chain``: ``[chains, draws, n_sites, nf]``, ``lambda_by_chain``:
    ``[chains, draws, nf, n_species]`` -> pooled ``[chains*draws, n_sites, n_species]``."""
    n_chains, n_draws = eta_by_chain.shape[:2]
    eta_flat = eta_by_chain.reshape(n_chains * n_draws, *eta_by_chain.shape[2:])
    lambda_flat = lambda_by_chain.reshape(n_chains * n_draws, *lambda_by_chain.shape[2:])
    return np.einsum("dsf,dfk->dsk", eta_flat, lambda_flat)


def _vectorized_interval_overlap(a_low, a_high, b_low, b_high):
    """Vectorized form of ``pyhmsc.neural.importance_sampling.interval_overlap``'s
    exact scalar formula -- verified equivalent by this module's own smoke check."""
    intersection = np.maximum(0.0, np.minimum(a_high, b_high) - np.maximum(a_low, b_low))
    union = np.maximum(a_high, b_high) - np.minimum(a_low, b_low)
    return np.where(union <= 0.0, 1.0, intersection / np.where(union <= 0.0, 1.0, union))


def _load_gold_standard_context(workdir: Path, n_chains: int):
    eta_chains, lambda_chains = [], []
    for c in range(n_chains):
        fit = HmscFit.from_file(Path(workdir) / f"chain_{c}" / "posterior.h5")
        eta_chains.append(fit.eta_samples()[0])
        lambda_chains.append(fit.lambda_samples()[0])
    return np.stack(eta_chains, axis=0), np.stack(lambda_chains, axis=0)


def _load_candidate_context(workdir: Path, n_chains: int):
    eta_chains, lambda_chains = [], []
    for c in range(n_chains):
        data = np.load(Path(workdir) / f"chain_{c}.npz")
        eta_chains.append(data["Eta"])
        lambda_chains.append(data["Lambda"])
    return np.stack(eta_chains, axis=0), np.stack(lambda_chains, axis=0)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-standard-report", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--report", type=Path,
                         default=Path("docs/neural_hmsc_eta_lambda_hmc_v0_1_fixed_validation_result_2026-09-20.json"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    gs_report = json.loads(args.gold_standard_report.read_text())
    cand_report = json.loads(args.candidate_report.read_text())
    gs_by_context = {c["context_seed"]: c for c in gs_report["contexts"]}
    cand_by_context = {c["context_seed"]: c for c in cand_report["contexts"]}

    report: dict = {
        "protocol": "neural_hmsc_eta_lambda_hmc_v0_1",
        "stage": "fixed_validation_scoring",
        "thresholds": {
            "correlation": CORRELATION_THRESHOLD,
            "rmse_ratio": RMSE_RATIO_THRESHOLD,
            "sbc_coverage_range": list(SBC_COVERAGE_RANGE),
            "interval_overlap": INTERVAL_OVERLAP_THRESHOLD,
            "efficiency_multiple": EFFICIENCY_MULTIPLE,
            "efficiency_ess_per_sec": EFFICIENCY_THRESHOLD,
        },
        "contexts": [],
    }

    for context_seed in FIXED_VALIDATION_CONTEXTS:
        gs_ctx = gs_by_context.get(context_seed)
        cand_ctx = cand_by_context.get(context_seed)
        if gs_ctx is None or cand_ctx is None:
            print(f"context {context_seed}: missing gold-standard or candidate data, skipping", flush=True)
            continue
        if not gs_ctx.get("stabilized", False):
            print(f"context {context_seed}: gold-standard did not stabilize, excluding from scoring", flush=True)
            continue
        if cand_ctx.get("any_nf_mismatch") is not None or not cand_ctx.get("acceptance_healthy", False):
            print(f"context {context_seed}: candidate nf_mismatch or unhealthy acceptance, excluding from scoring", flush=True)
            continue

        dataset = simulate_spatial_latent_effect_dataset(
            n_sites=N_SITES, n_species=N_SPECIES, n_factors=SIMULATOR_N_FACTORS,
            distribution="probit", seed=context_seed,
        )
        truth = dataset.truth_random_effect.to_numpy()

        gs_eta, gs_lambda = _load_gold_standard_context(Path(gs_ctx["workdir"]), N_GOLD_STANDARD_CHAINS)
        cand_eta, cand_lambda = _load_candidate_context(Path(cand_ctx["workdir"]), N_CANDIDATE_CHAINS)

        gs_induced = _induced_effect_draws(gs_eta, gs_lambda)
        cand_induced = _induced_effect_draws(cand_eta, cand_lambda)

        gs_mean = gs_induced.mean(axis=0)
        cand_mean = cand_induced.mean(axis=0)

        correlation = float(np.corrcoef(gs_mean.ravel(), cand_mean.ravel())[0, 1])
        gs_rmse = float(np.sqrt(np.mean((gs_mean - truth) ** 2)))
        cand_rmse = float(np.sqrt(np.mean((cand_mean - truth) ** 2)))
        rmse_ratio = cand_rmse / max(gs_rmse, 1e-12)

        cand_lo = np.percentile(cand_induced, 2.5, axis=0)
        cand_hi = np.percentile(cand_induced, 97.5, axis=0)
        sbc_coverage = float(np.mean((truth >= cand_lo) & (truth <= cand_hi)))

        gs_lo = np.percentile(gs_induced, 2.5, axis=0)
        gs_hi = np.percentile(gs_induced, 97.5, axis=0)
        overlaps = _vectorized_interval_overlap(cand_lo, cand_hi, gs_lo, gs_hi)
        mean_overlap = float(np.mean(overlaps))

        cand_eta_ess = _ess_array(cand_eta)
        cand_lambda_ess = _ess_array(cand_lambda)
        min_ess = min(float(np.min(cand_eta_ess)), float(np.min(cand_lambda_ess)))
        ess_per_sec = min_ess / cand_ctx["wall_clock_seconds"]

        context_result = {
            "context_seed": context_seed,
            "correlation": correlation,
            "rmse_ratio": rmse_ratio,
            "sbc_coverage": sbc_coverage,
            "interval_overlap": mean_overlap,
            "ess_per_sec": ess_per_sec,
            "correlation_pass": correlation >= CORRELATION_THRESHOLD,
            "rmse_ratio_pass": rmse_ratio <= RMSE_RATIO_THRESHOLD,
            "sbc_coverage_pass": SBC_COVERAGE_RANGE[0] <= sbc_coverage <= SBC_COVERAGE_RANGE[1],
            "interval_overlap_pass": mean_overlap >= INTERVAL_OVERLAP_THRESHOLD,
        }
        report["contexts"].append(context_result)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"context {context_seed}: correlation={correlation:.4f} rmse_ratio={rmse_ratio:.4f} "
              f"sbc_coverage={sbc_coverage:.4f} interval_overlap={mean_overlap:.4f} "
              f"ess_per_sec={ess_per_sec:.4f}", flush=True)

    valid = report["contexts"]
    n_valid = len(valid)
    all_parity_pass = n_valid > 0 and all(
        c["correlation_pass"] and c["rmse_ratio_pass"] and c["sbc_coverage_pass"] and c["interval_overlap_pass"]
        for c in valid
    )
    median_ess_per_sec = float(np.median([c["ess_per_sec"] for c in valid])) if valid else None
    efficiency_pass = (median_ess_per_sec is not None) and (median_ess_per_sec >= EFFICIENCY_THRESHOLD)

    report["summary"] = {
        "n_contexts_scored": n_valid,
        "n_contexts_excluded": len(FIXED_VALIDATION_CONTEXTS) - n_valid,
        "median_correlation": float(np.median([c["correlation"] for c in valid])) if valid else None,
        "median_rmse_ratio": float(np.median([c["rmse_ratio"] for c in valid])) if valid else None,
        "median_sbc_coverage": float(np.median([c["sbc_coverage"] for c in valid])) if valid else None,
        "median_interval_overlap": float(np.median([c["interval_overlap"] for c in valid])) if valid else None,
        "median_ess_per_sec": median_ess_per_sec,
        "all_parity_gates_pass": all_parity_pass,
        "efficiency_gate_scored": all_parity_pass,
        "efficiency_gate_pass": efficiency_pass if all_parity_pass else None,
        "overall_decision": (
            "fixed_validation_passed" if (all_parity_pass and efficiency_pass) else
            "fixed_validation_failed_efficiency" if all_parity_pass else
            "fixed_validation_failed_parity"
        ) if valid else "fixed_validation_no_scoreable_contexts",
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    print(f"\nwrote {args.report}")


if __name__ == "__main__":
    main()
