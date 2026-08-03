"""Fixed Validation Gates for Neural Importance Sampling HMSC (NIS-HMSC) M1.

Scores the Fixed Validation Gates section of
``docs/neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md``
against a trained checkpoint from production training (see
``docs/neural_hmsc_importance_sampling_v0_1_production_training_complete_2026-08-03.md``).
Opens the sealed ``812M`` fixed-validation seed block reserved in
``docs/neural_hmsc_importance_sampling_v0_1_seed_audit_2026-08-01.json.md``.

Two gaps in the preregistration are filled here for the first time, same
pattern as the disposable-gate and production-training scripts:

1. "held-out Brier and log-loss" is scored on these 27 fixed-validation
   contexts themselves -- they were never seen during training (the flow
   trained only on the 72 production contexts) -- rather than a within-
   context site split. No site-level masking mechanism was ever frozen for
   Milestone 1, unlike the neural-transport protocol's explicit 20%
   predictive mask.
2. "median 95% interval overlap" uses the Jaccard-style intersection/union
   formula (``pyhmsc.neural.importance_sampling.interval_overlap``), which
   the preregistration names as a gate without a formula.

The teacher-MCMC settings for ``native_gibbs`` reuse the recalibrated
production settings (``transient=40000, thin=80``): the original
``transient=1000, thin=4`` setting could not reach the eligibility bar on
this factorial (see
``docs/neural_hmsc_importance_sampling_v0_1_production_training_811m_2026-08-02.md``),
so it would not make a valid reference here either. This is real compute
(27 contexts x 4-chain MCMC at the recalibrated setting) and belongs on
LUMI (see ``docs/lumi_nis_hmsc_v0_1_fixed_validation_sbatch.sh``), not a
laptop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from pyhmsc import HmscModel
from pyhmsc.neural.fixed_effect_probit_oracle import fixed_effect_exact_log_target
from pyhmsc.neural.generative_iid_mcmc import bulk_ess_values, split_rhat_values
from pyhmsc.neural.importance_sampling import (
    FixedEffectFlowProposal,
    effective_sample_size,
    interval_overlap,
    pareto_khat,
    self_normalized_importance_weights,
    snis_predictive_probability,
    snis_weighted_mean,
    weighted_quantile,
)
from pyhmsc.neural.simulator import simulate_fixed_effect_dataset

N_SITES = 40
N_SPECIES = 75
N_COVARIATES = 3
BETA_SCALE = 0.75

# Identical to examples/run_nis_hmsc_v0_1_disposable_gate.py and
# examples/run_nis_hmsc_v0_1_production_training.py -- must match exactly,
# since fixed-validation contexts must be drawn from the same frozen
# factorial the flow was trained on.
COVARIATE_SHIFT_LEVELS = {
    "none": {"covariate_mean": 0.0, "covariate_scale": 1.0},
    "moderate": {"covariate_mean": 1.0, "covariate_scale": 1.25},
    "strong": {"covariate_mean": 2.0, "covariate_scale": 1.5},
}
PREVALENCE_LEVELS = {
    "rare": -1.5,
    "moderate": 0.0,
    "common": 1.5,
}
CELLS = [
    (shift, prevalence)
    for shift in COVARIATE_SHIFT_LEVELS
    for prevalence in PREVALENCE_LEVELS
]
assert len(CELLS) == 9

FULL_N_CONTEXTS = 27  # 3 per cell
FIXED_VALIDATION_CONTEXT_SEEDS = list(range(812000001, 812000001 + FULL_N_CONTEXTS))
# One seed per context from the reserved 108-seed teacher block (27 * 4),
# matching the disposable-gate/production-training pattern; the remaining
# reserved seeds are unused headroom.
FIXED_VALIDATION_TEACHER_SEEDS = list(
    range(812100001, 812100001 + 4 * FULL_N_CONTEXTS, 4)
)

# Recalibrated settings from production training (see module docstring).
NATIVE_GIBBS_SAMPLES = 500
NATIVE_GIBBS_TRANSIENT = 40000
NATIVE_GIBBS_THIN = 80
NATIVE_GIBBS_CHAINS = 4
RHAT_MAX = 1.05
ESS_MIN = 200.0
NATIVE_GIBBS_TOTAL_SWEEPS_PER_CHAIN = NATIVE_GIBBS_TRANSIENT + NATIVE_GIBBS_SAMPLES * NATIVE_GIBBS_THIN

NEURAL_DRAWS = 2000  # matches native_gibbs's pooled draw count (4 x 500)

# Frozen Fixed Validation Gates.
ESS_RATIO_MIN = 0.10
PARETO_KHAT_MAX = 0.7
MEAN_CORRELATION_MIN = 0.95
TRUTH_RMSE_RATIO_MAX = 1.10
SBC_COVERAGE_RANGE = (0.925, 0.975)
INTERVAL_OVERLAP_MIN = 0.80
PROPER_SCORE_RATIO_MAX = 1.05
EFFICIENCY_EVALS_RATIO_MAX = 0.20  # i.e. >= 5x fewer evaluations per unit ESS


def _array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _design_matrix(dataset) -> np.ndarray:
    raw = dataset.X.to_numpy()
    return np.column_stack([np.ones(raw.shape[0]), raw])


def _generate_fixed_validation_corpus(n_contexts: int) -> list[dict]:
    if n_contexts <= 0 or n_contexts > FULL_N_CONTEXTS:
        raise ValueError(f"n_contexts must be in (0, {FULL_N_CONTEXTS}]")
    contexts_per_cell = FULL_N_CONTEXTS // len(CELLS)
    cell_order = [cell for cell in CELLS for _ in range(contexts_per_cell)]
    contexts = []
    for index in range(n_contexts):
        shift, prevalence = cell_order[index]
        shift_params = COVARIATE_SHIFT_LEVELS[shift]
        context_seed = FIXED_VALIDATION_CONTEXT_SEEDS[index]
        teacher_seed = FIXED_VALIDATION_TEACHER_SEEDS[index]
        dataset = simulate_fixed_effect_dataset(
            n_sites=N_SITES,
            n_species=N_SPECIES,
            distribution="probit",
            seed=context_seed,
            beta_scale=BETA_SCALE,
            covariate_mean=shift_params["covariate_mean"],
            covariate_scale=shift_params["covariate_scale"],
            intercept_mean=PREVALENCE_LEVELS[prevalence],
        )
        contexts.append(
            {
                "cell": {"covariate_shift": shift, "prevalence": prevalence},
                "context_seed": context_seed,
                "teacher_seed": teacher_seed,
                "dataset": dataset,
                "design": _design_matrix(dataset),
                "fingerprint": _array_sha256(
                    dataset.X.to_numpy(), dataset.Y.to_numpy(), dataset.truth_beta.to_numpy()
                ),
            }
        )
    return contexts


def _run_native_gibbs(dataset, teacher_seed: int, workdir: Path) -> np.ndarray:
    model = HmscModel(Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit")
    fit = model.sample(
        samples=NATIVE_GIBBS_SAMPLES,
        transient=NATIVE_GIBBS_TRANSIENT,
        thin=NATIVE_GIBBS_THIN,
        chains=NATIVE_GIBBS_CHAINS,
        init="python-native",
        verbose=NATIVE_GIBBS_SAMPLES * NATIVE_GIBBS_THIN + NATIVE_GIBBS_TRANSIENT,
        workdir=workdir,
        rng_seed=teacher_seed,
    )
    return fit.beta_samples()


def _control_validity(draws: np.ndarray) -> dict:
    flat = draws.reshape(draws.shape[0], draws.shape[1], -1)
    rhat = split_rhat_values(flat)
    ess = bulk_ess_values(flat)
    max_rhat = float(np.max(rhat))
    min_ess = float(np.min(ess))
    valid = bool(max_rhat <= RHAT_MAX and min_ess >= ESS_MIN)
    return {"max_split_rhat": max_rhat, "min_bulk_ess": min_ess, "valid": valid}


def _load_proposal(checkpoint_path: str, hidden_units: int) -> FixedEffectFlowProposal:
    proposal = FixedEffectFlowProposal(
        n_covariates=N_COVARIATES,
        hidden_units=hidden_units,
        made_hidden_units=(hidden_units, hidden_units),
    )
    # Build variables before restoring, matching the disposable/production
    # scripts' checkpoint-roundtrip pattern (tf.train.Checkpoint requires
    # trackable variables to already exist).
    dummy_X = tf.zeros([1, N_SITES, N_COVARIATES])
    dummy_Y = tf.zeros([1, N_SITES, N_SPECIES])
    proposal.sample(dummy_X, dummy_Y, seed=0)
    checkpoint = tf.train.Checkpoint(proposal=proposal)
    checkpoint.restore(checkpoint_path).expect_partial()
    return proposal


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument("--hidden-units", type=int, default=64)
    parser.add_argument("--n-contexts", type=int, default=FULL_N_CONTEXTS)
    parser.add_argument("--neural-draws", type=int, default=NEURAL_DRAWS)
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("/private/tmp/nis_hmsc_v0_1_fixed_validation"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "docs/neural_hmsc_importance_sampling_v0_1_fixed_validation_report.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)

    proposal = _load_proposal(args.checkpoint_path, args.hidden_units)
    contexts = _generate_fixed_validation_corpus(args.n_contexts)

    per_context_records = []
    truth_flat, neural_mean_flat, native_mean_flat = [], [], []
    sbc_hits = []
    overlaps = []
    proper_score_ratios = {"brier": [], "log_loss": []}
    efficiency_ratios = []
    finite_ok = True

    t_start = time.time()
    for index, context in enumerate(contexts):
        dataset = context["dataset"]
        design = context["design"]
        Y = dataset.Y.to_numpy()
        truth_beta = dataset.truth_beta.to_numpy()  # [N_COVARIATES, N_SPECIES]

        native_draws = _run_native_gibbs(
            dataset, context["teacher_seed"], args.workdir / f"context_{context['context_seed']}"
        )
        control = _control_validity(native_draws)
        native_pooled = native_draws.reshape(-1, N_COVARIATES, N_SPECIES)
        native_mean = native_pooled.mean(axis=0)

        X_tensor = tf.constant(design[None, :, :], dtype=tf.float32)
        Y_tensor = tf.constant(Y[None, :, :], dtype=tf.float32)
        context_vector = proposal.encode_context(X_tensor, Y_tensor)
        neural_draws = proposal.sample_from_context(
            context_vector, n_draws=args.neural_draws, seed=context["context_seed"]
        )
        neural_log_prob = proposal.log_prob_from_context(neural_draws, context_vector)
        oracle_log_target = fixed_effect_exact_log_target(
            tf.cast(neural_draws, tf.float64),
            tf.constant(design, dtype=tf.float64),
            tf.constant(Y, dtype=tf.float64),
            beta_scale=BETA_SCALE,
        )
        weights = self_normalized_importance_weights(
            oracle_log_target, tf.cast(neural_log_prob, tf.float64)
        )
        ess = float(effective_sample_size(weights))
        ess_ratio = ess / args.neural_draws
        khat = pareto_khat(oracle_log_target - tf.cast(neural_log_prob, tf.float64))

        weights_np = weights.numpy()
        neural_draws_np = neural_draws.numpy()
        finite_here = bool(
            np.isfinite(neural_draws_np).all()
            and np.isfinite(weights_np).all()
            and np.isfinite(ess)
        )
        finite_ok = finite_ok and finite_here

        neural_mean = snis_weighted_mean(neural_draws_np, weights_np)

        truth_flat.append(truth_beta.ravel())
        neural_mean_flat.append(neural_mean.ravel())
        native_mean_flat.append(native_mean.ravel())

        for covariate in range(N_COVARIATES):
            for species in range(N_SPECIES):
                values = neural_draws_np[:, covariate, species]
                neural_lo, neural_hi = weighted_quantile(
                    values, weights_np, [0.025, 0.975]
                )
                sbc_hits.append(
                    bool(neural_lo <= truth_beta[covariate, species] <= neural_hi)
                )
                native_values = native_pooled[:, covariate, species]
                native_lo, native_hi = np.quantile(native_values, [0.025, 0.975])
                overlaps.append(
                    interval_overlap(neural_lo, neural_hi, native_lo, native_hi)
                )

        neural_predictive = snis_predictive_probability(neural_draws_np, weights_np, design)
        native_predictive = snis_predictive_probability(
            native_pooled, np.ones(native_pooled.shape[0]), design
        )
        eps = 1e-6
        neural_p = np.clip(neural_predictive, eps, 1.0 - eps)
        native_p = np.clip(native_predictive, eps, 1.0 - eps)
        neural_brier = float(np.mean((neural_p - Y) ** 2))
        native_brier = float(np.mean((native_p - Y) ** 2))
        neural_log_loss = float(
            -np.mean(Y * np.log(neural_p) + (1 - Y) * np.log(1 - neural_p))
        )
        native_log_loss = float(
            -np.mean(Y * np.log(native_p) + (1 - Y) * np.log(1 - native_p))
        )
        proper_score_ratios["brier"].append(neural_brier / native_brier)
        proper_score_ratios["log_loss"].append(neural_log_loss / native_log_loss)

        native_evals = NATIVE_GIBBS_CHAINS * NATIVE_GIBBS_TOTAL_SWEEPS_PER_CHAIN
        native_ess = control["min_bulk_ess"]
        native_evals_per_ess = native_evals / max(native_ess, 1e-6)
        neural_evals_per_ess = args.neural_draws / max(ess, 1e-6)
        efficiency_ratios.append(neural_evals_per_ess / native_evals_per_ess)

        per_context_records.append(
            {
                "cell": context["cell"],
                "context_seed": context["context_seed"],
                "teacher_seed": context["teacher_seed"],
                "corpus_fingerprint_sha256": context["fingerprint"],
                "native_gibbs_control_validity": control,
                "finite": finite_here,
                "ess_ratio": ess_ratio,
                "pareto_khat": khat,
                "neural_brier": neural_brier,
                "native_brier": native_brier,
                "neural_log_loss": neural_log_loss,
                "native_log_loss": native_log_loss,
                "efficiency_evals_ratio": efficiency_ratios[-1],
            }
        )
        print(
            f"[{index + 1}/{args.n_contexts}] context {context['context_seed']} "
            f"({context['cell']}): finite={finite_here} ess_ratio={ess_ratio:.4f} "
            f"khat={khat:.3f} native_valid={control['valid']}",
            flush=True,
        )

    truth_flat = np.concatenate(truth_flat)
    neural_mean_flat = np.concatenate(neural_mean_flat)
    native_mean_flat = np.concatenate(native_mean_flat)

    mean_correlation = float(np.corrcoef(neural_mean_flat, native_mean_flat)[0, 1])
    neural_truth_rmse = float(np.sqrt(np.mean((neural_mean_flat - truth_flat) ** 2)))
    native_truth_rmse = float(np.sqrt(np.mean((native_mean_flat - truth_flat) ** 2)))
    truth_rmse_ratio = neural_truth_rmse / native_truth_rmse

    sbc_coverage = float(np.mean(sbc_hits))
    median_interval_overlap = float(np.median(overlaps))
    mean_ess_ratio = float(np.mean([r["ess_ratio"] for r in per_context_records]))
    max_khat = float(np.max([r["pareto_khat"] for r in per_context_records]))
    brier_ratio = float(np.mean(proper_score_ratios["brier"]))
    log_loss_ratio = float(np.mean(proper_score_ratios["log_loss"]))
    median_efficiency_ratio = float(np.median(efficiency_ratios))

    gates = {
        "finite": finite_ok,
        "ess_ratio_min": mean_ess_ratio >= ESS_RATIO_MIN,
        "pareto_khat_max": max_khat <= PARETO_KHAT_MAX,
        "mean_correlation_min": mean_correlation >= MEAN_CORRELATION_MIN,
        "truth_rmse_ratio_max": truth_rmse_ratio <= TRUTH_RMSE_RATIO_MAX,
        "sbc_coverage_in_range": SBC_COVERAGE_RANGE[0] <= sbc_coverage <= SBC_COVERAGE_RANGE[1],
        "interval_overlap_min": median_interval_overlap >= INTERVAL_OVERLAP_MIN,
        "proper_score_ratio_max": (
            brier_ratio <= PROPER_SCORE_RATIO_MAX and log_loss_ratio <= PROPER_SCORE_RATIO_MAX
        ),
    }
    parity_pass = all(gates.values())
    efficiency_gate = median_efficiency_ratio <= EFFICIENCY_EVALS_RATIO_MAX
    gates["efficiency_evals_ratio_max"] = efficiency_gate if parity_pass else None

    if parity_pass and efficiency_gate:
        decision = "fixed_validation_pass"
    elif parity_pass:
        decision = "fixed_validation_parity_pass_efficiency_fail"
    else:
        decision = "fixed_validation_fail"

    report = {
        "protocol": "neural_hmsc_importance_sampling_v0_1",
        "stage": "fixed_validation",
        "checkpoint_path": args.checkpoint_path,
        "n_contexts": args.n_contexts,
        "neural_draws": args.neural_draws,
        "native_gibbs_settings": {
            "samples": NATIVE_GIBBS_SAMPLES,
            "transient": NATIVE_GIBBS_TRANSIENT,
            "thin": NATIVE_GIBBS_THIN,
            "chains": NATIVE_GIBBS_CHAINS,
        },
        "wall_clock_seconds": time.time() - t_start,
        "contexts": per_context_records,
        "aggregate": {
            "mean_ess_ratio": mean_ess_ratio,
            "max_pareto_khat": max_khat,
            "beta_mean_correlation": mean_correlation,
            "neural_truth_rmse": neural_truth_rmse,
            "native_truth_rmse": native_truth_rmse,
            "truth_rmse_ratio": truth_rmse_ratio,
            "sbc_coverage": sbc_coverage,
            "median_interval_overlap": median_interval_overlap,
            "brier_ratio": brier_ratio,
            "log_loss_ratio": log_loss_ratio,
            "median_efficiency_evals_ratio": median_efficiency_ratio,
        },
        "gates": gates,
        "decision": decision,
        "explicit_non_claims": (
            "This scores the frozen Fixed Validation Gates only. A pass here "
            "qualifies neither Reserved Evaluation nor Real-Data Confirmation, "
            "which repeat these checks unchanged on fresh, still-sealed seed "
            "blocks per the preregistration."
        ),
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"\nwrote {args.report}", flush=True)


if __name__ == "__main__":
    main()
