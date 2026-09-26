"""Fixed Validation candidate scoring for
`generative_neural_hmsc_iid_probit_v3_plain_elbo`
(`docs/generative_neural_hmsc_iid_v3_preregistration_2026-09-25.md`,
stage 3), part 1: the candidate-only gates -- marginal coverage
(`Beta`/`R`/`alpha`/`log_tau`), association-vs-truth (correlation,
RMSE), and predictive coverage (site-richness/species-prevalence).

Reuses `pyhmsc.neural.generative_iid_evaluation.evaluate_state_draws`
(v1's own model-agnostic per-context metric computer, unchanged) rather
than v1's `fixed_validation_gates`/`fixed_mcmc_subset_seeds` directly --
those hard-code v1's own 9-distinct-shape, 36-context MCMC-subset
corpus structure (verified by reading `fixed_mcmc_subset_seeds`
directly), which this protocol's own `18`-shape-bin x `18`-factorial-
cell corpus design does not match. Reimplementing that specific subset-
selection logic for a differently-shaped corpus risked a subtle bug
more than it saved; the underlying per-context metric computation
(`evaluate_state_draws`) has no such structural assumption and is
reused directly. Gate thresholds are the same real numbers, sourced
from v1's own frozen evaluator output
(`docs/generative_neural_hmsc_iid_v1_502m_failure_2026-07-30.md`), not
re-invented.

The MCMC-comparator gate (candidate/MCMC association correlation,
candidate/exact RMSE ratio) and the no-latent-ablation gate (random-
effect RMSE ratio vs. ablation) are **not** scored here -- they need,
respectively, real MCMC chains and a separately-trained ablation model,
handled by follow-up scripts. This script's own gates (`Beta`/`R`/
`alpha`/`log_tau` coverage, association-truth correlation, predictive
coverage) are self-contained and reused directly against the trained
checkpoint.

Opens `fixed_validation_contexts` (`851300001`-`851300324`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from pyhmsc.neural.generative_iid import (
    make_stratified_response_mask,
    simulate_generative_iid_dataset,
)
from pyhmsc.neural.generative_iid_v2 import GenerativeIidOrbitPosteriorModel
from pyhmsc.neural.generative_iid_evaluation import evaluate_state_draws

MAX_SITES = 96
MAX_SPECIES = 75
POSTERIOR_DRAWS = 256

FIXED_VALIDATION_CONTEXTS = list(range(851300001, 851300325))  # 324

_STRATA = ["weak", "medium", "strong"]
_PREVALENCE = ["rare", "moderate", "common"]
_COVARIATE_SHAPES = ["normal", "right_skewed"]
_FACTORIAL = [
    (loading, prevalence, covariate)
    for loading in _STRATA
    for prevalence in _PREVALENCE
    for covariate in _COVARIATE_SHAPES
]
assert len(_FACTORIAL) == 18
# Same shape-bin scheme as production training, for consistency (the
# model was trained across this exact shape range).
_SHAPE_BINS = [
    (24, 12), (24, 40), (24, 75),
    (45, 12), (45, 40), (45, 75),
    (60, 12), (60, 40), (60, 75),
    (75, 12), (75, 40), (75, 75),
    (96, 12), (96, 40), (96, 75),
    (35, 65), (50, 20), (85, 55),
]
assert len(_SHAPE_BINS) == 18

# Gate thresholds, reused verbatim from v1's own frozen "502M gate"
# evaluator output (docs/generative_neural_hmsc_iid_v1_502m_failure_2026-07-30.md).
GATE_THRESHOLDS = {
    "beta_coverage_95": (0.925, 0.975),
    "r_coverage_95": (0.90, 0.98),
    "alpha_coverage_95": (0.90, 0.99),
    "log_tau_coverage_95": (0.90, 0.99),
    "association_truth_correlation_median": (0.65, None),
    "association_truth_correlation_p10": (0.25, None),
    "site_richness_90_coverage": (0.84, 0.96),
}


def _build_context(context_seed: int, index: int):
    loading, prevalence, covariate = _FACTORIAL[index % len(_FACTORIAL)]
    n_sites, n_species = _SHAPE_BINS[(index // len(_FACTORIAL)) % len(_SHAPE_BINS)]
    response_mask = make_stratified_response_mask(
        n_sites, n_species, seed=context_seed, holdout_fraction=0.20,
    )
    return simulate_generative_iid_dataset(
        n_sites=n_sites, n_species=n_species,
        covariate_shape=covariate, loading_stratum=loading, prevalence_stratum=prevalence,
        seed=context_seed, response_mask=response_mask,
    )


def _single_context_inputs(dataset) -> dict:
    n_sites, n_species = dataset.Y.shape
    X = np.zeros((1, MAX_SITES, 2), dtype=np.float32)
    Y = np.zeros((1, MAX_SITES, MAX_SPECIES), dtype=np.float32)
    response_mask = np.zeros((1, MAX_SITES, MAX_SPECIES), dtype=bool)
    site_mask = np.zeros((1, MAX_SITES), dtype=bool)
    species_mask = np.zeros((1, MAX_SPECIES), dtype=bool)
    X[0, :n_sites] = dataset.X
    Y[0, :n_sites, :n_species] = dataset.Y
    response_mask[0, :n_sites, :n_species] = dataset.response_mask
    site_mask[0, :n_sites] = True
    species_mask[0, :n_species] = True
    return {
        "X": tf.constant(X), "Y": tf.constant(Y),
        "response_mask": tf.constant(response_mask),
        "site_mask": tf.constant(site_mask), "species_mask": tf.constant(species_mask),
    }


def _weighted_aggregate(rows: list[dict], family: str, key: str) -> float:
    total_weight = sum(r["marginal"][family]["element_count"] for r in rows)
    weighted_sum = sum(
        r["marginal"][family][key] * r["marginal"][family]["element_count"] for r in rows
    )
    return weighted_sum / total_weight


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument("--context-seeds", type=str, default=None,
                         help="Comma-separated override for FIXED_VALIDATION_CONTEXTS.")
    parser.add_argument("--report", type=Path,
                         default=Path("docs/generative_neural_hmsc_iid_v3_fixed_validation_candidate_2026-09-27.json"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    context_seeds = (
        [int(s) for s in args.context_seeds.split(",")] if args.context_seeds else FIXED_VALIDATION_CONTEXTS
    )

    model = GenerativeIidOrbitPosteriorModel(max_sites=MAX_SITES, max_species=MAX_SPECIES)
    # Build variables with a dummy forward pass before restoring.
    dummy_X = np.zeros((1, MAX_SITES, 2), dtype=np.float32)
    dummy_X[..., 0] = 1.0  # intercept column must be 1 for active (masked) sites
    dummy_inputs = {
        "X": tf.constant(dummy_X),
        "Y": tf.zeros([1, MAX_SITES, MAX_SPECIES], tf.float32),
        "response_mask": tf.ones([1, MAX_SITES, MAX_SPECIES], tf.bool),
        "site_mask": tf.ones([1, MAX_SITES], tf.bool),
        "species_mask": tf.ones([1, MAX_SPECIES], tf.bool),
    }
    model(dummy_inputs, training=False, refine=False)
    # Per-variable checksums, not just trainable_variables[0]: a whole-model
    # tf.train.Checkpoint silently drops self.blocks (the four
    # MaskedBipartiteAttentionBlock encoder layers, held in a bare Python
    # list) with no error from assert_existing_objects_matched() -- checking
    # only variable[0] (which happens to live outside self.blocks) missed
    # this entirely. model.save_weights()/load_weights() (Keras's own
    # serialization, matching v1/v2's own generative_iid_artifact.py) is
    # used instead, verified via a round-trip checksum test covering all
    # 154 variables.
    checksums_before = [float(tf.reduce_sum(tf.abs(v))) for v in model.trainable_variables]
    model.load_weights(args.checkpoint_path)
    checksums_after = [float(tf.reduce_sum(tf.abs(v))) for v in model.trainable_variables]
    unchanged = [
        i for i, (before, after) in enumerate(zip(checksums_before, checksums_after))
        if before == after
    ]
    if unchanged:
        raise RuntimeError(
            f"{len(unchanged)}/{len(checksums_before)} trainable variables unchanged "
            f"before/after restore -- checkpoint did not fully load. Unchanged indices: {unchanged}"
        )
    print(f"restored checkpoint from {args.checkpoint_path} "
          f"(all {len(checksums_before)} trainable variables confirmed changed)", flush=True)

    layout = model.layout
    rows = []
    for index_offset, context_seed in enumerate(context_seeds):
        index = FIXED_VALIDATION_CONTEXTS.index(context_seed) if context_seed in FIXED_VALIDATION_CONTEXTS else index_offset
        dataset = _build_context(context_seed, index)
        inputs = _single_context_inputs(dataset)
        posterior = model(inputs, training=False, refine=False)
        draws = posterior.sample(POSTERIOR_DRAWS, seed=context_seed).numpy()[:, 0, :]
        row = evaluate_state_draws(dataset, draws, layout=layout, method="v3_candidate")
        rows.append(row)
        if (index_offset + 1) % 20 == 0 or index_offset == 0:
            print(f"[{index_offset + 1}/{len(context_seeds)}] context {context_seed}: "
                  f"assoc_corr={row['association_truth_correlation']:.4f} "
                  f"beta_cov95={row['marginal']['Beta']['coverage_95']:.4f}", flush=True)

    assoc_corr = np.array([r["association_truth_correlation"] for r in rows])
    site_richness = np.array([r["site_richness_90_coverage"] for r in rows])

    summary = {
        "n_contexts_scored": len(rows),
        "beta_coverage_95": _weighted_aggregate(rows, "Beta", "coverage_95"),
        "r_coverage_95": _weighted_aggregate(rows, "R", "coverage_95"),
        "alpha_coverage_95": _weighted_aggregate(rows, "alpha", "coverage_95"),
        "log_tau_coverage_95": _weighted_aggregate(rows, "log_tau", "coverage_95"),
        "association_truth_correlation_median": float(np.median(assoc_corr)),
        "association_truth_correlation_p10": float(np.percentile(assoc_corr, 10)),
        "site_richness_90_coverage": float(np.mean(site_richness)),
        "association_rmse_mean": float(np.mean([r["association_rmse"] for r in rows])),
        "random_effect_rmse_mean": float(np.mean([r["random_effect_rmse"] for r in rows])),
        "masked_cell_brier_mean": float(np.mean([r["masked_cell_brier"] for r in rows])),
        "masked_cell_log_loss_mean": float(np.mean([r["masked_cell_log_loss"] for r in rows])),
    }

    gate_results = {}
    for gate_name, (lo, hi) in GATE_THRESHOLDS.items():
        value = summary[gate_name]
        passed = (value >= lo) if hi is None else (lo <= value <= hi)
        gate_results[gate_name] = {"value": value, "threshold": [lo, hi], "pass": bool(passed)}

    report = {
        "protocol": "generative_neural_hmsc_iid_probit_v3_plain_elbo",
        "stage": "fixed_validation_candidate",
        "checkpoint_path": args.checkpoint_path,
        "n_contexts": len(context_seeds),
        "summary": summary,
        "gates": gate_results,
        "all_scored_gates_pass": all(g["pass"] for g in gate_results.values()),
        "explicit_non_claims": (
            "This scores only the candidate-only gates (marginal coverage, association-vs-"
            "truth, predictive coverage). The MCMC-comparator gate and the no-latent-ablation "
            "gate are NOT scored here -- separate follow-up stages."
        ),
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"summary": summary, "gates": {k: v["pass"] for k, v in gate_results.items()}}, indent=2))
    print(f"\nwrote {args.report}")


if __name__ == "__main__":
    main()
