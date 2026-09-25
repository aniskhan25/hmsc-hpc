"""Disposable gate for `generative_neural_hmsc_iid_probit_v3_plain_elbo`
(`docs/generative_neural_hmsc_iid_v3_preregistration_2026-09-25.md`,
stage 1): confirm finite optimization holds at real, ledger-tracked
corpus scale -- extending the go/no-go review's own non-ledger
synthetic-stress-batch evidence
(`docs/generative_neural_hmsc_iid_v3_go_no_go_review_2026-09-24.md`) to
the real disposable-scale pipeline, not re-litigating whether the
`log_tau` clip works (already shown) but confirming it holds over a
full disposable run, not just `20`-`30` steps on one synthetic batch.

Not a statistical evaluation -- passes/fails purely on finiteness
(loss, gradients, weights) throughout training and on a heldout
validation panel. Statistical gates (marginal/association/joint/
predictive/MCMC-comparator) are Fixed Validation's job (stage 3), not
this stage's.

Opens `disposable_training_contexts` (`851000001`-`851000018`) and
`disposable_validation_contexts` (`851100001`-`851100018`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from pyhmsc.neural.generative_iid import (
    batch_generative_iid_datasets,
    simulate_generative_iid_dataset,
)
from pyhmsc.neural.generative_iid_v2 import GenerativeIidOrbitPosteriorModel
from pyhmsc.neural.generative_iid_v3 import standard_elbo_loss, train_step

MAX_SITES = 96
MAX_SPECIES = 75

DISPOSABLE_TRAINING_CONTEXTS = list(range(851000001, 851000019))  # 18
DISPOSABLE_VALIDATION_CONTEXTS = list(range(851100001, 851100019))  # 18

# 18-cell factorial, matching v1/v2's own disposable-stage convention.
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

# Deliberately mixed shapes across the 18 cells, spanning the full
# preregistered range -- cycling through the same diverse set used in
# the go/no-go review's own stress fixture, now at ledger scale.
_SHAPES = [
    (24, 12), (40, 30), (60, 45), (80, 60), (96, 75), (35, 70),
    (50, 20), (70, 50), (30, 65), (90, 40), (45, 15), (65, 55),
]

MODEL_SEED = 851900001
SHUFFLE_SEED = 851900002

BATCH_SIZE = 4
TRAIN_STEPS = 60
MC_SAMPLES = 4
LEARNING_RATE = 1e-3
GRAD_CLIP_NORM = 5.0


def _build_contexts(context_seeds: list[int]):
    datasets = []
    for index, context_seed in enumerate(context_seeds):
        loading, prevalence, covariate = _FACTORIAL[index % len(_FACTORIAL)]
        n_sites, n_species = _SHAPES[index % len(_SHAPES)]
        datasets.append(
            simulate_generative_iid_dataset(
                n_sites=n_sites, n_species=n_species,
                covariate_shape=covariate,
                loading_stratum=loading,
                prevalence_stratum=prevalence,
                seed=context_seed,
            )
        )
    return datasets


def _batch_to_inputs(batch) -> dict:
    return {
        "X": tf.constant(batch.X, dtype=tf.float32),
        "Y": tf.constant(batch.Y, dtype=tf.float32),
        "response_mask": tf.constant(batch.response_mask, dtype=tf.bool),
        "site_mask": tf.constant(batch.site_mask, dtype=tf.bool),
        "species_mask": tf.constant(batch.species_mask, dtype=tf.bool),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path,
                         default=Path("docs/generative_neural_hmsc_iid_v3_disposable_gate_2026-09-25.json"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    report: dict = {
        "protocol": "generative_neural_hmsc_iid_probit_v3_plain_elbo",
        "stage": "disposable_gate",
        "disposable_training_contexts": DISPOSABLE_TRAINING_CONTEXTS,
        "disposable_validation_contexts": DISPOSABLE_VALIDATION_CONTEXTS,
        "model_seed": MODEL_SEED,
        "shuffle_seed": SHUFFLE_SEED,
        "batch_size": BATCH_SIZE,
        "train_steps": TRAIN_STEPS,
        "mc_samples": MC_SAMPLES,
        "learning_rate": LEARNING_RATE,
        "steps": [],
    }

    print("simulating disposable_training_contexts...", flush=True)
    train_datasets = _build_contexts(DISPOSABLE_TRAINING_CONTEXTS)
    print("simulating disposable_validation_contexts...", flush=True)
    validation_datasets = _build_contexts(DISPOSABLE_VALIDATION_CONTEXTS)

    tf.keras.utils.set_random_seed(MODEL_SEED)
    model = GenerativeIidOrbitPosteriorModel(max_sites=MAX_SITES, max_species=MAX_SPECIES)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE, clipnorm=GRAD_CLIP_NORM)

    rng = np.random.default_rng(SHUFFLE_SEED)
    n_train = len(train_datasets)
    t0 = time.time()
    any_non_finite = False
    for step in range(TRAIN_STEPS):
        batch_indices = rng.choice(n_train, size=min(BATCH_SIZE, n_train), replace=False)
        batch = batch_generative_iid_datasets(
            [train_datasets[i] for i in batch_indices],
            max_sites=MAX_SITES, max_species=MAX_SPECIES,
        )
        inputs = _batch_to_inputs(batch)
        loss, metrics, grads = train_step(
            model, optimizer, inputs, mc_samples=MC_SAMPLES, seed=MODEL_SEED + 1000 + step,
        )
        loss_finite = bool(tf.math.is_finite(loss))
        grads_finite = all(
            g is None or bool(tf.reduce_all(tf.math.is_finite(g))) for g in grads
        )
        weights_finite = all(
            bool(tf.reduce_all(tf.math.is_finite(v))) for v in model.trainable_variables
        )
        step_finite = loss_finite and grads_finite and weights_finite
        if not step_finite:
            any_non_finite = True
        report["steps"].append({
            "step": step,
            "loss": float(loss),
            "elbo": float(metrics["elbo"]),
            "log_joint": float(metrics["log_joint"]),
            "log_q": float(metrics["log_q"]),
            "loss_finite": loss_finite,
            "grads_finite": grads_finite,
            "weights_finite": weights_finite,
        })
        if step % 10 == 0 or not step_finite:
            print(f"step {step}: loss={float(loss):.6g} finite={step_finite}", flush=True)
        if not step_finite:
            print(f"STOPPING: non-finite at step {step}", flush=True)
            break
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    train_wall_clock = time.time() - t0

    # Heldout finiteness check on disposable_validation_contexts -- no
    # training on these, just confirm the trained model's own forward
    # pass + loss stays finite on unseen shapes/strata.
    validation_results = []
    if not any_non_finite:
        print("evaluating disposable_validation_contexts...", flush=True)
        for index in range(0, len(validation_datasets), BATCH_SIZE):
            chunk = validation_datasets[index:index + BATCH_SIZE]
            batch = batch_generative_iid_datasets(chunk, max_sites=MAX_SITES, max_species=MAX_SPECIES)
            inputs = _batch_to_inputs(batch)
            loss, metrics = standard_elbo_loss(
                model, inputs, mc_samples=MC_SAMPLES, seed=MODEL_SEED + 5000 + index, training=False,
            )
            finite = bool(tf.math.is_finite(loss))
            validation_results.append({
                "batch_start_index": index, "loss": float(loss), "finite": finite,
            })
            print(f"validation batch @ {index}: loss={float(loss):.6g} finite={finite}", flush=True)

    report["train_wall_clock_seconds"] = train_wall_clock
    report["validation_results"] = validation_results
    report["summary"] = {
        "n_train_steps_completed": len(report["steps"]),
        "all_train_steps_finite": not any_non_finite,
        "all_validation_batches_finite": bool(validation_results) and all(
            v["finite"] for v in validation_results
        ),
        "final_train_loss": report["steps"][-1]["loss"] if report["steps"] else None,
    }
    report["decision"] = (
        "disposable_gate_passed"
        if (report["summary"]["all_train_steps_finite"] and report["summary"]["all_validation_batches_finite"])
        else "disposable_gate_failed_non_finite"
    )
    report["explicit_non_claims"] = (
        "This stage checks finiteness only, at real ledger-tracked corpus scale. It does "
        "not score any statistical gate (marginal, association, joint, predictive, or "
        "MCMC-comparator) -- that is Fixed Validation's job, not this stage's."
    )
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    print(f"\ndecision: {report['decision']}")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
