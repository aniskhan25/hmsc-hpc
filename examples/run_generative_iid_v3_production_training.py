"""Production training for `generative_neural_hmsc_iid_probit_v3_plain_elbo`
(`docs/generative_neural_hmsc_iid_v3_preregistration_2026-09-25.md`,
stage 2). Fits `GenerativeIidOrbitPosteriorModel` (unchanged from v2,
called with `refine=False`) via `pyhmsc.neural.generative_iid_v3`'s
plain multi-sample ELBO (no importance weighting, no refinement,
`log_tau` clipped to `[-2, 2]`) -- validated at ledger-tracked scale by
the disposable gate
(`docs/generative_neural_hmsc_iid_v3_disposable_gate_result_2026-09-25.md`).

Training contract matches v1/v2's own (`324` communities, `2` response
realizations each -- reused corpus design, not re-derived): `200`
epochs, batch size `4`, `4` MC samples/step, Adam with cosine learning-
rate decay, gradient-norm clipping `5.0`.

Opens `production_training_contexts` (`851200001`-`851200324`).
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
from pyhmsc.neural.generative_iid_v3 import train_step

MAX_SITES = 96
MAX_SPECIES = 75

PRODUCTION_TRAINING_CONTEXTS = list(range(851200001, 851200325))  # 324
N_RESPONSE_REALIZATIONS = 2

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
# 324 = 18 factorial cells x 18 (site, species) shape bins, spanning
# the full preregistered range -- deliberately diverse and mixed within
# batches, matching the disposable gate's own convention at larger
# scale.
_SHAPE_BINS = [
    (24, 12), (24, 40), (24, 75),
    (45, 12), (45, 40), (45, 75),
    (60, 12), (60, 40), (60, 75),
    (75, 12), (75, 40), (75, 75),
    (96, 12), (96, 40), (96, 75),
    (35, 65), (50, 20), (85, 55),
]
assert len(_SHAPE_BINS) == 18

MODEL_SEED = 851900001
SHUFFLE_SEED = 851900002

BATCH_SIZE = 4
EPOCHS = 200
MC_SAMPLES = 4
INITIAL_LR = 1e-3
FINAL_LR = 1e-5
GRAD_CLIP_NORM = 5.0


def _build_contexts() -> list:
    datasets = []
    for index, context_seed in enumerate(PRODUCTION_TRAINING_CONTEXTS):
        loading, prevalence, covariate = _FACTORIAL[index % len(_FACTORIAL)]
        n_sites, n_species = _SHAPE_BINS[(index // len(_FACTORIAL)) % len(_SHAPE_BINS)]
        for realization in range(N_RESPONSE_REALIZATIONS):
            datasets.append(
                simulate_generative_iid_dataset(
                    n_sites=n_sites, n_species=n_species,
                    covariate_shape=covariate, loading_stratum=loading,
                    prevalence_stratum=prevalence,
                    seed=context_seed, response_realization=realization,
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


def _cosine_lr(step: int, total_steps: int) -> float:
    progress = min(step / max(total_steps - 1, 1), 1.0)
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return FINAL_LR + (INITIAL_LR - FINAL_LR) * cosine


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--workdir", type=Path,
                         default=Path("/private/tmp/generative_iid_v3_production_training"))
    parser.add_argument("--report", type=Path,
                         default=Path("docs/generative_neural_hmsc_iid_v3_production_training_2026-09-25.json"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "protocol": "generative_neural_hmsc_iid_probit_v3_plain_elbo",
        "stage": "production_training",
        "n_contexts": len(PRODUCTION_TRAINING_CONTEXTS),
        "n_response_realizations": N_RESPONSE_REALIZATIONS,
        "model_seed": MODEL_SEED,
        "shuffle_seed": SHUFFLE_SEED,
        "batch_size": BATCH_SIZE,
        "epochs": args.epochs,
        "mc_samples": MC_SAMPLES,
        "initial_lr": INITIAL_LR,
        "final_lr": FINAL_LR,
        "grad_clip_norm": GRAD_CLIP_NORM,
    }

    print(f"simulating {len(PRODUCTION_TRAINING_CONTEXTS)} contexts x "
          f"{N_RESPONSE_REALIZATIONS} realizations...", flush=True)
    t_sim0 = time.time()
    datasets = _build_contexts()
    print(f"simulated {len(datasets)} training units in {time.time()-t_sim0:.1f}s", flush=True)

    tf.keras.utils.set_random_seed(MODEL_SEED)
    model = GenerativeIidOrbitPosteriorModel(max_sites=MAX_SITES, max_species=MAX_SPECIES)
    optimizer = tf.keras.optimizers.Adam(learning_rate=INITIAL_LR, clipnorm=GRAD_CLIP_NORM)

    rng = np.random.default_rng(SHUFFLE_SEED)
    n_units = len(datasets)
    batches_per_epoch = -(-n_units // BATCH_SIZE)
    total_steps = args.epochs * batches_per_epoch

    loss_history = []
    step = 0
    any_non_finite = False
    t_train0 = time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(n_units)
        epoch_losses = []
        for batch_start in range(0, n_units, BATCH_SIZE):
            batch_indices = order[batch_start:batch_start + BATCH_SIZE]
            optimizer.learning_rate.assign(_cosine_lr(step, total_steps))
            batch = batch_generative_iid_datasets(
                [datasets[i] for i in batch_indices], max_sites=MAX_SITES, max_species=MAX_SPECIES,
            )
            inputs = _batch_to_inputs(batch)
            loss, metrics, grads = train_step(
                model, optimizer, inputs, mc_samples=MC_SAMPLES, seed=MODEL_SEED + 10_000 + step,
            )
            loss_finite = bool(tf.math.is_finite(loss))
            grads_finite = all(g is None or bool(tf.reduce_all(tf.math.is_finite(g))) for g in grads)
            if not (loss_finite and grads_finite):
                any_non_finite = True
                print(f"STOPPING: non-finite at epoch {epoch} step {step}", flush=True)
                break
            epoch_losses.append(float(loss))
            step += 1
        if any_non_finite:
            break
        mean_epoch_loss = float(np.mean(epoch_losses))
        loss_history.append(mean_epoch_loss)
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch}: loss={mean_epoch_loss:.4f} "
                  f"lr={float(optimizer.learning_rate.numpy()):.2e} "
                  f"elapsed={time.time()-t_train0:.1f}s", flush=True)
            report["loss_history_so_far"] = loss_history
            args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    train_wall_clock = time.time() - t_train0

    report["train_wall_clock_seconds"] = train_wall_clock
    report["loss_history_every_10_epochs"] = loss_history[::10] + ([loss_history[-1]] if loss_history else [])
    report["final_loss"] = loss_history[-1] if loss_history else None
    report["any_non_finite"] = any_non_finite
    report["epochs_completed"] = len(loss_history)

    if not any_non_finite:
        checkpoint_dir = args.workdir / "checkpoint"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # NOTE: tf.train.Checkpoint(model=model).save(...) silently drops
        # self.blocks (the four MaskedBipartiteAttentionBlock encoder
        # layers, held in a bare Python list in
        # GenerativeIidOrbitPosteriorModel.__init__) -- the checkpoint file
        # ends up with only 34 of 154 trainable variables, with no error at
        # save OR restore time (assert_consumed() on restore still passes,
        # since the checkpoint file legitimately never contained those
        # variables). model.save_weights()/load_weights() (Keras's own
        # serialization, used unchanged by v1/v2's own
        # generative_iid_artifact.py) walks all sublayers correctly,
        # verified via a round-trip checksum test covering all 154
        # variables. Use that, not tf.train.Checkpoint, for this model.
        checkpoint_path = str(checkpoint_dir / "generative_iid_v3_production.weights.h5")
        model.save_weights(checkpoint_path)
        variable_manifest_sha256 = None
        import hashlib
        digest = hashlib.sha256()
        for variable in model.trainable_variables:
            digest.update(np.ascontiguousarray(variable.numpy()).tobytes())
        variable_manifest_sha256 = digest.hexdigest()
        report["checkpoint"] = {
            "path": str(checkpoint_path),
            "variable_manifest_sha256": variable_manifest_sha256,
        }

    report["decision"] = (
        "production_training_complete_final_epoch_selected" if not any_non_finite
        else "production_training_failed_non_finite"
    )
    report["explicit_non_claims"] = (
        "Production training fits the encoder via plain-ELBO density estimation only. It does "
        "not itself pass or fail any Fixed Validation gate -- that is stage 3, not this stage's."
    )
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "loss_history_so_far"}, indent=2, sort_keys=True))
    print(f"\nwrote {args.report}")


if __name__ == "__main__":
    main()
