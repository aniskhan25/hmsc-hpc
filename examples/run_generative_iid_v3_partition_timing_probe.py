"""One-off timing probe (not a protocol stage) for
`generative_neural_hmsc_iid_probit_v3_plain_elbo`'s production training:
measure real per-step cost at production batch/shape settings on LUMI,
to decide `small` (CPU) vs `small-g` (GPU) before submitting the real
`324`-context, `200`-epoch job. Non-ledger seeds, no protocol seed
opened.
"""

from __future__ import annotations

import time

import numpy as np
import tensorflow as tf

from pyhmsc.neural.generative_iid import batch_generative_iid_datasets, simulate_generative_iid_dataset
from pyhmsc.neural.generative_iid_v2 import GenerativeIidOrbitPosteriorModel
from pyhmsc.neural.generative_iid_v3 import train_step

STRATA = ["weak", "medium", "strong"]
PREVALENCE = ["rare", "moderate", "common"]
COVARIATE_SHAPES = ["normal", "right_skewed"]
SHAPES = [(24, 12), (40, 30), (60, 45), (80, 60), (96, 75), (35, 70)]


def main() -> None:
    print("GPUs visible:", tf.config.list_physical_devices("GPU"), flush=True)

    tf.keras.utils.set_random_seed(779301)
    rng = np.random.default_rng(779302)

    datasets = []
    for i in range(20):
        n_sites, n_species = SHAPES[i % len(SHAPES)]
        datasets.append(simulate_generative_iid_dataset(
            n_sites=n_sites, n_species=n_species,
            covariate_shape=COVARIATE_SHAPES[i % 2], loading_stratum=STRATA[i % 3],
            prevalence_stratum=PREVALENCE[i % 3], seed=779400 + i,
        ))

    model = GenerativeIidOrbitPosteriorModel(max_sites=96, max_species=75)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=5.0)

    def make_inputs(indices):
        batch = batch_generative_iid_datasets([datasets[i] for i in indices], max_sites=96, max_species=75)
        return {
            "X": tf.constant(batch.X, tf.float32), "Y": tf.constant(batch.Y, tf.float32),
            "response_mask": tf.constant(batch.response_mask, tf.bool),
            "site_mask": tf.constant(batch.site_mask, tf.bool), "species_mask": tf.constant(batch.species_mask, tf.bool),
        }

    t0 = time.time()
    train_step(model, optimizer, make_inputs(rng.choice(20, size=4, replace=False)), mc_samples=4, seed=1)
    print(f"warmup step: {time.time()-t0:.3f}s", flush=True)

    N = 30
    t0 = time.time()
    for step in range(N):
        idx = rng.choice(20, size=4, replace=False)
        train_step(model, optimizer, make_inputs(idx), mc_samples=4, seed=2 + step)
    elapsed = time.time() - t0
    per_step = elapsed / N
    print(f"{N} steps: {elapsed:.3f}s total, {per_step:.4f}s/step", flush=True)

    steps_per_epoch = -(-648 // 4)  # 324 contexts x 2 realizations, batch 4
    total_steps = steps_per_epoch * 200
    print(f"steps/epoch (648 units, batch 4): {steps_per_epoch}")
    print(f"total steps (200 epochs): {total_steps}")
    print(f"estimated total wall clock: {total_steps * per_step / 3600:.2f}h")


if __name__ == "__main__":
    main()
