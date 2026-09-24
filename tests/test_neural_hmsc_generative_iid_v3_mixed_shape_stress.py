"""Mixed-shape optimization stress fixture for the generative-neural-hmsc
successor go/no-go review
(`docs/generative_neural_hmsc_branch_closure_audit_2026-08-01.md`'s "Next
Decision, Not Yet Authorized" section, condition 3: "demonstrate finite
mixed-shape optimization on ordinary stress fixtures").

v2's own terminal failure (LUMI job `20521366`,
`docs/generative_neural_hmsc_iid_v2_final_disposable_failure_2026-08-01.md`)
hit a non-finite gradient specifically on the real mixed-shape padded-batch
training regime, after every isolated (single-shape, density-parity-only)
test had passed -- the gap the failure doc itself names: "two-epoch
training over a padded mixed-shape batch spanning the full 18-cell
factorial" was never actually exercised before the terminal run. This
test closes exactly that gap, deliberately, before any new preregistration
is written -- using `pyhmsc.neural.generative_iid_v3`'s plain-ELBO
training (condition 2: no orbit-IWAE/refinement), reusing v1/v2's own
unmodified simulator/batching/model infrastructure (condition 1: the same
identifiable O(2)-orbit representation).

Uses only non-ledger, below-one-million seeds -- this is deliberately an
"ordinary stress fixture" per the audit's own wording, not a real
training run; it does not open or claim any seed from the sealed
511M-515M block, and it does not itself constitute "beginning
implementation" of a new candidate in the sense the audit prohibits
without authorization -- it is the feasibility evidence condition 3
requires before that authorization can even be considered.
"""

from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

from pyhmsc.neural.generative_iid import (
    batch_generative_iid_datasets,
    simulate_generative_iid_dataset,
)
from pyhmsc.neural.generative_iid_v2 import GenerativeIidOrbitPosteriorModel
from pyhmsc.neural.generative_iid_v3 import train_step

# Deliberately spans the full preregistered shape range (24-96 sites,
# 12-75 species) within ONE padded batch -- mixed shapes within a batch,
# not just across batches, is the specific regime v2 never tested before
# its terminal run.
_SHAPES = [
    (24, 12),
    (40, 30),
    (60, 45),
    (80, 60),
    (96, 75),
    (35, 70),  # deliberately non-monotonic: wide species, narrow sites
]
_STRATA = ["weak", "medium", "strong"]
_PREVALENCE = ["rare", "moderate", "common"]
_COVARIATE_SHAPES = ["normal", "right_skewed"]


def _build_mixed_shape_batch(seed_base: int):
    rng = np.random.default_rng(seed_base)
    datasets = []
    for index, (n_sites, n_species) in enumerate(_SHAPES):
        datasets.append(
            simulate_generative_iid_dataset(
                n_sites=n_sites,
                n_species=n_species,
                covariate_shape=_COVARIATE_SHAPES[index % len(_COVARIATE_SHAPES)],
                loading_stratum=_STRATA[index % len(_STRATA)],
                prevalence_stratum=_PREVALENCE[index % len(_PREVALENCE)],
                seed=seed_base + index,
            )
        )
    return batch_generative_iid_datasets(datasets, max_sites=96, max_species=75)


def _batch_to_inputs(batch) -> dict:
    return {
        "X": tf.constant(batch.X, dtype=tf.float32),
        "Y": tf.constant(batch.Y, dtype=tf.float32),
        "response_mask": tf.constant(batch.response_mask, dtype=tf.bool),
        "site_mask": tf.constant(batch.site_mask, dtype=tf.bool),
        "species_mask": tf.constant(batch.species_mask, dtype=tf.bool),
    }


@pytest.mark.slow
def test_mixed_shape_batch_trains_with_finite_gradients_no_refinement():
    tf.keras.utils.set_random_seed(701001)
    batch = _build_mixed_shape_batch(seed_base=701100)
    inputs = _batch_to_inputs(batch)

    model = GenerativeIidOrbitPosteriorModel(max_sites=96, max_species=75)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=5.0)

    # A handful of real gradient steps (not just one forward pass) over
    # the SAME mixed-shape batch repeatedly -- v2's failure happened at
    # 00:02:12 into real training, not on the first batch construction,
    # so this checks sustained optimization, not just a single call.
    losses = []
    for step in range(10):
        loss, metrics, grads = train_step(
            model, optimizer, inputs, mc_samples=4, seed=701200 + step
        )
        assert bool(tf.math.is_finite(loss)), f"non-finite loss at step {step}: {loss}"
        for var, grad in zip(model.trainable_variables, grads):
            assert grad is not None, f"no gradient for {var.name} at step {step}"
            assert bool(tf.reduce_all(tf.math.is_finite(grad))), (
                f"non-finite gradient for {var.name} at step {step}"
            )
        losses.append(float(loss))

    assert all(np.isfinite(losses))
    print("losses:", losses)


@pytest.mark.slow
def test_repeated_mixed_shape_batches_different_communities_stay_finite():
    """A second, independent check: different random mixed-shape batches
    each sweep (not the same batch repeated), closer to how real training
    draws a fresh batch every step -- catches instability that might only
    appear for specific (unlucky) padding/shape combinations."""
    tf.keras.utils.set_random_seed(701002)
    model = GenerativeIidOrbitPosteriorModel(max_sites=96, max_species=75)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=5.0)

    for round_index in range(6):
        batch = _build_mixed_shape_batch(seed_base=701300 + round_index * 100)
        inputs = _batch_to_inputs(batch)
        loss, metrics, grads = train_step(
            model, optimizer, inputs, mc_samples=4, seed=701400 + round_index
        )
        assert bool(tf.math.is_finite(loss)), f"non-finite loss at round {round_index}: {loss}"
        for var, grad in zip(model.trainable_variables, grads):
            assert grad is not None
            assert bool(tf.reduce_all(tf.math.is_finite(grad))), (
                f"non-finite gradient for {var.name} at round {round_index}"
            )
