"""Ordinary-fixture tests for the Neural-HMSC flow-transport v0.1 Set
Transformer encoder.

Per the preregistration
(``docs/neural_hmsc_flow_transport_v0_1_preregistration_2026-08-04.md``), no
seed from the reserved ledger is opened here and no simulation/MCMC corpus
is generated.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from pyhmsc.neural.flow_transport import SetTransformerEncoder


def test_encoder_output_shape():
    tf.random.set_seed(0)
    encoder = SetTransformerEncoder(dim=32, num_heads=4, n_blocks=2)
    n_sites, n_species = 15, 4
    X = tf.random.normal([2, n_sites, 3])
    Y = tf.cast(tf.random.uniform([2, n_sites, n_species]) < 0.5, tf.float32)
    context = encoder(X, Y)
    assert context.shape == (2, n_species, 32)
    assert bool(tf.reduce_all(tf.math.is_finite(context)))


def test_encoder_is_invariant_to_site_order():
    tf.random.set_seed(0)
    encoder = SetTransformerEncoder(dim=32, num_heads=4, n_blocks=2)
    n_sites, n_species = 15, 4
    X = tf.random.normal([1, n_sites, 3])
    Y = tf.cast(tf.random.uniform([1, n_sites, n_species]) < 0.5, tf.float32)
    context = encoder(X, Y)

    site_perm = tf.random.shuffle(tf.range(n_sites))
    context_permuted = encoder(
        tf.gather(X, site_perm, axis=1), tf.gather(Y, site_perm, axis=1)
    )
    np.testing.assert_allclose(
        context.numpy(), context_permuted.numpy(), atol=1e-4
    )


def test_encoder_is_equivariant_to_species_order():
    tf.random.set_seed(0)
    encoder = SetTransformerEncoder(dim=32, num_heads=4, n_blocks=2)
    n_sites, n_species = 15, 4
    X = tf.random.normal([1, n_sites, 3])
    Y = tf.cast(tf.random.uniform([1, n_sites, n_species]) < 0.5, tf.float32)
    context = encoder(X, Y)

    species_perm = tf.random.shuffle(tf.range(n_species))
    context_permuted = encoder(X, tf.gather(Y, species_perm, axis=2))
    expected = tf.gather(context, species_perm, axis=1)
    np.testing.assert_allclose(
        context_permuted.numpy(), expected.numpy(), atol=1e-4
    )


def test_encoder_species_axis_shares_information_across_species():
    """Unlike mean-pooling DeepSets, species-axis self-attention means one
    species' context can depend on other species' data -- change one
    species' response and other species' context vectors should move too.
    This is the specific expressiveness gap the redesign targets."""
    tf.random.set_seed(1)
    encoder = SetTransformerEncoder(dim=32, num_heads=4, n_blocks=2)
    n_sites, n_species = 15, 4
    X = tf.random.normal([1, n_sites, 3])
    Y = tf.cast(tf.random.uniform([1, n_sites, n_species]) < 0.5, tf.float32)
    context_before = encoder(X, Y)

    Y_perturbed = Y.numpy().copy()
    Y_perturbed[0, :, 0] = 1.0 - Y_perturbed[0, :, 0]  # flip species 0 entirely
    context_after = encoder(X, tf.constant(Y_perturbed))

    other_species_diff = np.abs(
        context_before.numpy()[0, 1:] - context_after.numpy()[0, 1:]
    )
    assert np.max(other_species_diff) > 1e-3
