"""Ordinary-fixture tests for the combined `FlowTransport` (encoder + flow
matching + RK4 integration) and its flow-matching training loss.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from pyhmsc.neural.flow_transport import FlowTransport, flow_matching_loss


def _make_transport(seed: int = 3) -> FlowTransport:
    tf.random.set_seed(seed)
    return FlowTransport(
        n_covariates=3, hidden_units=16, num_heads=4, n_blocks=2, n_ode_steps=8
    )


def test_forward_and_forward_with_log_det_jacobian_agree_on_beta():
    transport = _make_transport()
    n_sites, n_species = 10, 5
    X = tf.random.normal([1, n_sites, 3])
    Y = tf.cast(tf.random.uniform([1, n_sites, n_species]) < 0.5, tf.float32)
    context = transport.encode_context(X, Y)

    z = tf.random.normal([2, 3, n_species])
    beta = transport.forward(z, context)
    beta2, log_det = transport.forward_with_log_det_jacobian(z, context)

    assert beta.shape == (2, 3, n_species)
    assert log_det.shape == (2,)
    np.testing.assert_allclose(beta.numpy(), beta2.numpy(), atol=1e-6)
    assert bool(tf.reduce_all(tf.math.is_finite(beta)))
    assert bool(tf.reduce_all(tf.math.is_finite(log_det)))


def test_log_det_jacobian_is_sum_of_per_species_contributions():
    """The transform is block-diagonal across species (each species' z_j ->
    beta_j map depends only on that species' own context), so the joint
    log-det-Jacobian must equal the sum of per-species log-dets computed
    independently -- this is the property the preregistration relies on to
    justify summing over species rather than needing a full cross-species
    Jacobian."""
    transport = _make_transport(seed=4)
    n_sites, n_species = 8, 3
    X = tf.random.normal([1, n_sites, 3])
    Y = tf.cast(tf.random.uniform([1, n_sites, n_species]) < 0.5, tf.float32)
    context = transport.encode_context(X, Y)

    z = tf.random.normal([1, 3, n_species])
    _, joint_log_det = transport.forward_with_log_det_jacobian(z, context)

    per_species_sum = 0.0
    for species in range(n_species):
        z_species = z[:, :, species : species + 1]
        context_species = context[species : species + 1, :]
        _, log_det_species = transport.forward_with_log_det_jacobian(
            z_species, context_species
        )
        per_species_sum += float(log_det_species[0])

    np.testing.assert_allclose(float(joint_log_det[0]), per_species_sum, atol=1e-5)


def test_log_det_jacobian_matches_finite_difference_for_the_real_nonlinear_field():
    """The closed-form linear-ODE test
    (`test_neural_hmsc_flow_transport_ode.py`) only exercises the augmented
    integrator for a deliberately linear vector field. This checks the
    exact log-det-Jacobian against a numerical (finite-difference) Jacobian
    of the *actual* nonlinear neural vector field -- the check that ruled
    out a real bug when an early HMC validation appeared to show a mean
    mismatch (which turned out to be a test-script bug, not a module bug;
    see `test_neural_hmsc_flow_transport_hmc.py`)."""
    tf.random.set_seed(11)
    transport = FlowTransport(
        n_covariates=2, hidden_units=16, num_heads=4, n_blocks=2, n_ode_steps=8
    )
    n_sites, n_species = 60, 1
    X = tf.random.normal([1, n_sites, 2])
    Y = tf.cast(tf.random.uniform([1, n_sites, n_species]) < 0.5, tf.float32)
    context = transport.encode_context(X, Y)

    z0 = tf.constant([[[0.3], [-0.5]]], dtype=tf.float64)  # [1, 2, 1]
    _, exact_log_det = transport.forward_with_log_det_jacobian(z0, context)

    eps = 1e-5
    jacobian = np.zeros((2, 2))
    z0_np = z0.numpy()
    for i in range(2):
        perturbation = np.zeros_like(z0_np)
        perturbation[0, i, 0] = eps
        beta_plus = transport.forward(tf.constant(z0_np + perturbation), context).numpy()
        beta_minus = transport.forward(tf.constant(z0_np - perturbation), context).numpy()
        jacobian[:, i] = (beta_plus[0, :, 0] - beta_minus[0, :, 0]) / (2 * eps)

    _, numerical_log_det = np.linalg.slogdet(jacobian)
    # atol=2e-3, not tighter: `tf.random.set_seed` resets the global seed but
    # not TF's internal per-op seed counter, so this untrained network's
    # exact realized weights -- and therefore this finite-difference-vs-
    # exact-Jacobian residual, which depends on the local curvature of
    # whatever specific random field got realized -- are not fully pinned
    # down by `tf.random.set_seed(11)` alone when other tests ran earlier in
    # the same pytest process and created random ops of their own. A broken
    # divergence computation (e.g. dropping the trace term) misses by
    # orders of magnitude more than this, so this tolerance still catches
    # real bugs; it only absorbs realization-dependent numerical noise.
    np.testing.assert_allclose(
        float(exact_log_det.numpy()[0]), numerical_log_det, atol=2e-3
    )


def test_flow_matching_loss_is_finite_and_decreases_with_training():
    """Each step's loss is a stochastic estimate (fresh x0/t draws every
    call), so a single last-vs-first comparison is noisy; compare the
    average over the first and last 10 of 200 steps instead."""
    transport = _make_transport(seed=5)
    n_species = 6
    context_dim = 32
    context = tf.random.normal([n_species, context_dim])
    x1 = tf.random.normal([n_species, 3])

    optimizer = tf.keras.optimizers.Adam(learning_rate=5e-3)
    losses = []
    for step in range(200):
        with tf.GradientTape() as tape:
            loss = flow_matching_loss(transport.vector_field, x1, context, seed=step)
        grads = tape.gradient(loss, transport.vector_field.trainable_variables)
        optimizer.apply_gradients(zip(grads, transport.vector_field.trainable_variables))
        losses.append(float(loss))

    assert all(np.isfinite(losses))
    assert np.mean(losses[-10:]) < np.mean(losses[:10])
