"""Ordinary-fixture tests for the Neural-HMSC flow-transport v0.1 RK4
integrator and its augmented (log-det-Jacobian) counterpart.

Validated against closed-form ODE solutions, independent of any learned
vector field, per the preregistration's requirement that the augmented-ODE
Jacobian machinery pass a closed-form parity test before any seed opens.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from scipy.linalg import expm

from pyhmsc.neural.flow_transport import (
    rk4_integrate,
    rk4_integrate_with_log_det_jacobian,
)


def test_rk4_integrate_matches_exponential_growth_closed_form():
    """dz/dt = z has the exact solution z(1) = z(0) * e."""

    def exp_field(t, z, context):
        del t, context
        return z

    z0 = tf.constant([[1.0, 2.0, -1.0]], dtype=tf.float64)
    context = tf.zeros([1, 4], dtype=tf.float64)
    z1 = rk4_integrate(exp_field, z0, context, n_steps=16)
    expected = z0.numpy() * np.e
    np.testing.assert_allclose(z1.numpy(), expected, atol=1e-6)


def test_augmented_rk4_matches_linear_ode_closed_form():
    """For dz/dt = A @ z (constant A), the exact solution is
    z(1) = expm(A) @ z(0) and the exact log-det-Jacobian of this linear map
    is log|det(expm(A))| = trace(A) -- a textbook check on the augmented-ODE
    machinery (Chen et al., 2018) independent of any learned vector field."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 3)) * 0.3
    A_tf = tf.constant(A, dtype=tf.float64)

    def linear_field(t, z, context):
        del t, context
        return tf.linalg.matvec(A_tf, z)

    z0 = tf.constant([[1.0, 0.5, -0.5], [0.2, -0.3, 0.7]], dtype=tf.float64)
    context = tf.zeros([2, 4], dtype=tf.float64)
    z1, log_det = rk4_integrate_with_log_det_jacobian(
        linear_field, z0, context, n_steps=16
    )

    expected_z1 = (expm(A) @ z0.numpy().T).T
    expected_log_det = np.trace(A)
    np.testing.assert_allclose(z1.numpy(), expected_z1, atol=1e-7)
    np.testing.assert_allclose(
        log_det.numpy(), np.full(2, expected_log_det), atol=1e-6
    )


def test_augmented_rk4_z_trajectory_matches_plain_rk4():
    """The augmented integrator's z-trajectory must agree with the plain
    (non-augmented) integrator exactly -- the Jacobian bookkeeping must not
    perturb the state trajectory itself."""
    rng = np.random.default_rng(1)
    A = rng.normal(size=(3, 3)) * 0.2
    A_tf = tf.constant(A, dtype=tf.float64)

    def linear_field(t, z, context):
        del t, context
        return tf.linalg.matvec(A_tf, z)

    z0 = tf.constant([[0.3, -0.6, 0.9]], dtype=tf.float64)
    context = tf.zeros([1, 4], dtype=tf.float64)

    z1_plain = rk4_integrate(linear_field, z0, context, n_steps=16)
    z1_augmented, _ = rk4_integrate_with_log_det_jacobian(
        linear_field, z0, context, n_steps=16
    )
    np.testing.assert_allclose(z1_plain.numpy(), z1_augmented.numpy(), atol=1e-12)
