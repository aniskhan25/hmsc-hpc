"""Ordinary-fixture correctness test for transport-HMC: the central claim of
the ``neural_hmsc_flow_transport_v0_1`` redesign.

Validates, independent of any trained checkpoint or teacher corpus, that
Metropolis-corrected HMC through a *completely untrained* (randomly
initialized) flow-matching transport still recovers the exact posterior --
the whole point of using HMC's Metropolis correction instead of one-shot
SNIS (which collapsed in the closed ``neural_hmsc_importance_sampling_v0_1``
attempt precisely because correctness there depended on proposal quality).

An earlier draft of this validation appeared to show a mean mismatch; that
turned out to be a bug in the validation script itself (comparing HMC's raw
state `z` directly against the exact posterior, instead of first applying
`transport.forward(z, context)` to get `Beta = T(z)`) -- not a bug in
`flow_transport.py`. The oracle-vs-Gibbs parity tests for M1
(`neural_hmsc_importance_sampling_v0_1`) hit an analogous "reference
mismatch, not a real bug" pattern, which is exactly why this project tests
against independent closed-form references rather than trusting a single
computation path.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from scipy.stats import norm

from pyhmsc.neural.flow_transport import (
    FlowTransport,
    make_transport_target_log_prob_fn,
    run_transport_hmc,
)
from pyhmsc.neural.fixed_effect_probit_oracle import fixed_effect_exact_log_target
from pyhmsc.neural.generative_iid_mcmc import split_rhat_values


def _exact_grid_mean(X: np.ndarray, Y: np.ndarray, beta_scale: float, half_width: float = 3.0, grid_size: int = 161):
    grid = np.linspace(-half_width, half_width, grid_size)
    b0, b1 = np.meshgrid(grid, grid, indexing="ij")
    beta_grid = np.stack([b0.ravel(), b1.ravel()], axis=0)
    log_target = fixed_effect_exact_log_target(
        tf.constant(beta_grid.T[:, :, None], dtype=tf.float64),
        tf.constant(X, dtype=tf.float64),
        tf.constant(Y, dtype=tf.float64),
        beta_scale=beta_scale,
    ).numpy()
    log_target = log_target - log_target.max()
    weights = np.exp(log_target)
    weights = weights / weights.sum()
    return np.array([np.sum(weights * beta_grid[0]), np.sum(weights * beta_grid[1])])


def test_transport_hmc_recovers_exact_posterior_with_untrained_transport():
    rng = np.random.default_rng(7)
    n_sites = 40
    x1 = rng.normal(size=n_sites)
    X = np.column_stack([np.ones(n_sites), x1])
    true_beta = np.array([0.4, -0.6])
    Y = (rng.uniform(size=n_sites) < norm.cdf(X @ true_beta)).astype(np.float64)[:, None]
    beta_scale = 10.0

    exact_mean = _exact_grid_mean(X, Y, beta_scale)

    tf.random.set_seed(11)
    transport = FlowTransport(
        n_covariates=2, hidden_units=16, num_heads=4, n_blocks=2, n_ode_steps=4
    )
    X_t = tf.constant(X[None, :, :], dtype=tf.float32)
    Y_t = tf.constant(Y[None, :, :], dtype=tf.float32)
    context = transport.encode_context(X_t, Y_t)
    target_fn = make_transport_target_log_prob_fn(
        fixed_effect_exact_log_target, X, Y, beta_scale, transport=transport, context=context
    )

    init_rng = np.random.default_rng(99)
    n_chains = 2
    initial_state = tf.constant(
        init_rng.normal(scale=1.0, size=(n_chains, 2, 1)), dtype=tf.float64
    )
    z_samples, acceptance = run_transport_hmc(
        target_fn,
        initial_state,
        num_results=400,
        num_burnin_steps=800,
        num_leapfrog_steps=6,
        step_size=0.3,
        target_accept_prob=0.8,
        seed=55,
    )

    assert bool(tf.reduce_all(tf.math.is_finite(z_samples)))
    assert 0.5 <= float(tf.reduce_mean(acceptance)) <= 0.95

    # HMC's state is z; the actual Beta posterior sample is T_context(z).
    # Comparing raw z against the exact Beta-space reference is exactly the
    # mistake this test's docstring describes -- transform first.
    z_flat = tf.reshape(
        tf.transpose(z_samples, [1, 0, 2, 3]), [n_chains * 400, 2, 1]
    )
    beta_flat = transport.forward(z_flat, context)
    beta_samples = tf.reshape(beta_flat, [n_chains, 400, 2]).numpy()

    rhat = split_rhat_values(beta_samples)
    assert np.all(rhat <= 1.05)

    pooled_mean = beta_samples.reshape(-1, 2).mean(axis=0)
    np.testing.assert_allclose(pooled_mean, exact_mean, atol=0.08)


def test_transport_hmc_identity_control_matches_direct_hmc():
    """The `identity_hmc` control (`transport=None`) must also recover the
    exact posterior -- it isolates the benefit of HMC itself from the
    learned transport, per the preregistration's control structure."""
    rng = np.random.default_rng(3)
    n_sites = 40
    x1 = rng.normal(size=n_sites)
    X = np.column_stack([np.ones(n_sites), x1])
    true_beta = np.array([0.5, 0.3])
    Y = (rng.uniform(size=n_sites) < norm.cdf(X @ true_beta)).astype(np.float64)[:, None]
    beta_scale = 10.0

    exact_mean = _exact_grid_mean(X, Y, beta_scale)

    target_fn = make_transport_target_log_prob_fn(
        fixed_effect_exact_log_target, X, Y, beta_scale, transport=None
    )
    initial_state = tf.zeros([1, 2, 1], dtype=tf.float64)
    samples, acceptance = run_transport_hmc(
        target_fn,
        initial_state,
        num_results=500,
        num_burnin_steps=500,
        num_leapfrog_steps=10,
        step_size=0.3,
        target_accept_prob=0.8,
        seed=43,
    )
    assert 0.5 <= float(tf.reduce_mean(acceptance)) <= 0.95
    pooled_mean = samples.numpy()[:, 0, :, 0].mean(axis=0)
    np.testing.assert_allclose(pooled_mean, exact_mean, atol=0.08)
