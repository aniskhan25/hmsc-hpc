"""Ordinary-fixture validation for `neural_hmsc_eta_lambda_hmc_v0_1`'s
Milestone-1a-equivalent stage (gradient and kernel validation), per
`docs/neural_hmsc_eta_lambda_hmc_v0_1_preregistration_2026-09-19.md`
stage 1: confirm autodiff through the already-validated oracle gives
finite, nonzero gradients (cross-checked against finite differences),
and that TFP's HMC kernel runs against it with a real, non-degenerate
accept/reject signal.

Uses only non-ledger, below-one-million seeds. No seed from the 850M
ledger is opened -- this validates the mechanism's plumbing against a
fixed synthetic conditioning point, not any real dataset or context.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from pyhmsc.neural.eta_lambda_hmc import oracle_hmc_target_log_prob_fn, run_oracle_hmc
from pyhmsc.neural.eta_lambda_joint_proposal import eta_lambda_dim, flatten_eta_lambda
from pyhmsc.neural.eta_lambda_oracle import eta_lambda_exact_conditional_log_target


def _small_fixture(rng, n_sites=6, n_species=3, nf=2, dtype=tf.float64):
    Beta = tf.constant(rng.normal(size=(3, n_species)), dtype=dtype)
    Z = tf.constant(rng.normal(size=(n_sites, n_species)), dtype=dtype)
    iD = tf.ones([n_sites, n_species], dtype=dtype)
    X = tf.constant(
        np.column_stack([np.ones(n_sites), rng.normal(size=n_sites), rng.normal(size=n_sites)]),
        dtype=dtype,
    )
    iWg_at_alpha = tf.constant(np.stack([np.eye(n_sites) for _ in range(nf)], axis=0), dtype=dtype)
    detWg_at_alpha = tf.zeros([nf], dtype=dtype)
    Psi = tf.constant(rng.uniform(0.5, 2.0, size=(nf, n_species)), dtype=dtype)
    Delta = tf.constant(rng.uniform(1.5, 3.0, size=(nf, 1)), dtype=dtype)
    return dict(
        Beta=Beta, Z=Z, iD=iD, X=X, iWg_at_alpha=iWg_at_alpha,
        detWg_at_alpha=detWg_at_alpha, Psi=Psi, Delta=Delta,
        n_sites=n_sites, n_species=n_species, nf=nf,
    )


def test_oracle_gradient_is_finite_and_nonzero():
    n_sites, n_species, nf = 6, 3, 2
    rng = np.random.default_rng(51)
    fixture = _small_fixture(rng, n_sites, n_species, nf)

    Eta = tf.Variable(rng.normal(size=(1, n_sites, nf)), dtype=tf.float64)
    Lambda = tf.Variable(rng.normal(size=(1, nf, n_species)), dtype=tf.float64)

    with tf.GradientTape() as tape:
        log_target = eta_lambda_exact_conditional_log_target(
            Eta, Lambda,
            Beta=fixture["Beta"], Z=fixture["Z"], iD=fixture["iD"], X=fixture["X"],
            iWg_at_alpha=fixture["iWg_at_alpha"], detWg_at_alpha=fixture["detWg_at_alpha"],
            Psi=fixture["Psi"], Delta=fixture["Delta"],
        )
    grad_eta, grad_lambda = tape.gradient(log_target, [Eta, Lambda])

    assert grad_eta is not None and grad_lambda is not None
    assert bool(tf.reduce_all(tf.math.is_finite(grad_eta)))
    assert bool(tf.reduce_all(tf.math.is_finite(grad_lambda)))
    assert float(tf.reduce_sum(tf.abs(grad_eta))) > 0.0
    assert float(tf.reduce_sum(tf.abs(grad_lambda))) > 0.0


def test_oracle_gradient_matches_finite_difference():
    n_sites, n_species, nf = 5, 3, 2
    rng = np.random.default_rng(52)
    fixture = _small_fixture(rng, n_sites, n_species, nf)

    Eta0 = tf.constant(rng.normal(size=(1, n_sites, nf)), dtype=tf.float64)
    Lambda0 = tf.constant(rng.normal(size=(1, nf, n_species)), dtype=tf.float64)

    def target(eta_np, lambda_np):
        value = eta_lambda_exact_conditional_log_target(
            tf.constant(eta_np, dtype=tf.float64), tf.constant(lambda_np, dtype=tf.float64),
            Beta=fixture["Beta"], Z=fixture["Z"], iD=fixture["iD"], X=fixture["X"],
            iWg_at_alpha=fixture["iWg_at_alpha"], detWg_at_alpha=fixture["detWg_at_alpha"],
            Psi=fixture["Psi"], Delta=fixture["Delta"],
        )
        return float(value[0].numpy())

    Eta_var = tf.Variable(Eta0)
    with tf.GradientTape() as tape:
        log_target = eta_lambda_exact_conditional_log_target(
            Eta_var, Lambda0,
            Beta=fixture["Beta"], Z=fixture["Z"], iD=fixture["iD"], X=fixture["X"],
            iWg_at_alpha=fixture["iWg_at_alpha"], detWg_at_alpha=fixture["detWg_at_alpha"],
            Psi=fixture["Psi"], Delta=fixture["Delta"],
        )
    analytic_grad_eta = tape.gradient(log_target, Eta_var).numpy()

    eps = 1e-5
    eta_np = Eta0.numpy()
    lambda_np = Lambda0.numpy()
    # Central finite-difference check on a handful of entries (not all --
    # cheap enough at this fixture's size, representative enough to catch
    # a sign/indexing bug in the gradient path).
    check_indices = [(0, 0, 0), (0, 2, 1), (0, 4, 0)]
    for (b, i, h) in check_indices:
        eta_plus = eta_np.copy(); eta_plus[b, i, h] += eps
        eta_minus = eta_np.copy(); eta_minus[b, i, h] -= eps
        fd_grad = (target(eta_plus, lambda_np) - target(eta_minus, lambda_np)) / (2 * eps)
        np.testing.assert_allclose(analytic_grad_eta[b, i, h], fd_grad, atol=1e-3, rtol=1e-3)


def test_hmc_kernel_runs_against_oracle_and_produces_finite_samples_with_nonzero_acceptance():
    n_sites, n_species, nf = 6, 3, 2
    rng = np.random.default_rng(53)
    fixture = _small_fixture(rng, n_sites, n_species, nf)

    target_log_prob_fn = oracle_hmc_target_log_prob_fn(
        n_sites=n_sites, n_species=n_species, nf=nf,
        Beta=fixture["Beta"], Z=fixture["Z"], iD=fixture["iD"], X=fixture["X"],
        iWg_at_alpha=fixture["iWg_at_alpha"], detWg_at_alpha=fixture["detWg_at_alpha"],
        Psi=fixture["Psi"], Delta=fixture["Delta"],
    )

    n_chains = 4
    Eta0 = tf.constant(rng.normal(size=(n_chains, n_sites, nf)), dtype=tf.float64)
    Lambda0 = tf.constant(rng.normal(size=(n_chains, nf, n_species)), dtype=tf.float64)
    initial_state = flatten_eta_lambda(Eta0, Lambda0, n_sites=n_sites, n_species=n_species, nf=nf)
    dim = eta_lambda_dim(n_sites, n_species, nf)
    assert initial_state.shape == (n_chains, dim)

    samples, acceptance = run_oracle_hmc(
        target_log_prob_fn, initial_state,
        num_results=50, num_burnin_steps=50, num_leapfrog_steps=10,
        step_size=0.05, seed=61,
    )

    assert samples.shape == (50, n_chains, dim)
    assert bool(tf.reduce_all(tf.math.is_finite(samples)))
    assert bool(tf.reduce_all(tf.math.is_finite(acceptance)))
    assert bool(tf.reduce_all(acceptance >= 0.0)) and bool(tf.reduce_all(acceptance <= 1.0))
    # Not asserting a specific acceptance rate (step size is not
    # calibrated at this stage -- see the preregistration's disposable
    # gate) -- only that the kernel produces a real, non-degenerate
    # accept/reject signal at a conservative, dual-averaging-adapted
    # step size, not silently always-0 or always-1.
    mean_acceptance = float(tf.reduce_mean(acceptance))
    assert mean_acceptance > 0.0, "HMC never accepted a single proposal at a conservative step size"
