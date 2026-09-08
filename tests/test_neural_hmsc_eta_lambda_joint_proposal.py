"""Ordinary-fixture tests for Milestone 1b of
``neural_hmsc_eta_lambda_joint_proposal_v0_1``:
``pyhmsc.neural.eta_lambda_joint_proposal``'s encoder, MAF-based flow
proposal, and Metropolis-Hastings joint-move machinery.

Uses only non-ledger, below-one-million seeds. No candidate is trained or
evaluated here -- these are mechanical/shape/finiteness/internal-
consistency checks, matching this project's established "ordinary
fixture" bar before any disposable gate.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from pyhmsc.neural.eta_lambda_joint_proposal import (
    EtaLambdaContextEncoder,
    EtaLambdaFlowProposal,
    eta_lambda_dim,
    flatten_eta_lambda,
    metropolis_hastings_joint_move,
    unflatten_eta_lambda,
)
from pyhmsc.neural.eta_lambda_oracle import eta_lambda_exact_conditional_log_target


def test_flatten_unflatten_round_trip():
    n_sites, n_species, nf, batch = 7, 4, 2, 3
    rng = np.random.default_rng(1)
    Eta = tf.constant(rng.normal(size=(batch, n_sites, nf)), dtype=tf.float32)
    Lambda = tf.constant(rng.normal(size=(batch, nf, n_species)), dtype=tf.float32)
    flat = flatten_eta_lambda(Eta, Lambda, n_sites=n_sites, n_species=n_species, nf=nf)
    assert flat.shape == (batch, eta_lambda_dim(n_sites, n_species, nf))
    eta2, lambda2 = unflatten_eta_lambda(flat, n_sites=n_sites, n_species=n_species, nf=nf)
    np.testing.assert_allclose(Eta.numpy(), eta2.numpy())
    np.testing.assert_allclose(Lambda.numpy(), lambda2.numpy())


def test_encoder_output_shape_and_finite():
    n_sites, n_species = 10, 6
    rng = np.random.default_rng(2)
    encoder = EtaLambdaContextEncoder(hidden_units=16)
    X = tf.constant(rng.normal(size=(1, n_sites, 3)), dtype=tf.float32)
    Y = tf.cast(rng.uniform(size=(1, n_sites, n_species)) < 0.5, tf.float32)
    context = encoder(X, Y)
    assert context.shape == (1, 16)
    assert bool(tf.reduce_all(tf.math.is_finite(context)))


def test_encoder_is_invariant_to_site_and_species_order():
    n_sites, n_species = 9, 5
    rng = np.random.default_rng(3)
    encoder = EtaLambdaContextEncoder(hidden_units=16)
    X = tf.constant(rng.normal(size=(1, n_sites, 3)), dtype=tf.float32)
    Y = tf.cast(rng.uniform(size=(1, n_sites, n_species)) < 0.5, tf.float32)
    context = encoder(X, Y)

    site_perm = rng.permutation(n_sites)
    X_site_perm = tf.gather(X, site_perm, axis=1)
    Y_site_perm = tf.gather(Y, site_perm, axis=1)
    context_site_perm = encoder(X_site_perm, Y_site_perm)
    np.testing.assert_allclose(context.numpy(), context_site_perm.numpy(), atol=1e-5)

    species_perm = rng.permutation(n_species)
    Y_species_perm = tf.gather(Y, species_perm, axis=2)
    context_species_perm = encoder(X, Y_species_perm)
    np.testing.assert_allclose(context.numpy(), context_species_perm.numpy(), atol=1e-5)


def test_flow_proposal_sample_and_log_prob_are_finite_and_consistent():
    n_sites, n_species, nf = 8, 4, 2
    tf.random.set_seed(11)
    proposal = EtaLambdaFlowProposal(
        n_sites=n_sites, n_species=n_species, nf=nf, hidden_units=16,
        n_autoregressive_steps=2, made_hidden_units=(16, 16),
    )
    rng = np.random.default_rng(4)
    X = tf.constant(rng.normal(size=(1, n_sites, 3)), dtype=tf.float32)
    Y = tf.cast(rng.uniform(size=(1, n_sites, n_species)) < 0.5, tf.float32)
    context = proposal.encode_context(X, Y)
    assert context.shape == (1, 16)

    Eta, Lambda = proposal.sample_from_context(context, n_draws=5, seed=42)
    assert Eta.shape == (5, n_sites, nf)
    assert Lambda.shape == (5, nf, n_species)
    assert bool(tf.reduce_all(tf.math.is_finite(Eta)))
    assert bool(tf.reduce_all(tf.math.is_finite(Lambda)))

    log_prob = proposal.log_prob_from_context(Eta, Lambda, context)
    assert log_prob.shape == (5,)
    assert bool(tf.reduce_all(tf.math.is_finite(log_prob)))

    # Bijector self-consistency: forward(base) then inverse(...) recovers
    # the same base point (a standard correctness check on the MAF chain
    # itself, independent of any statistical claim).
    flat = flatten_eta_lambda(Eta, Lambda, n_sites=n_sites, n_species=n_species, nf=nf)
    flat_context = tf.tile(context, [5, 1])
    conditional_kwargs = proposal._conditional_kwargs(flat_context)
    recovered_base = proposal.flow_bijector.inverse(flat, **conditional_kwargs)
    forward_again = proposal.flow_bijector.forward(recovered_base, **conditional_kwargs)
    np.testing.assert_allclose(flat.numpy(), forward_again.numpy(), atol=1e-4)


def test_mh_move_always_accepts_when_proposal_equals_target():
    """If the target IS the proposal's own density, every move must be
    accepted: log_target(propose) - log_target(current) + log_q(current) -
    log_q(propose) == log_q(propose) - log_q(current) + log_q(current) -
    log_q(propose) == 0 exactly (up to floating point), regardless of
    where the chain currently is. This is a decisive, purely internal
    correctness check on the Metropolis-Hastings formula itself -- it does
    not depend on Milestone 1a's oracle being correct at all."""
    n_sites, n_species, nf = 6, 3, 2
    tf.random.set_seed(21)
    proposal = EtaLambdaFlowProposal(
        n_sites=n_sites, n_species=n_species, nf=nf, hidden_units=16,
        n_autoregressive_steps=2, made_hidden_units=(16, 16),
    )
    rng = np.random.default_rng(5)
    X = tf.constant(rng.normal(size=(1, n_sites, 3)), dtype=tf.float32)
    Y = tf.cast(rng.uniform(size=(1, n_sites, n_species)) < 0.5, tf.float32)
    context = proposal.encode_context(X, Y)

    Eta_current, Lambda_current = proposal.sample_from_context(context, n_draws=1, seed=1)

    def target_is_proposal(Eta, Lambda):
        return proposal.log_prob_from_context(Eta, Lambda, context)

    for seed in range(5):
        Eta_next, Lambda_next, accepted, log_accept_ratio = metropolis_hastings_joint_move(
            Eta_current, Lambda_current,
            context=context, proposal=proposal,
            target_log_prob_fn=target_is_proposal, seed=100 + seed,
        )
        assert bool(accepted)
        assert abs(float(log_accept_ratio)) < 1e-3
        Eta_current, Lambda_current = Eta_next, Lambda_next


def test_mh_move_end_to_end_with_real_oracle_is_finite():
    """Mechanical end-to-end wiring check against Milestone 1a's real
    oracle (untrained proposal -- no statistical claim, just finiteness
    and shape correctness, matching the ordinary-fixture bar)."""
    n_sites, n_species, nf = 6, 3, 2
    rng = np.random.default_rng(6)
    tf.random.set_seed(31)
    proposal = EtaLambdaFlowProposal(
        n_sites=n_sites, n_species=n_species, nf=nf, hidden_units=16,
        n_autoregressive_steps=2, made_hidden_units=(16, 16),
    )
    X = tf.constant(rng.normal(size=(1, n_sites, 3)), dtype=tf.float32)
    Y = tf.cast(rng.uniform(size=(1, n_sites, n_species)) < 0.5, tf.float32)
    context = proposal.encode_context(X, Y)

    Eta_current, Lambda_current = proposal.sample_from_context(context, n_draws=1, seed=2)

    Beta = tf.constant(rng.normal(size=(3, n_species)), dtype=tf.float64)
    Z = tf.constant(rng.normal(size=(n_sites, n_species)), dtype=tf.float64)
    iD = tf.ones([n_sites, n_species], dtype=tf.float64)
    Xd = tf.constant(
        np.column_stack([np.ones(n_sites), rng.normal(size=n_sites), rng.normal(size=n_sites)]),
        dtype=tf.float64,
    )
    iWg_at_alpha = tf.constant(
        np.stack([np.eye(n_sites) for _ in range(nf)], axis=0), dtype=tf.float64
    )
    detWg_at_alpha = tf.zeros([nf], dtype=tf.float64)
    Psi = tf.constant(rng.uniform(0.5, 2.0, size=(nf, n_species)), dtype=tf.float64)
    Delta = tf.constant(rng.uniform(1.5, 3.0, size=(nf, 1)), dtype=tf.float64)

    def oracle_target(Eta, Lambda):
        return eta_lambda_exact_conditional_log_target(
            tf.cast(Eta, tf.float64), tf.cast(Lambda, tf.float64),
            Beta=Beta, Z=Z, iD=iD, X=Xd,
            iWg_at_alpha=iWg_at_alpha, detWg_at_alpha=detWg_at_alpha,
            Psi=Psi, Delta=Delta,
        )

    for seed in range(10):
        Eta_current, Lambda_current, accepted, log_accept_ratio = metropolis_hastings_joint_move(
            Eta_current, Lambda_current,
            context=context, proposal=proposal,
            target_log_prob_fn=oracle_target, seed=200 + seed,
        )
        assert bool(tf.reduce_all(tf.math.is_finite(Eta_current)))
        assert bool(tf.reduce_all(tf.math.is_finite(Lambda_current)))
        assert bool(tf.math.is_finite(log_accept_ratio))
