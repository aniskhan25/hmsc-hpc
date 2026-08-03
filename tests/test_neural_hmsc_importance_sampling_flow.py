"""Ordinary-fixture tests for the NIS-HMSC Milestone 1 flow proposal and SNIS
diagnostics (encoder, conditional MAF, ESS, Pareto k-hat).

These are architecture/plumbing/diagnostic sanity checks only. Per the
Milestone 1 preregistration
(``docs/neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md``),
no seed from the reserved ledger is opened here, no simulation or MCMC
teacher corpus is generated, and the flow is untrained (random initialization
only) — training against real teacher draws requires a separate
implementation-review authorization.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from pyhmsc.neural.importance_sampling import (
    FixedEffectContextEncoder,
    FixedEffectFlowProposal,
    effective_sample_size,
    pareto_khat,
    self_normalized_importance_weights,
)


def test_encoder_is_invariant_to_site_order_and_equivariant_to_species_order():
    tf.random.set_seed(0)
    encoder = FixedEffectContextEncoder(hidden_units=8)
    n_sites, n_species = 15, 4
    X = tf.random.normal([1, n_sites, 3])
    Y = tf.cast(tf.random.uniform([1, n_sites, n_species]) < 0.5, tf.float32)
    context = encoder(X, Y)
    assert context.shape == (1, n_species, 16)

    site_perm = tf.random.shuffle(tf.range(n_sites))
    context_site_perm = encoder(
        tf.gather(X, site_perm, axis=1), tf.gather(Y, site_perm, axis=1)
    )
    np.testing.assert_allclose(
        context.numpy(), context_site_perm.numpy(), atol=1e-5
    )

    species_perm = tf.random.shuffle(tf.range(n_species))
    context_species_perm = encoder(X, tf.gather(Y, species_perm, axis=2))
    expected = tf.gather(context, species_perm, axis=1)
    np.testing.assert_allclose(
        context_species_perm.numpy(), expected.numpy(), atol=1e-5
    )


def test_flow_proposal_samples_and_log_prob_at_declared_shape():
    tf.random.set_seed(1)
    n_covariates = 3
    proposal = FixedEffectFlowProposal(
        n_covariates=n_covariates, hidden_units=16, made_hidden_units=(16, 16)
    )
    batch, n_sites, n_species = 2, 20, 5
    X = tf.random.normal([batch, n_sites, n_covariates])
    Y = tf.cast(tf.random.uniform([batch, n_sites, n_species]) < 0.5, tf.float32)

    beta = proposal.sample(X, Y, seed=7)
    assert beta.shape == (batch, n_covariates, n_species)
    assert bool(tf.reduce_all(tf.math.is_finite(beta)))

    log_prob = proposal.log_prob(beta, X, Y)
    assert log_prob.shape == (batch,)
    assert bool(tf.reduce_all(tf.math.is_finite(log_prob)))


def test_flow_log_prob_is_consistent_inverse_of_sample():
    """The flow's own log_prob at a self-drawn sample must be finite and
    respond to the bijector's change of variables, not just echo the base
    density (a regression guard against an accidentally identity transport)."""
    tf.random.set_seed(2)
    proposal = FixedEffectFlowProposal(
        n_covariates=2, hidden_units=8, made_hidden_units=(8, 8)
    )
    X = tf.random.normal([1, 10, 2])
    Y = tf.cast(tf.random.uniform([1, 10, 3]) < 0.5, tf.float32)
    beta = proposal.sample(X, Y, seed=3)
    log_prob = float(proposal.log_prob(beta, X, Y).numpy()[0])

    base_log_prob_only = float(
        tf.reduce_sum(
            -0.5 * tf.square(beta) - 0.5 * tf.math.log(2.0 * np.pi)
        ).numpy()
    )
    assert log_prob != base_log_prob_only


def test_log_prob_from_context_matches_log_prob_but_avoids_reencoding():
    """`encode_context`/`log_prob_from_context` must exactly match the
    direct `log_prob` path. Training must call the encoder once per context
    per step, not once per teacher draw -- re-encoding an identical (X, Y)
    thousands of times per context was the direct cause of an out-of-memory
    failure during the first production-training attempt on this milestone."""
    tf.random.set_seed(5)
    proposal = FixedEffectFlowProposal(
        n_covariates=3, hidden_units=16, made_hidden_units=(16, 16)
    )
    X = tf.random.normal([1, 10, 3])
    Y = tf.cast(tf.random.uniform([1, 10, 4]) < 0.5, tf.float32)
    beta = proposal.sample(X, Y, seed=3)
    beta_batch = tf.tile(beta, [5, 1, 1])

    log_prob_direct = proposal.log_prob(
        beta_batch, tf.tile(X, [5, 1, 1]), tf.tile(Y, [5, 1, 1])
    )
    context = proposal.encode_context(X, Y)
    assert context.shape == (4, 32)
    log_prob_fast = proposal.log_prob_from_context(beta_batch, context)

    np.testing.assert_allclose(
        log_prob_direct.numpy(), log_prob_fast.numpy(), atol=1e-5
    )


def test_sample_from_context_draws_are_actually_independent():
    """`_base_distribution().sample(seed=...)` without an explicit
    `sample_shape` silently returned a single base point broadcast across
    the whole batch, so every "independent" draw under a shared context was
    numerically identical (variance ~1e-6) -- caught only because fixed
    validation needs many genuinely independent draws per context and this
    was checked before building on top of it. Guards against the same bug
    recurring in `sample`/`sample_from_context`."""
    tf.random.set_seed(9)
    proposal = FixedEffectFlowProposal(
        n_covariates=3, hidden_units=16, made_hidden_units=(16, 16)
    )
    X = tf.random.normal([1, 10, 3])
    Y = tf.cast(tf.random.uniform([1, 10, 4]) < 0.5, tf.float32)

    context = proposal.encode_context(X, Y)
    samples = proposal.sample_from_context(context, n_draws=500, seed=3)
    log_prob = proposal.log_prob_from_context(samples, context)

    assert bool(tf.reduce_all(tf.math.is_finite(log_prob)))
    assert float(tf.math.reduce_std(log_prob)) > 0.1
    assert float(tf.math.reduce_std(samples)) > 0.1


def test_ess_is_full_when_proposal_matches_target():
    rng = np.random.default_rng(11)
    log_density = rng.normal(size=4000)
    weights = self_normalized_importance_weights(log_density, log_density)
    ess = float(effective_sample_size(weights))
    assert ess / 4000 > 0.99


def test_ess_collapses_and_khat_flags_a_badly_mismatched_proposal():
    # Parameters and seed were empirically checked to clear both gates with
    # margin; Pareto k-hat has non-trivial sampling variance at moderate
    # tail sizes, so this is not just "any mismatched proposal, any seed".
    rng = np.random.default_rng(1)
    n = 20000
    target_scale, proposal_scale = 3.0, 0.15

    def log_normal_pdf(x, scale):
        return -0.5 * (x / scale) ** 2 - np.log(scale) - 0.5 * np.log(2.0 * np.pi)

    samples = rng.normal(scale=proposal_scale, size=n)
    log_target = log_normal_pdf(samples, target_scale)
    log_proposal = log_normal_pdf(samples, proposal_scale)
    weights = self_normalized_importance_weights(log_target, log_proposal)
    ess_ratio = float(effective_sample_size(weights)) / n
    khat = pareto_khat(log_target - log_proposal)

    assert ess_ratio < 0.10  # frozen M1 gate: ESS ratio >= 0.10 to pass
    assert khat > 0.7  # frozen M1 gate: Pareto k-hat <= 0.7 to pass


def test_ess_and_khat_pass_the_frozen_gate_for_a_well_matched_proposal():
    rng = np.random.default_rng(13)
    n = 5000
    target_scale = 2.0

    def log_normal_pdf(x, scale):
        return -0.5 * (x / scale) ** 2 - np.log(scale) - 0.5 * np.log(2.0 * np.pi)

    samples = rng.normal(scale=target_scale * 1.05, size=n)
    log_target = log_normal_pdf(samples, target_scale)
    log_proposal = log_normal_pdf(samples, target_scale * 1.05)
    weights = self_normalized_importance_weights(log_target, log_proposal)
    ess_ratio = float(effective_sample_size(weights)) / n
    khat = pareto_khat(log_target - log_proposal)

    assert ess_ratio >= 0.10
    assert khat <= 0.7
