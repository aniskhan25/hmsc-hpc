"""Exact fixed-effect probit log-density oracle for Neural-HMSC importance sampling.

This module implements the frozen statistical target for Milestone 1 of
``neural_hmsc_importance_sampling_v0_1`` (see
``docs/neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md``):
independent ``Normal(0, beta_scale)`` priors per coefficient and species, and
the probit Bernoulli likelihood. There is no ``alpha``, ``Eta``, ``Lambda``,
or ``log_tau`` block in this scope — those are absent entirely, not merely
zeroed, matching the frozen model scope's fixed-effects-only boundary.

This is deliberately independent of
``pyhmsc.neural.generative_iid.generative_log_prior``/``probit_log_likelihood``,
which target the structured iid latent-factor model closed in
``docs/generative_neural_hmsc_branch_closure_audit_2026-08-01.md`` and are not
reusable for a fixed-effects-only oracle.
"""

from __future__ import annotations

import math

import tensorflow as tf


def _normal_log_prob(
    value: tf.Tensor, location: tf.Tensor | float, scale: tf.Tensor | float
) -> tf.Tensor:
    value = tf.convert_to_tensor(value)
    location = tf.cast(location, value.dtype)
    scale = tf.cast(scale, value.dtype)
    standardized = (value - location) / scale
    return (
        -0.5 * tf.square(standardized)
        - tf.math.log(scale)
        - 0.5 * math.log(2.0 * math.pi)
    )


def fixed_effect_log_prior(beta: tf.Tensor, beta_scale: tf.Tensor | float = 0.75) -> tf.Tensor:
    """Independent ``Normal(0, beta_scale)`` log-prior on every coefficient.

    Parameters
    ----------
    beta:
        Tensor shaped ``[..., n_covariates, n_species]``.
    beta_scale:
        Prior standard deviation, shared across covariates and species.

    Returns
    -------
    Log-prior summed over the covariate and species axes, shaped ``[...]``.
    """
    beta = tf.convert_to_tensor(beta)
    return tf.reduce_sum(_normal_log_prob(beta, 0.0, beta_scale), axis=(-2, -1))


def fixed_effect_probit_log_likelihood(
    beta: tf.Tensor,
    X: tf.Tensor,
    Y: tf.Tensor,
    response_mask: tf.Tensor | None = None,
) -> tf.Tensor:
    """Bernoulli-probit log-likelihood for a fixed-effect-only design.

    Uses the same erf-based ``Phi`` and clipping convention as
    ``pyhmsc.neural.generative_iid.probit_log_likelihood``, with no random
    (``Eta``/``Lambda``) contribution to the linear predictor.

    Parameters
    ----------
    beta:
        Tensor shaped ``[..., n_covariates, n_species]``.
    X:
        Design matrix shaped ``[n_sites, n_covariates]``.
    Y:
        Binary response shaped ``[n_sites, n_species]``.
    response_mask:
        Optional mask shaped ``[n_sites, n_species]``; unobserved cells are
        excluded from the summed log-likelihood.
    """
    beta = tf.convert_to_tensor(beta)
    X = tf.cast(tf.convert_to_tensor(X), beta.dtype)
    Y = tf.cast(tf.convert_to_tensor(Y), beta.dtype)
    linear = tf.einsum("ni,...is->...ns", X, beta)
    probabilities = 0.5 * (
        1.0 + tf.math.erf(linear / tf.sqrt(tf.constant(2.0, beta.dtype)))
    )
    probabilities = tf.clip_by_value(probabilities, 1e-6, 1.0 - 1e-6)
    point = Y * tf.math.log(probabilities) + (1.0 - Y) * tf.math.log(1.0 - probabilities)
    if response_mask is not None:
        point = point * tf.cast(tf.convert_to_tensor(response_mask), beta.dtype)
    return tf.reduce_sum(point, axis=(-2, -1))


def fixed_effect_exact_log_target(
    beta: tf.Tensor,
    X: tf.Tensor,
    Y: tf.Tensor,
    beta_scale: tf.Tensor | float = 0.75,
    response_mask: tf.Tensor | None = None,
) -> tf.Tensor:
    """Exact unnormalized log-posterior oracle for the fixed-effect-only probit submodel.

    This is the frozen importance-weight denominator's target for Milestone 1:
    ``log_prior(beta) + log_likelihood(beta | X, Y)``, with no latent block.
    """
    return fixed_effect_log_prior(beta, beta_scale) + fixed_effect_probit_log_likelihood(
        beta, X, Y, response_mask=response_mask
    )
