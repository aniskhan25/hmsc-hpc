"""Tests for the SNIS-based statistical utilities used by NIS-HMSC's
Milestone 1 Fixed Validation Gates (weighted quantiles, interval overlap,
SNIS-weighted predictive probability).

These are ordinary-fixture unit tests against known closed-form references,
independent of any teacher corpus or trained checkpoint.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from pyhmsc.neural.importance_sampling import (
    interval_overlap,
    snis_predictive_probability,
    snis_weighted_mean,
    weighted_quantile,
)


def test_weighted_quantile_matches_unweighted_quantile_under_uniform_weights():
    rng = np.random.default_rng(0)
    values = rng.normal(size=5000)
    weights = np.ones_like(values)
    estimated = weighted_quantile(values, weights, [0.025, 0.5, 0.975])
    reference = np.quantile(values, [0.025, 0.5, 0.975])
    np.testing.assert_allclose(estimated, reference, atol=0.02)


def test_weighted_quantile_respects_weight_concentration():
    values = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    weights = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    median = weighted_quantile(values, weights, [0.5])[0]
    assert median == 2.0


def test_interval_overlap_known_cases():
    assert interval_overlap(0.0, 1.0, 0.0, 1.0) == 1.0
    assert interval_overlap(0.0, 1.0, 2.0, 3.0) == 0.0
    np.testing.assert_allclose(interval_overlap(0.0, 2.0, 1.0, 3.0), 1.0 / 3.0)
    assert interval_overlap(1.0, 1.0, 1.0, 1.0) == 1.0


def test_snis_weighted_mean_matches_plain_mean_under_uniform_weights():
    rng = np.random.default_rng(1)
    values = rng.normal(size=(1000, 3))
    weighted = snis_weighted_mean(values, np.ones(1000))
    np.testing.assert_allclose(weighted, values.mean(axis=0))


def test_snis_predictive_probability_matches_manual_reference():
    rng = np.random.default_rng(2)
    n_draws, n_covariates, n_species, n_sites = 500, 2, 3, 4
    beta_draws = rng.normal(size=(n_draws, n_covariates, n_species))
    weights = rng.uniform(size=n_draws)
    X = rng.normal(size=(n_sites, n_covariates))

    predicted = snis_predictive_probability(beta_draws, weights, X)
    assert predicted.shape == (n_sites, n_species)
    assert np.all((predicted >= 0.0) & (predicted <= 1.0))

    normalized_weights = weights / weights.sum()
    linear = np.einsum("ni,dis->dns", X, beta_draws)
    reference = np.tensordot(normalized_weights, ndtr(linear), axes=(0, 0))
    np.testing.assert_allclose(predicted, reference)


def test_snis_predictive_probability_concentrates_on_dominant_draw():
    """When one draw's weight dominates, the predictive probability should
    converge to that single draw's probit prediction -- a sanity check that
    the estimator is a genuine weighted average, not e.g. accidentally using
    unnormalized weights."""
    beta_draws = np.stack([np.full((2, 3), 0.0), np.full((2, 3), 5.0)])
    weights = np.array([1e-6, 1.0])
    X = np.ones((4, 2))

    predicted = snis_predictive_probability(beta_draws, weights, X)
    expected = ndtr(np.full((4, 3), 10.0))
    np.testing.assert_allclose(predicted, expected, atol=1e-5)
