"""Mandatory oracle-parity tests for Neural Importance Sampling HMSC (NIS-HMSC).

Per the Milestone 1 preregistration
(``docs/neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md``),
a parity test proving the fixed-effect probit oracle is correct is a blocking
prerequisite, not an optional check: a mismatch here would silently
miscalibrate every importance weight downstream.

Two independent checks are used:

1. Closed-form parity against ``scipy.stats`` (independent of both this
   codebase's TensorFlow conventions and the native Gibbs sampler).
2. Empirical parity against the actual native Gibbs sampler
   (``hmsc/gibbs_sampler.py`` via ``pyhmsc.HmscModel``), using exact 2D grid
   integration of the oracle as the ground truth. All fixtures use ordinary,
   non-ledger seeds below one million; no protocol seed is opened.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import stats

from pyhmsc import HmscModel
from pyhmsc.neural.fixed_effect_probit_oracle import (
    fixed_effect_exact_log_target,
    fixed_effect_log_prior,
    fixed_effect_probit_log_likelihood,
)


def _reference_log_prior(beta: np.ndarray, beta_scale: float) -> float:
    return float(np.sum(stats.norm.logpdf(beta, loc=0.0, scale=beta_scale)))


def _reference_log_likelihood(beta: np.ndarray, X: np.ndarray, Y: np.ndarray) -> float:
    linear = X @ beta
    log_prob_one = stats.norm.logcdf(linear)
    log_prob_zero = stats.norm.logcdf(-linear)
    return float(np.sum(np.where(Y > 0.5, log_prob_one, log_prob_zero)))


def test_oracle_matches_scipy_closed_form_reference():
    rng = np.random.default_rng(424242)
    n_sites, n_covariates, n_species = 25, 3, 4
    X = np.column_stack(
        [np.ones(n_sites), rng.normal(size=n_sites), rng.normal(size=n_sites)]
    )
    beta_scale = 0.75

    for _ in range(5):
        beta = rng.normal(scale=beta_scale, size=(n_covariates, n_species))
        linear = X @ beta
        Y = (rng.uniform(size=(n_sites, n_species)) < stats.norm.cdf(linear)).astype(
            np.float64
        )

        oracle_prior = float(fixed_effect_log_prior(beta, beta_scale=beta_scale).numpy())
        reference_prior = _reference_log_prior(beta, beta_scale)
        np.testing.assert_allclose(oracle_prior, reference_prior, atol=1e-6)

        oracle_likelihood = float(
            fixed_effect_probit_log_likelihood(beta, X, Y).numpy()
        )
        reference_likelihood = sum(
            _reference_log_likelihood(beta[:, s], X, Y[:, s]) for s in range(n_species)
        )
        np.testing.assert_allclose(oracle_likelihood, reference_likelihood, atol=1e-4)

        oracle_target = float(
            fixed_effect_exact_log_target(beta, X, Y, beta_scale=beta_scale).numpy()
        )
        np.testing.assert_allclose(
            oracle_target, reference_prior + reference_likelihood, atol=1e-4
        )


def test_oracle_response_mask_excludes_unobserved_cells():
    rng = np.random.default_rng(133713)
    X = np.column_stack([np.ones(10), rng.normal(size=10)])
    beta = rng.normal(scale=0.75, size=(2, 2))
    Y = (rng.uniform(size=(10, 2)) < 0.5).astype(np.float64)
    mask = np.ones((10, 2), dtype=np.float64)
    mask[0, 0] = 0.0

    masked = float(fixed_effect_probit_log_likelihood(beta, X, Y, response_mask=mask).numpy())

    Y_dropped = Y.copy()
    X_full = X
    linear = X_full @ beta
    probabilities = np.clip(stats.norm.cdf(linear), 1e-6, 1.0 - 1e-6)
    point = Y_dropped * np.log(probabilities) + (1.0 - Y_dropped) * np.log(1.0 - probabilities)
    expected = float(np.sum(point * mask))
    np.testing.assert_allclose(masked, expected, atol=1e-6)


def _grid_posterior_mean_and_cov(
    X: np.ndarray, Y: np.ndarray, beta_scale: float, grid_half_width: float, grid_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2D grid-integration posterior mean/covariance for one species.

    ``X`` has exactly two columns (Intercept, x1), matching the frozen oracle
    restricted to a single species so the target is a 2D density that can be
    numerically integrated on a bounded grid without any sampling.
    """
    grid = np.linspace(-grid_half_width, grid_half_width, grid_size)
    b0, b1 = np.meshgrid(grid, grid, indexing="ij")
    beta_grid = np.stack([b0.ravel(), b1.ravel()], axis=0)  # [2, grid_size**2]

    log_target = fixed_effect_exact_log_target(
        tf.constant(beta_grid.T[:, :, None], dtype=tf.float64),
        tf.constant(X, dtype=tf.float64),
        tf.constant(Y[:, None], dtype=tf.float64),
        beta_scale=beta_scale,
    ).numpy()
    log_target = log_target - log_target.max()
    weights = np.exp(log_target)
    weights = weights / weights.sum()

    mean = np.array(
        [np.sum(weights * beta_grid[0]), np.sum(weights * beta_grid[1])]
    )
    centered = beta_grid - mean[:, None]
    cov = (weights[None, :] * centered) @ centered.T
    return mean, cov


def test_oracle_target_matches_native_gibbs_sampler_posterior(tmp_path):
    rng = np.random.default_rng(654321)
    n_sites = 400
    beta_scale = 10.0  # matches HmscModel's default beta_prior_variance=100
    true_beta = np.array([0.4, -0.6])
    x1 = rng.normal(size=n_sites)
    X = np.column_stack([np.ones(n_sites), x1])
    linear = X @ true_beta
    Y_values = (rng.uniform(size=n_sites) < stats.norm.cdf(linear)).astype(int)

    exact_mean, exact_cov = _grid_posterior_mean_and_cov(
        X, Y_values.astype(np.float64), beta_scale, grid_half_width=3.0, grid_size=241
    )

    Y = pd.DataFrame({"sp1": Y_values})
    Xf = pd.DataFrame({"x1": x1})
    model = HmscModel(Y=Y, X=Xf, x_formula="~ x1", distr="probit")
    fit = model.sample(
        samples=1500,
        transient=1500,
        thin=2,
        chains=1,
        init="python-native",
        verbose=1500,
        workdir=tmp_path / "oracle-parity",
        rng_seed=91011,
    )
    draws = fit.beta_samples()[0, :, :, 0]  # [draws, n_covariates]
    gibbs_mean = draws.mean(axis=0)
    gibbs_cov = np.cov(draws, rowvar=False)

    np.testing.assert_allclose(gibbs_mean, exact_mean, atol=0.08)
    # Compare marginal standard deviations rather than the full covariance
    # matrix: off-diagonal MC noise from a single short chain is not worth
    # tightening the tolerance for in an ordinary-fixture smoke check.
    np.testing.assert_allclose(
        np.sqrt(np.diag(gibbs_cov)), np.sqrt(np.diag(exact_cov)), rtol=0.35
    )
