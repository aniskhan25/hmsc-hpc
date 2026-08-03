"""Neural proposal and SNIS diagnostics for Neural-HMSC importance sampling.

Implements the frozen Milestone 1 architecture and diagnostics from
``docs/neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md``:
a permutation-aware DeepSets encoder, a conditional masked autoregressive
flow (MAF) proposal over fixed-effect ``Beta``, and self-normalized
importance-sampling (SNIS) diagnostics (effective sample size and Pareto
``k-hat``) used to certify or reject the proposal in-band.

This module implements the *proposal* only. It never defines the accepted
posterior on its own: correctness comes from reweighting its samples against
``pyhmsc.neural.fixed_effect_probit_oracle.fixed_effect_exact_log_target``,
not from trusting the flow. Per the preregistration's stop rules, this module
must not be trained against the sealed teacher-chain seed ledger, or used to
report a qualified result, until a separate implementation-review
authorization passes.
"""

from __future__ import annotations

import tensorflow as tf
import tensorflow_probability as tfp

tfb = tfp.bijectors
tfd = tfp.distributions


class FixedEffectContextEncoder(tf.keras.Model):
    """Permutation-aware two-stream DeepSets encoder over sites and species.

    Site-axis aggregation is mean-pooling only, so the encoder is invariant
    to site order. Per-species features are themselves mean-pooled over
    sites, so the encoder is equivariant to species order (permuting species
    permutes the corresponding output rows and nothing else). There are no
    site/species identifiers, positional embeddings, attention, recurrence,
    dropout, or batch normalization, matching the frozen representation.
    """

    def __init__(self, hidden_units: int = 64, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.hidden_units = int(hidden_units)
        self.site_mlp = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(self.hidden_units, activation="swish"),
                tf.keras.layers.Dense(self.hidden_units, activation="swish"),
            ]
        )
        self.species_mlp = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(self.hidden_units, activation="swish"),
                tf.keras.layers.Dense(self.hidden_units, activation="swish"),
            ]
        )
        self.global_dense = tf.keras.layers.Dense(self.hidden_units, activation="swish")

    def call(self, X: tf.Tensor, Y: tf.Tensor) -> tf.Tensor:
        """Encode ``(X, Y)`` into a per-species context.

        Parameters
        ----------
        X:
            Design matrix shaped ``[batch, n_sites, n_covariates]``.
        Y:
            Binary response shaped ``[batch, n_sites, n_species]``.

        Returns
        -------
        Per-species context shaped ``[batch, n_species, 2 * hidden_units]``.
        """
        X = tf.cast(X, tf.float32)
        Y = tf.cast(Y, tf.float32)
        n_sites = tf.shape(X)[1]
        n_species = tf.shape(Y)[2]

        site_richness = tf.reduce_mean(Y, axis=2, keepdims=True)
        site_features = tf.concat([X, site_richness], axis=-1)
        site_hidden = self.site_mlp(site_features)
        site_context = tf.reduce_mean(site_hidden, axis=1)

        species_prevalence = tf.reduce_mean(Y, axis=1)
        covariate = X[..., 1] if X.shape[-1] > 1 else X[..., 0]
        cross_moment = tf.einsum("bn,bns->bs", covariate, Y) / tf.cast(
            n_sites, tf.float32
        )
        species_raw = tf.stack([species_prevalence, cross_moment], axis=-1)
        species_hidden = self.species_mlp(species_raw)
        species_pooled = tf.reduce_mean(species_hidden, axis=1)

        global_context = self.global_dense(
            tf.concat([site_context, species_pooled], axis=-1)
        )
        global_broadcast = tf.tile(global_context[:, None, :], [1, n_species, 1])
        return tf.concat([species_hidden, global_broadcast], axis=-1)


class FixedEffectFlowProposal(tf.keras.Model):
    """Conditional masked autoregressive flow proposal over species-level Beta.

    One flow is shared across all species; species enter only through the
    per-species context produced by :class:`FixedEffectContextEncoder`, so
    the parameter count does not scale with the number of species in a
    dataset. This is a proposal only: it is never treated as the accepted
    posterior (see module docstring).
    """

    def __init__(
        self,
        n_covariates: int,
        hidden_units: int = 64,
        n_autoregressive_steps: int = 4,
        made_hidden_units: tuple[int, ...] = (64, 64),
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        if n_covariates <= 0:
            raise ValueError("n_covariates must be positive")
        if n_autoregressive_steps <= 0:
            raise ValueError("n_autoregressive_steps must be positive")
        self.n_covariates = int(n_covariates)
        self.encoder = FixedEffectContextEncoder(hidden_units=hidden_units)
        context_dim = 2 * hidden_units
        self.mades = [
            tfb.AutoregressiveNetwork(
                params=2,
                event_shape=[self.n_covariates],
                conditional=True,
                conditional_event_shape=[context_dim],
                hidden_units=list(made_hidden_units),
                activation="swish",
                name=f"nis_made_{step}",
            )
            for step in range(n_autoregressive_steps)
        ]
        bijectors = []
        self._maf_names = []
        for step, made in enumerate(self.mades):
            maf_name = f"nis_maf_{step}"
            bijectors.append(
                tfb.MaskedAutoregressiveFlow(shift_and_log_scale_fn=made, name=maf_name)
            )
            self._maf_names.append(maf_name)
            if step < len(self.mades) - 1:
                bijectors.append(
                    tfb.Permute(permutation=list(reversed(range(self.n_covariates))))
                )
        self.flow_bijector = tfb.Chain(list(reversed(bijectors)))

    def _conditional_kwargs(self, flat_context: tf.Tensor) -> dict:
        return {name: {"conditional_input": flat_context} for name in self._maf_names}

    def _base_distribution(self) -> tfd.Distribution:
        return tfd.Sample(
            tfd.Normal(loc=tf.zeros([], dtype=tf.float32), scale=1.0),
            sample_shape=[self.n_covariates],
        )

    def _flat_context(self, X: tf.Tensor, Y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        context = self.encoder(X, Y)  # [batch, n_species, context_dim]
        batch = tf.shape(context)[0]
        n_species = tf.shape(context)[1]
        context_dim = context.shape[-1]
        flat_context = tf.reshape(context, [batch * n_species, context_dim])
        return flat_context, batch, n_species

    def sample(self, X: tf.Tensor, Y: tf.Tensor, seed: int | None = None) -> tf.Tensor:
        """Draw one proposal sample of Beta per species.

        Returns a tensor shaped ``[batch, n_covariates, n_species]`` to match
        the layout used throughout the rest of this project (covariates
        before species).
        """
        flat_context, batch, n_species = self._flat_context(X, Y)
        base = self._base_distribution()
        base_point = base.sample(sample_shape=[batch * n_species], seed=seed)
        flat_beta = self.flow_bijector.forward(
            base_point, **self._conditional_kwargs(flat_context)
        )
        beta = tf.reshape(flat_beta, [batch, n_species, self.n_covariates])
        return tf.transpose(beta, [0, 2, 1])

    def log_prob(self, beta: tf.Tensor, X: tf.Tensor, Y: tf.Tensor) -> tf.Tensor:
        """Evaluate the proposal's own log-density at ``beta``.

        Parameters
        ----------
        beta:
            Tensor shaped ``[batch, n_covariates, n_species]``.

        Returns
        -------
        Log-density summed over species, shaped ``[batch]``.
        """
        flat_context, batch, n_species = self._flat_context(X, Y)
        flat_beta = tf.reshape(
            tf.transpose(beta, [0, 2, 1]), [batch * n_species, self.n_covariates]
        )
        base = self._base_distribution()
        conditional_kwargs = self._conditional_kwargs(flat_context)
        base_point = self.flow_bijector.inverse(flat_beta, **conditional_kwargs)
        base_log_prob = base.log_prob(base_point)
        log_det = self.flow_bijector.forward_log_det_jacobian(
            base_point, event_ndims=1, **conditional_kwargs
        )
        flat_log_prob = base_log_prob - log_det
        return tf.reduce_sum(tf.reshape(flat_log_prob, [batch, n_species]), axis=-1)

    def encode_context(self, X: tf.Tensor, Y: tf.Tensor) -> tf.Tensor:
        """Encode one dataset's context once, for reuse across many draws.

        ``X``, ``Y`` must carry a single leading batch element (shape
        ``[1, n_sites, ...]``). Returns the per-species context shaped
        ``[n_species, 2 * hidden_units]``.

        Training on many teacher draws per context must not re-run the
        encoder once per draw (2000 teacher draws re-encoding an identical
        ``(X, Y)`` 2000 times is pure waste, and was the direct cause of an
        out-of-memory failure during the first production-training attempt
        on this milestone). Compute the context once per context per
        training step with this method, then evaluate many draws under it
        with :meth:`log_prob_from_context`.
        """
        context = self.encoder(X, Y)
        return tf.squeeze(context, axis=0)

    def log_prob_from_context(self, beta: tf.Tensor, context: tf.Tensor) -> tf.Tensor:
        """Evaluate the flow's log-density at ``beta`` under a shared, precomputed context.

        Parameters
        ----------
        beta:
            Tensor shaped ``[batch, n_covariates, n_species]`` — many draws
            under the *same* dataset context (e.g. many teacher draws for one
            training context).
        context:
            The output of :meth:`encode_context` for that dataset, shaped
            ``[n_species, 2 * hidden_units]``.

        Returns
        -------
        Log-density summed over species, shaped ``[batch]``.
        """
        batch = tf.shape(beta)[0]
        n_species = tf.shape(context)[0]
        context_dim = context.shape[-1]
        flat_context = tf.reshape(
            tf.tile(context[None, :, :], [batch, 1, 1]), [batch * n_species, context_dim]
        )
        flat_beta = tf.reshape(
            tf.transpose(beta, [0, 2, 1]), [batch * n_species, self.n_covariates]
        )
        base = self._base_distribution()
        conditional_kwargs = self._conditional_kwargs(flat_context)
        base_point = self.flow_bijector.inverse(flat_beta, **conditional_kwargs)
        base_log_prob = base.log_prob(base_point)
        log_det = self.flow_bijector.forward_log_det_jacobian(
            base_point, event_ndims=1, **conditional_kwargs
        )
        flat_log_prob = base_log_prob - log_det
        return tf.reduce_sum(tf.reshape(flat_log_prob, [batch, n_species]), axis=-1)

    def sample_from_context(
        self, context: tf.Tensor, n_draws: int, seed: int | None = None
    ) -> tf.Tensor:
        """Draw many proposal samples under a shared, precomputed context.

        The inference-time counterpart to :meth:`log_prob_from_context`'s
        efficiency principle: fixed validation needs many independent draws
        per context to compute SNIS diagnostics, not one encoder call per
        draw. Only the (small) context is tiled, not the raw ``(X, Y)``.

        Returns a tensor shaped ``[n_draws, n_covariates, n_species]``.
        """
        n_species = tf.shape(context)[0]
        context_dim = context.shape[-1]
        flat_context = tf.reshape(
            tf.tile(context[None, :, :], [n_draws, 1, 1]),
            [n_draws * n_species, context_dim],
        )
        base = self._base_distribution()
        base_point = base.sample(sample_shape=[n_draws * n_species], seed=seed)
        flat_beta = self.flow_bijector.forward(
            base_point, **self._conditional_kwargs(flat_context)
        )
        beta = tf.reshape(flat_beta, [n_draws, n_species, self.n_covariates])
        return tf.transpose(beta, [0, 2, 1])


def self_normalized_importance_weights(
    log_target: tf.Tensor, log_proposal: tf.Tensor
) -> tf.Tensor:
    """Self-normalized importance weights from log target/proposal densities.

    Returns weights summing to 1, computed via a log-sum-exp-stable softmax
    of ``log_target - log_proposal``.
    """
    log_ratio = tf.convert_to_tensor(log_target) - tf.convert_to_tensor(log_proposal)
    return tf.nn.softmax(log_ratio)


def effective_sample_size(weights: tf.Tensor) -> tf.Tensor:
    """Effective sample size of self-normalized importance weights.

    ``ESS = 1 / sum(w_i^2)`` for weights summing to 1. Divide by the sample
    count to obtain the frozen ESS-ratio gate.
    """
    weights = tf.convert_to_tensor(weights)
    return 1.0 / tf.reduce_sum(tf.square(weights))


def pareto_khat(log_weights: tf.Tensor) -> float:
    """Pareto tail-shape diagnostic for importance weights.

    Fits a generalized Pareto distribution by maximum likelihood
    (``scipy.stats.genpareto.fit``) to the upper tail of the (unnormalized)
    log importance weights, following the tail-size convention
    ``M = min(0.2 * S, 3 * sqrt(S))`` used by Pareto-smoothed importance
    sampling (Vehtari et al. 2015/2024). This uses the same shape-parameter
    sign convention as ``scipy.stats.genpareto`` and as the Pareto ``k-hat``
    diagnostic in the PSIS literature: larger positive values indicate a
    heavier tail.

    This is a plain MLE fit, not the small-sample empirical-Bayes
    regularization used by production PSIS implementations (e.g.
    ``arviz.psislw``); it is adequate for Milestone 1's ordinary-fixture
    sanity checks and disposable gate, but should be cross-checked against a
    validated PSIS implementation before any production fixed-validation or
    reserved-evaluation gate is scored for real.

    A returned value at or below ``0.7`` indicates the importance-sampling
    estimate is likely reliable; above ``0.7`` indicates an unreliable tail,
    per the frozen gate in the preregistration.
    """
    import numpy as np
    from scipy.stats import genpareto

    log_weights = tf.convert_to_tensor(log_weights)
    weights = np.exp((log_weights - tf.reduce_max(log_weights)).numpy().astype(np.float64))
    n = weights.shape[0]
    tail_size = int(max(min(np.ceil(0.2 * n), np.ceil(3.0 * np.sqrt(n))), 5))
    sorted_weights = np.sort(weights)
    cutoff = sorted_weights[-tail_size - 1]
    exceedances = sorted_weights[-tail_size:] - cutoff
    shape, _location, _scale = genpareto.fit(exceedances, floc=0.0)
    return float(shape)


def weighted_quantile(values, weights, quantiles):
    """Weighted quantiles of a 1-D self-normalized-importance-weighted sample.

    Used for the Milestone 1 Fixed Validation Gates' SBC-coverage and
    interval-overlap checks. The preregistration names both gates without
    specifying an estimator; this is a standard weighted-empirical-CDF
    quantile (the smallest ``value`` whose cumulative normalized weight
    reaches each target quantile) -- not an approximation choice specific to
    this codebase, but recorded here because it was not previously frozen
    anywhere.

    Parameters
    ----------
    values, weights:
        1-D arrays of equal length. ``weights`` need not be pre-normalized.
    quantiles:
        Sequence of target quantiles in ``[0, 1]``.
    """
    import numpy as np

    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    order = np.argsort(values)
    sorted_values = values[order]
    cumulative = np.cumsum(weights[order])
    cumulative = cumulative / cumulative[-1]
    return np.array(
        [sorted_values[np.searchsorted(cumulative, q)] for q in quantiles]
    )


def interval_overlap(a_low: float, a_high: float, b_low: float, b_high: float) -> float:
    """Jaccard-style overlap coefficient between two closed intervals.

    ``length(intersection) / length(union)``, in ``[0, 1]``. Used for the
    Milestone 1 Fixed Validation Gates' "median 95% interval overlap" check,
    which the preregistration names without specifying a formula; recorded
    here for the same reason as :func:`weighted_quantile`. Two coincident
    degenerate (zero-width) intervals return ``1.0``.
    """
    intersection = max(0.0, min(a_high, b_high) - max(a_low, b_low))
    union = max(a_high, b_high) - min(a_low, b_low)
    if union <= 0.0:
        return 1.0
    return intersection / union


def snis_weighted_mean(values, weights):
    """Self-normalized-importance-weighted mean along the leading (draw) axis."""
    import numpy as np

    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    return np.tensordot(weights, values, axes=(0, 0))


def snis_predictive_probability(beta_draws, weights, X):
    """SNIS-weighted posterior-predictive probit probability.

    Parameters
    ----------
    beta_draws:
        ``[n_draws, n_covariates, n_species]``.
    weights:
        ``[n_draws]``, need not be pre-normalized.
    X:
        Design matrix, ``[n_sites, n_covariates]``.

    Returns
    -------
    ``[n_sites, n_species]`` predictive probability, the self-normalized-
    importance-weighted average of ``Phi(X @ beta)`` over draws -- the same
    plug-in posterior-predictive estimator used for the held-out Brier/
    log-loss Fixed Validation gate.
    """
    import numpy as np
    from scipy.special import ndtr

    beta_draws = np.asarray(beta_draws, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    X = np.asarray(X, dtype=np.float64)
    linear = np.einsum("ni,dis->dns", X, beta_draws)
    probability = ndtr(linear)
    return np.tensordot(weights, probability, axes=(0, 0))
