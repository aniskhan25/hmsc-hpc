"""Attention-conditioned flow-matching transport for Neural-HMSC.

Implements the frozen Milestone 1 architecture from
``docs/neural_hmsc_flow_transport_v0_1_preregistration_2026-08-04.md``: a
Set Transformer encoder (Lee et al., 2019), a conditional flow-matching
vector field (Lipman et al., 2023) integrated by a fixed-step RK4 solver,
and the augmented-ODE machinery (Chen et al., 2018) needed for its exact
log-determinant-Jacobian.

This module implements the *transport* only. Unlike
``pyhmsc.neural.importance_sampling.FixedEffectFlowProposal``, the flow here
is never evaluated as a normalized probability density and never used as an
importance-sampling proposal: it is a deterministic, differentiable map
`T_context: z -> Beta` with a tractable Jacobian, used to reparameterize
Hamiltonian Monte Carlo. Correctness comes from HMC's own Metropolis
accept/reject step against the exact target
(``pyhmsc.neural.fixed_effect_probit_oracle.fixed_effect_exact_log_target``),
not from the transport being accurate. Per the preregistration's stop rules,
this module must not be trained against the sealed teacher-chain seed
ledger, or used to report a qualified result, until a separate
implementation-review authorization passes.
"""

from __future__ import annotations

import tensorflow as tf


class SelfAttentionBlock(tf.keras.layers.Layer):
    """One Set-Attention Block (Lee et al., 2019): MHA + residual + FF + residual."""

    def __init__(self, dim: int = 64, num_heads: int = 4, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=dim // num_heads
        )
        self.norm1 = tf.keras.layers.LayerNormalization()
        self.feed_forward = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(dim, activation="swish"),
                tf.keras.layers.Dense(dim),
            ]
        )
        self.norm2 = tf.keras.layers.LayerNormalization()

    def call(self, x: tf.Tensor) -> tf.Tensor:
        attended = self.attention(x, x)
        x = self.norm1(x + attended)
        return self.norm2(x + self.feed_forward(x))


class PoolingByMultiheadAttention(tf.keras.layers.Layer):
    """PMA (Lee et al., 2019): attention-pool a set to a fixed number of seed outputs."""

    def __init__(
        self, dim: int = 64, num_heads: int = 4, num_seeds: int = 1, **kwargs: object
    ) -> None:
        super().__init__(**kwargs)
        self.dim = int(dim)
        self.num_seeds = int(num_seeds)
        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=dim // num_heads
        )

    def build(self, input_shape: tf.TensorShape) -> None:
        self.seed = self.add_weight(
            shape=(1, self.num_seeds, self.dim),
            initializer="glorot_uniform",
            trainable=True,
            name="pma_seed",
        )
        super().build(input_shape)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        batch = tf.shape(x)[0]
        seed = tf.tile(self.seed, [batch, 1, 1])
        pooled = self.attention(seed, x)
        if self.num_seeds == 1:
            return tf.squeeze(pooled, axis=1)
        return pooled


class SetTransformerEncoder(tf.keras.Model):
    """Attention-based permutation-invariant/equivariant encoder.

    Replaces the mean-pooling DeepSets encoder
    (``pyhmsc.neural.importance_sampling.FixedEffectContextEncoder``) used
    by the closed ``neural_hmsc_importance_sampling_v0_1`` protocol. Mean
    pooling collapses all per-site/per-species information into a single
    averaged vector before the flow ever sees it; self-attention lets the
    encoder weight informative sites/species instead of averaging all of
    them equally, and species-axis self-attention lets species share
    information with each other, which mean-pooling could not represent at
    all. See the preregistration's "Why This Design" section for the full
    rationale tying this to the prior attempt's diagnosed failure.
    """

    def __init__(
        self, dim: int = 64, num_heads: int = 4, n_blocks: int = 2, **kwargs: object
    ) -> None:
        super().__init__(**kwargs)
        self.dim = int(dim)
        self.site_embed = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(dim, activation="swish"),
                tf.keras.layers.Dense(dim, activation="swish"),
            ]
        )
        # `tf.keras.Sequential`, not a plain Python list: a bare list of
        # layers is discovered by Keras's own `trainable_variables` walker
        # but NOT by `tf.train.Checkpoint`'s object-graph walker, which
        # silently drops these weights from every checkpoint (found via a
        # failed checkpoint-roundtrip check in the disposable gate -- see
        # `examples/run_flow_transport_v0_1_disposable_gate.py`). Sequential
        # is a proper trackable object and applies each block in order on a
        # single input, exactly matching the prior for-loop's behavior.
        self.site_blocks = tf.keras.Sequential(
            [SelfAttentionBlock(dim, num_heads) for _ in range(n_blocks)]
        )
        self.site_pool = PoolingByMultiheadAttention(dim, num_heads, num_seeds=1)

        self.species_embed = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(dim, activation="swish"),
                tf.keras.layers.Dense(dim, activation="swish"),
            ]
        )
        self.species_blocks = tf.keras.Sequential(
            [SelfAttentionBlock(dim, num_heads) for _ in range(n_blocks)]
        )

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
        Per-species context shaped ``[batch, n_species, dim]``.
        """
        X = tf.cast(X, tf.float32)
        Y = tf.cast(Y, tf.float32)
        n_sites = tf.shape(X)[1]
        n_species = tf.shape(Y)[2]

        site_richness = tf.reduce_mean(Y, axis=2, keepdims=True)
        site_features = tf.concat([X, site_richness], axis=-1)
        site_hidden = self.site_embed(site_features)
        site_hidden = self.site_blocks(site_hidden)
        site_summary = self.site_pool(site_hidden)  # [batch, dim]

        species_prevalence = tf.reduce_mean(Y, axis=1)
        covariate = X[..., 1] if X.shape[-1] > 1 else X[..., 0]
        cross_moment = tf.einsum("bn,bns->bs", covariate, Y) / tf.cast(
            n_sites, tf.float32
        )
        species_raw = tf.stack([species_prevalence, cross_moment], axis=-1)
        site_summary_broadcast = tf.tile(
            site_summary[:, None, :], [1, n_species, 1]
        )
        species_input = tf.concat([species_raw, site_summary_broadcast], axis=-1)
        species_hidden = self.species_embed(species_input)
        species_hidden = self.species_blocks(species_hidden)
        return species_hidden


class FlowMatchingVectorField(tf.keras.Model):
    """Time-conditioned vector field ``v_theta(t, z, context)`` over ``R^n``.

    One field is shared across all species; species enter only through the
    per-species ``context`` from :class:`SetTransformerEncoder`, exactly as
    ``FixedEffectFlowProposal``'s flow shared weights across species.
    """

    def __init__(
        self, n_covariates: int, hidden_units: int = 64, **kwargs: object
    ) -> None:
        super().__init__(**kwargs)
        self.n_covariates = int(n_covariates)
        self.mlp = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(hidden_units, activation="swish"),
                tf.keras.layers.Dense(hidden_units, activation="swish"),
                tf.keras.layers.Dense(hidden_units, activation="swish"),
                tf.keras.layers.Dense(self.n_covariates),
            ]
        )

    def call(self, t: tf.Tensor, z: tf.Tensor, context: tf.Tensor) -> tf.Tensor:
        """Evaluate the vector field at ``(t, z)`` under ``context``.

        Parameters
        ----------
        t:
            Scalar (broadcast across the batch, as used during RK4
            integration) or ``[batch]``/``[batch, 1]``-shaped time (as used
            during flow-matching training, where each row has its own
            random ``t``).
        z:
            ``[batch, n_covariates]``.
        context:
            ``[batch, context_dim]``.
        """
        # Always computes in float32 (the MLP's native weight dtype); Keras's
        # Model.__call__ re-casts a layer's return value to its compute
        # dtype regardless of what `call()` internally returns, so a
        # cast-back-to-input-dtype attempted *inside* `call()` has no effect.
        # Callers needing float64 (HMC's Metropolis correction requires it)
        # must cast the result themselves -- see `_evaluate_vector_field`
        # below, used by every RK4 call site instead of calling this
        # directly.
        z = tf.cast(z, tf.float32)
        batch = tf.shape(z)[0]
        t = tf.cast(tf.convert_to_tensor(t), tf.float32)
        if t.shape.rank == 0:
            t_vec = tf.fill([batch, 1], t)
        else:
            t_vec = tf.reshape(t, [batch, 1])
        inputs = tf.concat([t_vec, z, tf.cast(context, tf.float32)], axis=-1)
        return self.mlp(inputs)


def _evaluate_vector_field(vector_field, t: tf.Tensor, z: tf.Tensor, context: tf.Tensor) -> tf.Tensor:
    """Evaluate ``vector_field`` and cast the result back to ``z``'s dtype.

    ``tf.keras.Model.__call__`` re-casts a layer's return value to its
    compute dtype (float32) regardless of what ``call()`` internally
    returns, so every call site needing float64 (HMC's Metropolis
    correction requires it; RK4 arithmetic requires matching dtypes) must
    re-cast explicitly rather than relying on the vector field's own return
    dtype. Every direct call to ``vector_field(...)`` in this module goes
    through this wrapper instead of calling it bare.
    """
    return tf.cast(vector_field(t, z, context), z.dtype)


def rk4_integrate(vector_field, z0: tf.Tensor, context: tf.Tensor, n_steps: int = 16) -> tf.Tensor:
    """Fixed-step RK4 integration of ``dz/dt = vector_field(t, z, context)``.

    Integrates forward from ``t=0`` (``z0``) to ``t=1``. Frozen at 16 steps,
    no adaptive step-size control, for determinism (see the
    preregistration's Frozen Neural Representation section).
    """
    dt = tf.cast(1.0 / n_steps, z0.dtype)
    z = z0
    t = tf.cast(0.0, z0.dtype)
    for _ in range(n_steps):
        k1 = _evaluate_vector_field(vector_field, t, z, context)
        k2 = _evaluate_vector_field(vector_field, t + dt / 2.0, z + dt / 2.0 * k1, context)
        k3 = _evaluate_vector_field(vector_field, t + dt / 2.0, z + dt / 2.0 * k2, context)
        k4 = _evaluate_vector_field(vector_field, t + dt, z + dt * k3, context)
        z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t = t + dt
    return z


def _exact_divergence(vector_field, t: tf.Tensor, z: tf.Tensor, context: tf.Tensor) -> tf.Tensor:
    """Exact ``tr(dv/dz)`` at ``(t, z)`` via a full batch Jacobian.

    Exact (not a stochastic Hutchinson estimator), since ``n_covariates`` is
    small (3) -- see the preregistration's Frozen Neural Representation
    section. Differentiates in ``z``'s own dtype (typically float64 for
    HMC): the vector field's internal float32 computation is bridged by a
    differentiable cast, which does not break gradient flow.
    """
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(z)
        v = _evaluate_vector_field(vector_field, t, z, context)
    # experimental_use_pfor=False: a plain per-row loop instead of
    # batch_jacobian's default vectorized `pfor` conversion (needs
    # persistent=True in eager mode). `pfor`'s internal conversion cache was
    # observed to accumulate across a large pytest session until this call
    # started hanging (reproducibly, after a specific combination of
    # ~30-plus unrelated prior tests) despite this module's own tests always
    # passing in isolation. n_covariates is only 2-3, so the vectorization
    # pfor buys is not worth that fragility.
    jacobian = tape.batch_jacobian(
        v, z, experimental_use_pfor=False
    )  # [batch, n_covariates, n_covariates]
    return tf.linalg.trace(jacobian)


def rk4_integrate_with_log_det_jacobian(
    vector_field, z0: tf.Tensor, context: tf.Tensor, n_steps: int = 16
) -> tuple[tf.Tensor, tf.Tensor]:
    """RK4 integration of the augmented ODE tracking the exact log-det-Jacobian.

    Jointly integrates ``dz/dt = v(t, z, context)`` and
    ``d(log|det J|)/dt = tr(dv/dz)`` (the instantaneous change-of-variables
    identity; Chen et al., 2018), so that
    ``log p_Z(z0) - log p_X(T(z0)) = -log|det J|`` gives the exact Jacobian
    correction for using ``T = rk4_integrate`` as a change of variables.

    Returns ``(z(1), log_det_jacobian)``, both matching ``z0``'s batch shape
    (the trailing feature dimension is reduced away for the Jacobian term).
    """
    dt = tf.cast(1.0 / n_steps, z0.dtype)
    z = z0
    log_det = tf.zeros(tf.shape(z0)[:-1], dtype=z0.dtype)
    t = tf.cast(0.0, z0.dtype)

    def augmented(t_, z_):
        v = _evaluate_vector_field(vector_field, t_, z_, context)
        div = _exact_divergence(vector_field, t_, z_, context)
        return v, div

    for _ in range(n_steps):
        k1_z, k1_d = augmented(t, z)
        k2_z, k2_d = augmented(t + dt / 2.0, z + dt / 2.0 * k1_z)
        k3_z, k3_d = augmented(t + dt / 2.0, z + dt / 2.0 * k2_z)
        k4_z, k4_d = augmented(t + dt, z + dt * k3_z)
        z = z + (dt / 6.0) * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
        log_det = log_det + (dt / 6.0) * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)
        t = t + dt
    return z, log_det


def flow_matching_loss(
    vector_field, x1: tf.Tensor, context: tf.Tensor, seed: int | None = None
) -> tf.Tensor:
    """Conditional (rectified/linear) flow-matching regression loss.

    For each teacher draw ``x1`` (a pooled ``native_gibbs`` ``Beta`` draw,
    already flattened to one row per species with its matching context
    row), draws ``x0 ~ Normal(0, I)`` and ``t ~ Uniform(0, 1)``, forms
    ``x_t = (1 - t) x0 + t x1``, and regresses
    ``v_theta(t, x_t, context)`` against the constant target velocity
    ``x1 - x0`` (Lipman et al., 2023). Unlike
    :class:`~pyhmsc.neural.importance_sampling.FixedEffectFlowProposal`'s
    maximum-likelihood objective, this is a direct regression with no
    Jacobian term, so training does not need the augmented-ODE machinery at
    all -- only sampling and the HMC transport correction do.
    """
    x1 = tf.convert_to_tensor(x1)
    batch = tf.shape(x1)[0]
    x0 = tf.random.normal(tf.shape(x1), dtype=x1.dtype, seed=seed)
    t = tf.random.uniform([batch], dtype=x1.dtype, seed=seed)
    t_broadcast = t[:, None]
    x_t = (1.0 - t_broadcast) * x0 + t_broadcast * x1
    target_velocity = x1 - x0
    predicted_velocity = vector_field(t, x_t, context)
    return tf.reduce_mean(tf.reduce_sum(tf.square(predicted_velocity - target_velocity), axis=-1))


class FlowTransport(tf.keras.Model):
    """Attention-conditioned flow-matching transport for HMC.

    Combines :class:`SetTransformerEncoder` and
    :class:`FlowMatchingVectorField` via the RK4 integrators above into the
    ``T_context: z -> Beta`` map and its exact log-determinant-Jacobian,
    operating on the whole ``(n_covariates, n_species)`` state at once
    (matching how the exact target and ``native_gibbs`` both treat ``Beta``
    as one joint block, and how the preregistration's frozen candidates are
    specified). Because the prior and likelihood are independent across
    species given shared ``X``, the transform is block-diagonal across
    species, so the joint log-det-Jacobian is exactly the sum of the
    per-species log-dets computed by the flattened integrator.
    """

    def __init__(
        self,
        n_covariates: int,
        hidden_units: int = 64,
        num_heads: int = 4,
        n_blocks: int = 2,
        n_ode_steps: int = 16,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.n_covariates = int(n_covariates)
        self.n_ode_steps = int(n_ode_steps)
        self.encoder = SetTransformerEncoder(
            dim=hidden_units, num_heads=num_heads, n_blocks=n_blocks
        )
        self.vector_field = FlowMatchingVectorField(
            n_covariates=n_covariates, hidden_units=hidden_units
        )

    def encode_context(self, X: tf.Tensor, Y: tf.Tensor) -> tf.Tensor:
        """``X``, ``Y`` carry a single leading batch element; returns
        ``[n_species, dim]``, matching
        ``FixedEffectFlowProposal.encode_context``'s contract."""
        context = self.encoder(X, Y)
        return tf.squeeze(context, axis=0)

    def _flatten(self, state: tf.Tensor, context: tf.Tensor):
        """``state``: ``[batch, n_covariates, n_species]``; ``context``:
        ``[n_species, context_dim]``. Returns flattened
        ``(state, context)`` pairs of shape ``[batch * n_species, ...]``."""
        batch = tf.shape(state)[0]
        n_species = tf.shape(state)[2]
        flat_state = tf.reshape(
            tf.transpose(state, [0, 2, 1]), [batch * n_species, self.n_covariates]
        )
        context_dim = context.shape[-1]
        flat_context = tf.reshape(
            tf.tile(context[None, :, :], [batch, 1, 1]), [batch * n_species, context_dim]
        )
        return flat_state, flat_context, batch, n_species

    def forward(self, z: tf.Tensor, context: tf.Tensor) -> tf.Tensor:
        """``z``: base-noise state shaped ``[batch, n_covariates, n_species]``.

        Returns ``Beta = T_context(z)`` of the same shape, without the
        Jacobian (use :meth:`forward_with_log_det_jacobian` for HMC).
        """
        flat_z, flat_context, batch, n_species = self._flatten(z, context)
        flat_beta = rk4_integrate(
            self.vector_field, flat_z, flat_context, n_steps=self.n_ode_steps
        )
        return tf.transpose(
            tf.reshape(flat_beta, [batch, n_species, self.n_covariates]), [0, 2, 1]
        )

    def forward_with_log_det_jacobian(
        self, z: tf.Tensor, context: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor]:
        """As :meth:`forward`, plus the exact log-det-Jacobian summed over
        species, shaped ``[batch]`` -- the correction term needed for
        transport-HMC's target log-density in ``z``-space."""
        flat_z, flat_context, batch, n_species = self._flatten(z, context)
        flat_beta, flat_log_det = rk4_integrate_with_log_det_jacobian(
            self.vector_field, flat_z, flat_context, n_steps=self.n_ode_steps
        )
        beta = tf.transpose(
            tf.reshape(flat_beta, [batch, n_species, self.n_covariates]), [0, 2, 1]
        )
        log_det = tf.reduce_sum(tf.reshape(flat_log_det, [batch, n_species]), axis=-1)
        return beta, log_det


def make_transport_target_log_prob_fn(
    exact_log_target_fn,
    X: tf.Tensor,
    Y: tf.Tensor,
    beta_scale: float,
    transport: "FlowTransport | None" = None,
    context: tf.Tensor | None = None,
):
    """Build a ``z``-space ``target_log_prob_fn`` for HMC.

    If ``transport`` is ``None`` (the ``identity_hmc`` control), ``z`` is
    interpreted directly as ``Beta`` with zero log-det -- ordinary HMC on
    the untransformed target, isolating the benefit of HMC itself from the
    learned transport. Otherwise ``z`` is transported through ``transport``
    and the exact log-det-Jacobian is added, so HMC's Metropolis step
    remains exact with respect to ``exact_log_target_fn`` regardless of
    transport quality.
    """
    X64 = tf.constant(X, dtype=tf.float64)
    Y64 = tf.constant(Y, dtype=tf.float64)

    def target_log_prob_fn(z: tf.Tensor) -> tf.Tensor:
        if transport is None:
            beta = z
            log_det = tf.zeros(tf.shape(z)[:1], dtype=z.dtype)
        else:
            beta, log_det = transport.forward_with_log_det_jacobian(z, context)
        oracle_log_target = exact_log_target_fn(
            tf.cast(beta, tf.float64), X64, Y64, beta_scale=beta_scale
        )
        return tf.cast(oracle_log_target, z.dtype) + tf.cast(log_det, z.dtype)

    return target_log_prob_fn


def run_transport_hmc(
    target_log_prob_fn,
    initial_state: tf.Tensor,
    *,
    num_results: int,
    num_burnin_steps: int,
    num_leapfrog_steps: int = 10,
    step_size: float = 0.05,
    target_accept_prob: float = 0.80,
    seed: int,
):
    """Run Metropolis-corrected HMC against ``target_log_prob_fn``.

    Frozen settings match the preregistration: dual-averaging step-size
    adaptation during the first 80% of warmup only, no adaptation after
    warmup. Reuses ``tensorflow_probability``'s HMC kernel directly (the
    same reuse-don't-reimplement convention as
    ``pyhmsc.neural.generative_iid_mcmc.run_exact_model_mcmc``), so
    correctness of the Metropolis step itself is not new code in this
    module.
    """
    import tensorflow_probability as tfp

    inner = tfp.mcmc.HamiltonianMonteCarlo(
        target_log_prob_fn=target_log_prob_fn,
        step_size=tf.cast(step_size, initial_state.dtype),
        num_leapfrog_steps=num_leapfrog_steps,
    )
    kernel = tfp.mcmc.DualAveragingStepSizeAdaptation(
        inner_kernel=inner,
        num_adaptation_steps=max(int(0.8 * num_burnin_steps), 1),
        target_accept_prob=tf.cast(target_accept_prob, initial_state.dtype),
    )

    # Graph-compiled, not eager: each step differentiates through the
    # augmented-ODE's nested per-stage Jacobian (needed for both the
    # log-det term and HMC's own gradient of it), which eager execution
    # retraces from scratch on every single call. Measured ~50x faster
    # compiled (0.5s for 100 steps after a one-time ~26s trace) than eager
    # (did not finish 400 steps in several minutes) for this reason.
    @tf.function
    def _sample():
        return tfp.mcmc.sample_chain(
            num_results=num_results,
            num_burnin_steps=num_burnin_steps,
            current_state=initial_state,
            kernel=kernel,
            seed=tf.constant([int(seed), 1], dtype=tf.int32),
            trace_fn=lambda _, results: results.inner_results.log_accept_ratio,
        )

    samples, trace = _sample()
    acceptance = tf.minimum(1.0, tf.exp(trace))
    return samples, acceptance
