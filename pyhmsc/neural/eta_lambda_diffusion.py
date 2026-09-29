"""Minimal score-based diffusion (DDPM) building blocks for a candidate
new neural-HMSC idea: score-based diffusion posterior estimation for the
``(Eta, Lambda)`` random-effect block, trained via denoising score
matching (not ELBO), with an explicit asymptotic-correction layer
planned as a later stage -- per the go/no-go review's staged plan,
``docs/eta_lambda_diffusion_go_no_go_review_2026-09-29.md``.

Why diffusion, and why score matching instead of ELBO: every prior
amortized attempt in this line (independence M-H's one-shot proposal,
`generative-neural-hmsc` v1/v2/v3's variational posteriors) either
collapsed, crashed, or -- v3's most direct precedent, same conditional
structure -- converged cleanly under its own objective while recovering
essentially zero real signal (association-truth correlation ~0.16).
Reverse-KL/ELBO objectives are known to be mode-seeking and can settle
on an easy, uninformative approximation when the variational family is
a poor match for a complex target; denoising score matching instead
trains directly against real (or simulated) *samples* from the target,
a fundamentally different, empirically more robust signal, and
diffusion models are known to represent complex/multimodal
distributions far better than the simple parametric families
(low-rank Student-t, single Gaussian) tried so far.

Standard variance-preserving DDPM (Ho et al. 2020) -- no novelty
claimed in the diffusion mechanics themselves, only in applying them
(later, with an explicit correction layer) to this specific
identifiability-respecting, shrinkage-prior-shaped target. Kept
deliberately minimal (small MLP score network, linear beta schedule,
ancestral sampling) for a cheap go/no-go check, not a production
architecture.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import tensorflow as tf


class DiffusionSchedule:
    """Linear variance-preserving beta schedule, precomputed once."""

    def __init__(self, num_steps: int, beta_start: float = 1e-4, beta_end: float = 0.02, dtype=tf.float32):
        self.num_steps = int(num_steps)
        betas = np.linspace(beta_start, beta_end, self.num_steps, dtype=np.float64)
        alphas = 1.0 - betas
        alpha_bars = np.cumprod(alphas)
        alpha_bars_prev = np.concatenate([[1.0], alpha_bars[:-1]])
        self.betas = tf.constant(betas, dtype=dtype)
        self.alphas = tf.constant(alphas, dtype=dtype)
        self.alpha_bars = tf.constant(alpha_bars, dtype=dtype)
        self.sqrt_alpha_bars = tf.constant(np.sqrt(alpha_bars), dtype=dtype)
        self.sqrt_one_minus_alpha_bars = tf.constant(np.sqrt(1.0 - alpha_bars), dtype=dtype)
        # Posterior variance for the reverse step (Ho et al. eq. 7).
        posterior_variance = betas * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars)
        self.posterior_variance = tf.constant(posterior_variance, dtype=dtype)


def _sinusoidal_time_embedding(t: tf.Tensor, dim: int) -> tf.Tensor:
    """``t``: ``[batch]`` integer timesteps -> ``[batch, dim]`` embedding."""
    t = tf.cast(t, tf.float32)[:, None]
    half = dim // 2
    freqs = tf.exp(-np.log(10000.0) * tf.range(half, dtype=tf.float32) / max(half - 1, 1))
    args = t * freqs[None, :]
    embedding = tf.concat([tf.sin(args), tf.cos(args)], axis=-1)
    if dim % 2:
        embedding = tf.concat([embedding, tf.zeros_like(embedding[:, :1])], axis=-1)
    return embedding


class MlpScoreNetwork(tf.keras.Model):
    """``eps_theta(x_t, t[, context]) -> predicted noise``, same shape as
    ``x_t``. Small MLP with time-embedding conditioning, optionally
    concatenating a fixed external context vector (unused --
    ``context=None`` -- for the first go/no-go step, which trains on
    samples from a single fixed target and so needs no conditioning)."""

    def __init__(self, dim: int, *, hidden_width: int = 256, depth: int = 4, time_embed_dim: int = 64, **kwargs):
        super().__init__(**kwargs)
        self.dim = int(dim)
        self.time_embed_dim = int(time_embed_dim)
        self.time_dense = tf.keras.layers.Dense(time_embed_dim, activation="gelu")
        self.blocks = [
            tf.keras.layers.Dense(hidden_width, activation="gelu") for _ in range(depth)
        ]
        self.output_dense = tf.keras.layers.Dense(dim)

    def call(self, x_t: tf.Tensor, t: tf.Tensor, context: tf.Tensor | None = None, training: bool = False) -> tf.Tensor:
        time_embed = self.time_dense(_sinusoidal_time_embedding(t, self.time_embed_dim))
        pieces = [x_t, time_embed]
        if context is not None:
            pieces.append(context)
        hidden = tf.concat(pieces, axis=-1)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output_dense(hidden)


def denoising_score_matching_loss(
    score_network: Callable,
    schedule: DiffusionSchedule,
    x0: tf.Tensor,
    *,
    context: tf.Tensor | None = None,
    seed: int | None = None,
) -> tf.Tensor:
    """Standard epsilon-prediction DDPM training loss. ``x0``:
    ``[batch, dim]`` real (or simulated) samples from the target."""
    batch = tf.shape(x0)[0]
    gen = tf.random.Generator.from_seed(seed) if seed is not None else tf.random.get_global_generator()
    t = gen.uniform([batch], minval=0, maxval=schedule.num_steps, dtype=tf.int32)
    eps = gen.normal(tf.shape(x0), dtype=x0.dtype)
    sqrt_ab = tf.gather(schedule.sqrt_alpha_bars, t)[:, None]
    sqrt_one_minus_ab = tf.gather(schedule.sqrt_one_minus_alpha_bars, t)[:, None]
    x_t = sqrt_ab * x0 + sqrt_one_minus_ab * eps
    eps_pred = score_network(x_t, t, context, training=True)
    return tf.reduce_mean(tf.reduce_sum(tf.square(eps - eps_pred), axis=-1))


def ancestral_sample(
    score_network: Callable,
    schedule: DiffusionSchedule,
    *,
    num_samples: int,
    dim: int,
    context: tf.Tensor | None = None,
    seed: int,
    dtype=tf.float32,
) -> tf.Tensor:
    """Standard DDPM ancestral reverse sampler, ``x_T ~ N(0, I)`` down
    to ``x_0``. Returns ``[num_samples, dim]``."""
    gen = tf.random.Generator.from_seed(seed)
    x = gen.normal([num_samples, dim], dtype=dtype)
    for step in range(schedule.num_steps - 1, -1, -1):
        t = tf.fill([num_samples], step)
        eps_pred = score_network(x, t, context, training=False)
        alpha_t = schedule.alphas[step]
        alpha_bar_t = schedule.alpha_bars[step]
        beta_t = schedule.betas[step]
        mean = (1.0 / tf.sqrt(alpha_t)) * (
            x - (beta_t / tf.sqrt(1.0 - alpha_bar_t)) * eps_pred
        )
        if step > 0:
            noise = gen.normal(tf.shape(x), dtype=dtype)
            x = mean + tf.sqrt(schedule.posterior_variance[step]) * noise
        else:
            x = mean
    return x
