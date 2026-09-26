"""Standard-ELBO training for the v2 orbit posterior architecture, per the
go/no-go review for a generative-neural-hmsc successor
(`docs/generative_neural_hmsc_branch_closure_audit_2026-08-01.md`'s "Next
Decision, Not Yet Authorized" section).

Per that audit's condition 2 ("avoid the numerically brittle all-state
orbit-IWAE/refinement path"), this module does **not** use
`joint_orbit_iwelbo_by_batch`, `importance_weighted_orbit_loss`,
`refine_joint_orbit_posterior`, or `train_generative_iid_orbit_model` from
`pyhmsc.neural.generative_iid_v2` -- v2's own semi-amortized refinement
machinery is exactly what could not be shown to train end to end on the
real mixed-shape corpus (terminal `non-finite v2 gradient`, LUMI job
`20521366`). Per condition 1, it *does* reuse v2's identifiable
representation unchanged: `GenerativeIidOrbitPosteriorModel` called with
`refine=False` returns the single-pass amortized `JointOrbitPosterior`
directly from the encoder (Student-t global block + O(2)-orbit-averaged
latent block) -- the part of v2 that passed its own isolated dense/orbit
density-parity tests -- with no recursive refinement loop at all.

Training objective is a plain multi-sample-averaged ELBO (reparameterized
Monte Carlo, no importance-weighting/`logsumexp`, no accept/reject, no
adaptive step size): for `k` samples drawn from the amortized posterior,
`loss = -mean_k(log_joint(sample_k) - log_q(sample_k))`, using
`generative_iid_v2_log_joint` (v2's own already-validated, unchanged
exposure of the exact model log-joint) and `JointOrbitPosterior`'s own
`sample`/`log_prob` methods. This is the most standard, least mechanically
novel variational training objective available, chosen deliberately to
minimize any resemblance to the brittle path condition 2 requires avoiding.

Neither `generative_iid_v2.py` nor `generative_iid.py` is modified --
per the closure audit ("do not modify either qualified neural baseline in
place"), this is a new module that imports and reuses their unchanged
public/internal surface.

**A real finding from the go/no-go review's own stress testing, not a
speculative safeguard.** Plain ELBO training (no refinement, no
importance weighting) still went non-finite by step 4 of 10 on a real
mixed-shape stress batch, at a normal learning rate. Diagnosis (traced
via `log_joint`/`log_q` decomposition across steps): `probit_log_likelihood`
already clips its own probabilities to `[1e-6, 1-1e-6]`, bounding its
contribution -- the blowup was entirely in `generative_log_prior`.
Clipping the raw sampled state's *magnitude* uniformly did not fix it
(catastrophic `log_joint` recurred even when the largest sampled
coordinate was a modest ~35-38). Clipping only `log_tau` -- the global
shrinkage hyperparameter that sets `Lambda`'s *conditional* prior scale
(`tau = exp(log_tau)`) -- to `[-2, 2]` (chosen to contain the
simulator's own true stratified range, `log(0.15)~=-1.9` to
`log(1.30)~=0.26`, with margin, not an arbitrary bound) resolved it
completely: 20/20 steps finite at the *original* learning rate and
clipnorm, with loss trending down (~76900 -> ~29200) rather than
swinging across orders of magnitude. An untrained encoder can sample
`log_tau` values as extreme as -23 to +46 before any clipping; at those
extremes `tau` is near-zero, making *any* nonzero sampled `Lambda`
entry catastrophically improbable under its own conditional prior --
a textbook hierarchical-model degeneracy, not a flaw in the orbit
density itself. Both `log_joint` and `log_q` are evaluated at the same
clipped sample (not just `log_joint`) to keep this a valid ELBO of a
(negligibly) soft-truncated `log_tau` support, rather than a biased
mismatch between the two terms.

**A second, more serious finding, from Fixed Validation's own pre-check
(not the go/no-go review) -- the `log_tau` sample clip above resolved
the numerical crash but left a real statistical gap.** After a full
`200`-epoch production run (LUMI job `22356758`, zero non-finite values
throughout), the trained posterior was degenerate: sampled `alpha`
ranged `-408` to `+1209` (true value `~-0.96`) and sampled `log_tau`
ranged `-294` to `+400` (true value `~-1.17`) for one inspected context
-- essentially uninformative noise, not a calibrated posterior. `alpha`
was never sample-clipped, yet shows the identical pathology, so this is
not specific to `log_tau`. Mechanism: `tf.clip_by_value` has *exactly
zero* gradient once a sampled value is reliably inside the clipped
region, so once the encoder's raw scale output is large enough that
essentially all samples land past the clip boundary, the loss stops
penalizing *further* growth of that raw output at all -- the sample
clip fixed the crash but silently removed the only gradient pressure
keeping posterior width bounded, letting the encoder's scale-output
heads drift unchecked over `200` epochs.

**The fix**: bound the encoder's output scale directly, with a *soft*
cap (`LOG_SCALE_CAP * tanh(x / LOG_SCALE_CAP)`) rather than a hard clip
-- `tanh`'s gradient is never exactly zero, so the loss retains a
(shrinking, not vanishing) gradient signal against runaway width at
every scale, unlike `tf.clip_by_value`. Applied to both the global
Student-t block's and the latent orbit block's `log_diagonal_scale`
(via `JointOrbitPosterior.with_parameters`, not by modifying
`generative_iid_v2.py`) before sampling. `LOG_SCALE_CAP = 3.0` bounds
the implied posterior SD to at most `~20` -- generous relative to the
simulator's own prior scales (mostly `0.35`-`0.85`), comfortably above
any well-calibrated posterior's real width, but far below the observed
pathological drift (SD `60`-`100`+).
"""

from __future__ import annotations

from typing import Any

import tensorflow as tf

from pyhmsc.neural.generative_iid_v2 import (
    GenerativeIidOrbitPosteriorModel,
    generative_iid_v2_log_joint,
)

# See module docstring: bounds log_tau's *sampled* range to contain the
# simulator's own true stratified tau range (~0.15-1.30) with margin,
# preventing the near-zero-tau degeneracy that otherwise destabilizes
# training regardless of refinement.
LOG_TAU_CLIP = 2.0

# See module docstring's second finding: soft-bounds the encoder's own
# output scale (not just the sampled value) so gradient signal against
# runaway posterior width is never fully lost.
LOG_SCALE_CAP = 3.0


def _soft_cap(value: tf.Tensor, max_value: float) -> tf.Tensor:
    """Smoothly bounds ``value`` to ``(-max_value, max_value)``, with
    nonzero gradient everywhere (unlike ``tf.clip_by_value``)."""
    return max_value * tf.tanh(value / max_value)


def standard_elbo_loss(
    model: GenerativeIidOrbitPosteriorModel,
    inputs: dict[str, Any],
    *,
    mc_samples: int = 4,
    seed: int | None = None,
    training: bool = True,
    log_tau_clip: float = LOG_TAU_CLIP,
    log_scale_cap: float = LOG_SCALE_CAP,
) -> tuple[tf.Tensor, dict[str, tf.Tensor]]:
    """Plain multi-sample ELBO, no importance weighting or refinement.

    Returns ``(loss, metrics)`` where ``loss`` is the negative mean ELBO
    (scalar, ready for ``tape.gradient``) and ``metrics`` reports the
    mean ELBO/log-joint/log-q for diagnostics. ``log_tau_clip`` bounds
    the sampled ``log_tau`` coordinate to ``[-log_tau_clip,
    log_tau_clip]`` before scoring (see module docstring for why);
    pass ``0`` or ``None`` to disable and reproduce the unstable
    behavior directly for comparison. ``log_scale_cap`` soft-bounds the
    encoder's own global/latent ``log_diagonal_scale`` outputs before
    sampling (see module docstring's second finding); pass ``0`` or
    ``None`` to disable and reproduce the degenerate-posterior behavior
    directly for comparison.
    """
    if mc_samples <= 0:
        raise ValueError("mc_samples must be positive")
    posterior = model(inputs, training=training, refine=False)
    if log_scale_cap:
        posterior = posterior.with_parameters(
            global_log_diagonal_scale=_soft_cap(
                posterior.global_posterior.log_diagonal_scale, log_scale_cap
            ),
            latent_log_diagonal_scale=_soft_cap(
                posterior.latent_log_diagonal_scale, log_scale_cap
            ),
        )
    samples = posterior.sample(mc_samples, seed=seed)
    if log_tau_clip:
        log_tau = tf.clip_by_value(samples[..., -1:], -log_tau_clip, log_tau_clip)
        samples = tf.concat([samples[..., :-1], log_tau], axis=-1)
    log_joint = generative_iid_v2_log_joint(
        samples,
        inputs,
        layout=posterior.layout,
        site_mask=posterior.site_mask,
        species_mask=posterior.species_mask,
    )
    log_q = posterior.log_prob(samples)
    elbo = log_joint - log_q
    loss = -tf.reduce_mean(elbo)
    return loss, {
        "elbo": tf.reduce_mean(elbo),
        "log_joint": tf.reduce_mean(log_joint),
        "log_q": tf.reduce_mean(log_q),
    }


def train_step(
    model: GenerativeIidOrbitPosteriorModel,
    optimizer: tf.keras.optimizers.Optimizer,
    inputs: dict[str, Any],
    *,
    mc_samples: int = 4,
    seed: int | None = None,
) -> tuple[tf.Tensor, dict[str, tf.Tensor], list[tf.Tensor]]:
    """One eager gradient step. Returns ``(loss, metrics, grads)`` -- grads
    are returned (not just applied) so callers can directly check
    finiteness, matching the go/no-go review's stress-fixture purpose."""
    with tf.GradientTape() as tape:
        loss, metrics = standard_elbo_loss(model, inputs, mc_samples=mc_samples, seed=seed)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss, metrics, grads
