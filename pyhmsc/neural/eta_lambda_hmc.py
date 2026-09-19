"""Exact-gradient Hamiltonian Monte Carlo for HMSC's ``(Eta, Lambda)``
random-effect block, per
``docs/neural_hmsc_eta_lambda_hmc_v0_1_preregistration_2026-09-19.md``.

Wraps the already-validated, unmodified exact conditional oracle
(``pyhmsc.neural.eta_lambda_oracle.eta_lambda_exact_conditional_log_target``)
as a ``tfp.mcmc.HamiltonianMonteCarlo`` target. No trained component of
any kind -- the gradient TFP's kernel uses is the real gradient of this
exact target, via automatic differentiation, not a learned
approximation.

Two entry points, matching this protocol's staged plan:

- :func:`oracle_hmc_target_log_prob_fn` -- builds a flat
  ``target_log_prob_fn`` closure around the oracle, for direct use with
  any TFP MCMC kernel.
- :func:`run_oracle_hmc` -- a standalone driver (``tfp.mcmc.sample_chain``,
  ``DualAveragingStepSizeAdaptation``), for Milestone-1a-equivalent
  validation and small-scale calibration against a *fixed* conditioning
  point (``Beta``/``Z``/``iD``/``X``/``iWg_at_alpha``/``detWg_at_alpha``/
  ``Psi``/``Delta`` held constant for the whole run) -- mirrors
  ``pyhmsc.neural.flow_transport.run_transport_hmc``'s standalone-kernel
  style. Live-sweep integration into the augmented Gibbs sampler (one
  HMC step per sweep, step-size state warm-started across sweeps,
  following ``hmsc.updaters.updateHMC``'s pattern) is a later stage, not
  implemented in this module.
"""

from __future__ import annotations

from typing import Callable

import tensorflow as tf
import tensorflow_probability as tfp

from pyhmsc.neural.eta_lambda_joint_proposal import (
    eta_lambda_dim,
    flatten_eta_lambda,
    unflatten_eta_lambda,
)
from pyhmsc.neural.eta_lambda_oracle import eta_lambda_exact_conditional_log_target


def oracle_hmc_target_log_prob_fn(
    *,
    n_sites: int,
    n_species: int,
    nf: int,
    Beta: tf.Tensor,
    Z: tf.Tensor,
    iD: tf.Tensor,
    X: tf.Tensor,
    iWg_at_alpha: tf.Tensor,
    detWg_at_alpha: tf.Tensor,
    Psi: tf.Tensor,
    Delta: tf.Tensor,
) -> Callable[[tf.Tensor], tf.Tensor]:
    """Returns ``target_log_prob_fn(flat_state) -> [n_chains]`` closing
    over a *fixed* conditioning point (one sweep's ``Beta``/``Z``/...),
    for TFP's flat-state MCMC kernels. ``flat_state``:
    ``[n_chains, eta_lambda_dim(n_sites, n_species, nf)]``, using the
    same flatten convention as the closed independence-M-H protocol's
    ``flatten_eta_lambda``/``unflatten_eta_lambda`` (reused unchanged --
    pure bookkeeping, not specific to that protocol's M-H mechanism)."""

    def target_log_prob_fn(flat_state: tf.Tensor) -> tf.Tensor:
        Eta, Lambda = unflatten_eta_lambda(
            flat_state, n_sites=n_sites, n_species=n_species, nf=nf
        )
        return eta_lambda_exact_conditional_log_target(
            Eta, Lambda,
            Beta=Beta, Z=Z, iD=iD, X=X,
            iWg_at_alpha=iWg_at_alpha, detWg_at_alpha=detWg_at_alpha,
            Psi=Psi, Delta=Delta,
        )

    return target_log_prob_fn


def run_oracle_hmc(
    target_log_prob_fn: Callable[[tf.Tensor], tf.Tensor],
    initial_state: tf.Tensor,
    *,
    num_results: int,
    num_burnin_steps: int,
    num_leapfrog_steps: int,
    step_size: float,
    target_accept_prob: float = 0.80,
    seed: int,
):
    """Runs Metropolis-corrected HMC against ``target_log_prob_fn`` from
    a fixed conditioning point, via ``tfp.mcmc.sample_chain`` with
    ``DualAveragingStepSizeAdaptation`` (adapts during the first 80% of
    ``num_burnin_steps`` only, matching
    ``pyhmsc.neural.flow_transport.run_transport_hmc``'s own frozen
    settings -- the same reuse-don't-reimplement convention that module
    documents: correctness of the Metropolis step itself is not new code
    here). ``initial_state``: ``[n_chains, dim]``. Returns
    ``(samples [num_results, n_chains, dim], acceptance [num_results, n_chains])``.
    """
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
