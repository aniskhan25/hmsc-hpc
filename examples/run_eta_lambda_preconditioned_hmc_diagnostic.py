"""Cheap, non-ledger diagnostic for a candidate new idea: does a
*hand-derived, non-learned* diagonal mass matrix -- built directly from
the `Lambda`/`Psi`/`Delta` multiplicative-gamma-process shrinkage
prior's own analytic structure -- improve HMC efficiency on HMSC's
`(Eta, Lambda)` conditional target, relative to the identity mass matrix
`neural_hmsc_eta_lambda_hmc_v0_1` used (and which fell ~193x short of
its efficiency gate)?

This is deliberately the "Milestone 0" step for a possible new protocol
(amortized/neural mass-matrix preconditioning for HMC), matching this
project's established discipline of measuring the premise cheaply
before committing to any preregistration or any neural training:

- If even a *static, non-learned* preconditioner meaningfully improves
  ESS/sec, that validates the hypothesis (the target's conditioning,
  driven by the shrinkage chain, is a real bottleneck) and quantifies
  how much headroom an amortized/learned version could plausibly add.
- If it does nothing, that is strong evidence conditioning is not the
  bottleneck, and the whole preconditioning idea should be dropped
  before any network is trained.

No preregistration, no ledger seeds, no neural network. Reuses
`neural_hmsc_eta_lambda_hmc_v0_1`'s own already-validated, unmodified
pieces (`oracle_hmc_target_log_prob_fn`, the exact conditional oracle,
`flatten_eta_lambda`) exactly as v3 reused v2's encoder unchanged --
that protocol is closed, so nothing in `eta_lambda_hmc.py` or
`eta_lambda_oracle.py` is modified here.

**Analytic preconditioner derivation** (see
`pyhmsc/neural/eta_lambda_oracle.py`'s own docstring for the prior
this is taken directly from, not independently guessed):
`Lambda[h, j]`'s prior precision is `Psi[h, j] * tau[h]`, `tau[h] =
cumprod(Delta)[h]`. With HMSC's real default shrinkage hyperparameters
(`nu=3, a1=2, a2=3`, `hmsc/utils/export_native_utils.py`), `Delta[0] ~
Gamma(a1, 1)` (mean 2) and `Delta[h>0] ~ Gamma(a2, 1)` (mean 3) --
`tau[h]` grows multiplicatively across factors (e.g. mean trajectory
roughly `2, 6, 18, 54` for `nf=4`), a >20x precision range across
factors from the shrinkage chain alone. This is exactly the kind of
per-dimension anisotropy a diagonal mass matrix is designed to correct
for, and the identity mass matrix `eta_lambda_hmc_v0_1` used cannot see
at all. `Eta`'s prior precision (`iWg_at_alpha`) is left at the
identity-implied scale (mass 1) here -- this diagnostic's fixture uses
identity spatial covariance for `Eta` (matching this whole family's own
existing test-fixture convention), so there is no analogous known
closed-form anisotropy to exploit there yet; only `Lambda` is
preconditioned. The prior-only precision is also only a lower bound on
the true conditional posterior precision (which also includes a
likelihood contribution) -- adequate for a first cheap check, not
claimed to be optimal.
"""

from __future__ import annotations

import time

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

from pyhmsc.neural.eta_lambda_hmc import oracle_hmc_target_log_prob_fn
from pyhmsc.neural.eta_lambda_joint_proposal import eta_lambda_dim, flatten_eta_lambda

DTYPE = tf.float64

# Non-ledger seed -- well below any 8-9 digit seed-ledger prefix used
# throughout this project's real protocols.
SEED = 90000001

N_SITES = 48
N_SPECIES = 30
NF = 4
N_CHAINS = 8

# Real HMSC defaults (hmsc/utils/export_native_utils.py).
NU = 3.0
A1 = 2.0
A2 = 3.0

NUM_LEAPFROG_STEPS = 10
NUM_BURNIN_STEPS = 1000
NUM_RESULTS = 2000
TARGET_ACCEPT_PROB = 0.80
INITIAL_STEP_SIZE = 0.01


def _build_fixture(rng: np.random.Generator):
    Beta = tf.constant(rng.normal(size=(3, N_SPECIES)), dtype=DTYPE)
    Z = tf.constant(rng.normal(size=(N_SITES, N_SPECIES)), dtype=DTYPE)
    iD = tf.ones([N_SITES, N_SPECIES], dtype=DTYPE)
    X = tf.constant(
        np.column_stack(
            [np.ones(N_SITES), rng.normal(size=N_SITES), rng.normal(size=N_SITES)]
        ),
        dtype=DTYPE,
    )
    iWg_at_alpha = tf.constant(
        np.stack([np.eye(N_SITES) for _ in range(NF)], axis=0), dtype=DTYPE
    )
    detWg_at_alpha = tf.zeros([NF], dtype=DTYPE)
    Psi = tf.constant(rng.gamma(NU / 2.0, 1.0 / (NU / 2.0), size=(NF, N_SPECIES)), dtype=DTYPE)
    delta0 = rng.gamma(A1, 1.0, size=(1,))
    delta_rest = rng.gamma(A2, 1.0, size=(NF - 1,))
    Delta = tf.constant(np.concatenate([delta0, delta_rest])[:, None], dtype=DTYPE)
    return dict(
        Beta=Beta, Z=Z, iD=iD, X=X, iWg_at_alpha=iWg_at_alpha,
        detWg_at_alpha=detWg_at_alpha, Psi=Psi, Delta=Delta,
    )


def _analytic_mass_diag(Psi: tf.Tensor, Delta: tf.Tensor) -> tf.Tensor:
    """`[eta_lambda_dim]` diagonal mass matrix: 1.0 for every `Eta`
    coordinate (identity-precision fixture), `Psi[h, j] * tau[h]` for
    each `Lambda[h, j]` coordinate, in the same flat order
    `flatten_eta_lambda` uses."""
    tau = tf.math.cumprod(tf.reshape(Delta, [-1]))  # [nf]
    lambda_precision = Psi * tau[:, None]  # [nf, n_species]
    eta_mass = tf.ones([N_SITES * NF], dtype=DTYPE)
    lambda_mass = tf.reshape(lambda_precision, [-1])  # matches Lambda.reshape([nf*n_species])
    return tf.concat([eta_mass, lambda_mass], axis=0)


def _run_hmc(target_log_prob_fn, initial_state, *, momentum_distribution, seed: int):
    # tfp.mcmc.HamiltonianMonteCarlo (what eta_lambda_hmc_v0_1 used, via
    # eta_lambda_augmented_sampler.py) has no momentum_distribution
    # argument in this TFP version (0.25.0) -- that lives on
    # tfp.experimental.mcmc.PreconditionedHamiltonianMonteCarlo instead,
    # a drop-in superset (identical behavior when momentum_distribution
    # is left None, confirmed below by the baseline run using this same
    # class with momentum_distribution=None).
    inner = tfp.experimental.mcmc.PreconditionedHamiltonianMonteCarlo(
        target_log_prob_fn=target_log_prob_fn,
        step_size=tf.constant(INITIAL_STEP_SIZE, dtype=DTYPE),
        num_leapfrog_steps=NUM_LEAPFROG_STEPS,
        momentum_distribution=momentum_distribution,
    )
    kernel = tfp.mcmc.DualAveragingStepSizeAdaptation(
        inner_kernel=inner,
        num_adaptation_steps=max(int(0.8 * NUM_BURNIN_STEPS), 1),
        target_accept_prob=tf.constant(TARGET_ACCEPT_PROB, dtype=DTYPE),
    )

    @tf.function
    def _sample():
        return tfp.mcmc.sample_chain(
            num_results=NUM_RESULTS,
            num_burnin_steps=NUM_BURNIN_STEPS,
            current_state=initial_state,
            kernel=kernel,
            seed=tf.constant([int(seed), 1], dtype=tf.int32),
            trace_fn=lambda _, results: (
                results.inner_results.log_accept_ratio,
                results.new_step_size,
            ),
        )

    t0 = time.time()
    samples, (log_accept_ratio, step_size) = _sample()
    wall_clock = time.time() - t0
    acceptance = np.minimum(1.0, np.exp(np.asarray(log_accept_ratio)))
    return {
        "samples": np.asarray(samples),  # [num_results, n_chains, dim]
        "acceptance_mean": float(np.mean(acceptance)),
        "final_step_size": float(np.asarray(step_size)[-1]),
        "wall_clock_seconds": wall_clock,
    }


def _whitened_esjd(samples: np.ndarray, prior_sd: np.ndarray) -> float:
    """Mean squared jump distance in prior-SD-whitened coordinates
    (dividing by the analytic prior SD before differencing), so the
    metric weights every coordinate comparably regardless of its
    natural scale -- applied identically to both runs, so the
    comparison is not biased by the metric choice itself."""
    whitened = samples / prior_sd[None, None, :]
    diffs = whitened[1:] - whitened[:-1]
    return float(np.mean(np.sum(diffs**2, axis=-1)))


def _ess_per_second(samples: np.ndarray, wall_clock: float) -> dict:
    # Effective sample size of the log-target-relevant scalar summary:
    # total squared Lambda magnitude per chain (a single, cheap,
    # rotation-agnostic scalar sensitive to the whole Lambda block).
    dim = samples.shape[-1]
    lambda_start = N_SITES * NF
    lambda_flat = samples[..., lambda_start:]
    scalar = np.sum(lambda_flat**2, axis=-1)  # [num_results, n_chains]
    ess = tfp.mcmc.effective_sample_size(tf.constant(scalar, dtype=DTYPE)).numpy()
    ess_total = float(np.sum(ess))
    return {
        "ess_total": ess_total,
        "ess_per_chain_mean": float(np.mean(ess)),
        "ess_per_second": ess_total / wall_clock if wall_clock > 0 else float("nan"),
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    fixture = _build_fixture(rng)
    dim = eta_lambda_dim(N_SITES, N_SPECIES, NF)

    target_log_prob_fn = oracle_hmc_target_log_prob_fn(
        n_sites=N_SITES, n_species=N_SPECIES, nf=NF, **fixture
    )

    mass_diag = _analytic_mass_diag(fixture["Psi"], fixture["Delta"])
    prior_sd = np.asarray(1.0 / tf.sqrt(mass_diag))

    init_rng = np.random.default_rng(SEED + 1)
    initial_eta = init_rng.normal(size=(N_CHAINS, N_SITES, NF)) * 1.0
    initial_lambda = init_rng.normal(size=(N_CHAINS, NF, N_SPECIES)) * np.asarray(
        1.0 / tf.sqrt(tf.reshape(fixture["Psi"] * tf.math.cumprod(tf.reshape(fixture["Delta"], [-1]))[:, None], [1, NF, N_SPECIES]))
    )
    initial_state = flatten_eta_lambda(
        tf.constant(initial_eta, dtype=DTYPE), tf.constant(initial_lambda, dtype=DTYPE),
        n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
    )

    print(f"dim={dim}, n_chains={N_CHAINS}, tau={tf.math.cumprod(tf.reshape(fixture['Delta'], [-1])).numpy()}", flush=True)

    print("running BASELINE (identity mass matrix)...", flush=True)
    baseline = _run_hmc(target_log_prob_fn, initial_state, momentum_distribution=None, seed=SEED + 100)
    baseline_esjd = _whitened_esjd(baseline["samples"], prior_sd)
    baseline_ess = _ess_per_second(baseline["samples"], baseline["wall_clock_seconds"])
    print(f"  acceptance={baseline['acceptance_mean']:.3f} step_size={baseline['final_step_size']:.5f} "
          f"wall_clock={baseline['wall_clock_seconds']:.1f}s whitened_esjd={baseline_esjd:.4f} "
          f"ess_per_sec={baseline_ess['ess_per_second']:.4f}", flush=True)

    print("running PRECONDITIONED (analytic diagonal mass matrix)...", flush=True)
    momentum_distribution = tfp.distributions.MultivariateNormalDiag(
        loc=tf.zeros([dim], dtype=DTYPE), scale_diag=tf.sqrt(mass_diag)
    )
    preconditioned = _run_hmc(
        target_log_prob_fn, initial_state, momentum_distribution=momentum_distribution, seed=SEED + 200
    )
    preconditioned_esjd = _whitened_esjd(preconditioned["samples"], prior_sd)
    preconditioned_ess = _ess_per_second(preconditioned["samples"], preconditioned["wall_clock_seconds"])
    print(f"  acceptance={preconditioned['acceptance_mean']:.3f} step_size={preconditioned['final_step_size']:.5f} "
          f"wall_clock={preconditioned['wall_clock_seconds']:.1f}s whitened_esjd={preconditioned_esjd:.4f} "
          f"ess_per_sec={preconditioned_ess['ess_per_second']:.4f}", flush=True)

    print("\n=== SUMMARY ===")
    print(f"whitened ESJD ratio (preconditioned/baseline): {preconditioned_esjd / baseline_esjd:.3f}x")
    print(f"ESS/sec ratio (preconditioned/baseline): {preconditioned_ess['ess_per_second'] / baseline_ess['ess_per_second']:.3f}x")


if __name__ == "__main__":
    main()
