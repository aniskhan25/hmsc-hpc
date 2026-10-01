"""Cheap, zero-training falsification test for ILRE-v2 (Invariant-Target
Local Neural Ratio Estimation), the tournament runner-up (score 16, see
`docs/neural_zero_variance_control_functionals_proposal_2026-09-30.md`'s
provenance section) -- chosen as a follow-up to the winning proposal's
falsified Tier-0 control variate specifically because it is NOT a local
correction: it evaluates a proposal GLOBALLY via importance weights
against the exact target, rather than nudging an existing chain state
locally (the property shared by all three mechanisms that have now
failed -- exact HMC, mass-matrix preconditioning, and the Stein control
variate).

Per ILRE-v2's own specified cheap first test: no classifier is trained
here. Build a cheap closed-form Gaussian *product* proposal q(Eta,
Lambda | context) = q_Eta(Eta) * q_Lambda(Lambda) by freezing the exact
conditional Gaussians (mean, precision) the classical Gibbs updaters
would draw from, after ~2 alternating micro-draws from a cold start.
Draw K candidates from q, and -- using the exact oracle log-density
directly, no learned approximation at all -- compute self-normalized
importance weights w_k = p_true(x_k)/q(x_k) and report ESS/K. If ESS/K
is negligible, a classifier built on top of q could not possibly help
(a perfect ratio estimator cannot fix a proposal with no overlap), and
the whole mechanism is falsified before any training investment.

**How q's closed-form Gaussian is obtained, without touching the real
classical updaters' sparse/spatial internals.** Both conditionals
(Eta | Lambda, rest) and (Lambda | Eta, rest) are *exactly* Gaussian in
their own argument (the oracle's log-target is exactly quadratic in
each, holding the other fixed) -- so the mean and precision are
recovered directly via automatic differentiation of the already-
validated, unmodified `eta_lambda_exact_conditional_log_target` oracle:
precision = -Hessian (constant, since quadratic), mean =
precision^{-1} @ gradient-at-zero. This reuses exactly the same oracle
every other test in this research line trusts, without re-deriving or
reimplementing any conjugate-Gaussian algebra by hand.

No preregistration, no ledger seeds (seed `98000001`).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from pyhmsc.neural.eta_lambda_hmc import oracle_hmc_target_log_prob_fn, run_oracle_hmc
from pyhmsc.neural.eta_lambda_joint_proposal import flatten_eta_lambda
from pyhmsc.neural.eta_lambda_oracle import eta_lambda_exact_conditional_log_target

SEED = 98000001
N_SITES = 24
N_SPECIES = 12
NF = 2
DTYPE = tf.float64

NU, A1, A2 = 3.0, 2.0, 3.0

N_EVAL_CONTEXTS = 10
K_IMPORTANCE_DRAWS = 5000
GOLD_CHAINS = 4
GOLD_BURNIN = 1000
GOLD_RESULTS = 1000
BASELINE_DRAWS = 2000


def _build_fixture_with_known_truth(rng: np.random.Generator):
    Beta = tf.constant(rng.normal(size=(3, N_SPECIES)), dtype=DTYPE)
    iD = tf.ones([N_SITES, N_SPECIES], dtype=DTYPE)
    X = tf.constant(
        np.column_stack([np.ones(N_SITES), rng.normal(size=N_SITES), rng.normal(size=N_SITES)]),
        dtype=DTYPE,
    )
    iWg_at_alpha = tf.constant(np.stack([np.eye(N_SITES) for _ in range(NF)], axis=0), dtype=DTYPE)
    detWg_at_alpha = tf.zeros([NF], dtype=DTYPE)
    Psi = tf.constant(rng.gamma(NU / 2.0, 1.0 / (NU / 2.0), size=(NF, N_SPECIES)), dtype=DTYPE)
    delta0 = rng.gamma(A1, 1.0, size=(1,))
    delta_rest = rng.gamma(A2, 1.0, size=(NF - 1,))
    Delta = tf.constant(np.concatenate([delta0, delta_rest])[:, None], dtype=DTYPE)
    tau = tf.math.cumprod(tf.reshape(Delta, [-1]))

    Eta_true = tf.constant(rng.normal(size=(N_SITES, NF)), dtype=DTYPE)
    lambda_sd = np.asarray(1.0 / tf.sqrt(Psi * tau[:, None]))
    Lambda_true = tf.constant(rng.normal(size=(NF, N_SPECIES)) * lambda_sd, dtype=DTYPE)

    LFix = tf.matmul(X, Beta)
    random_effect_true = tf.matmul(Eta_true, Lambda_true)
    noise = tf.constant(rng.normal(size=(N_SITES, N_SPECIES)), dtype=DTYPE)
    Z = LFix + random_effect_true + noise

    fixture = dict(
        Beta=Beta, Z=Z, iD=iD, X=X, iWg_at_alpha=iWg_at_alpha,
        detWg_at_alpha=detWg_at_alpha, Psi=Psi, Delta=Delta,
    )
    return fixture, Eta_true, Lambda_true


def _gaussian_params_via_autodiff(log_target_fn, dim: int):
    """Returns (mean [dim], precision [dim,dim]) of the exact Gaussian
    conditional ``log_target_fn`` represents (must be exactly quadratic
    in its single flat argument)."""
    x0 = tf.zeros([dim], dtype=DTYPE)
    with tf.GradientTape() as tape_outer:
        tape_outer.watch(x0)
        with tf.GradientTape() as tape_inner:
            tape_inner.watch(x0)
            logp = log_target_fn(x0)
        grad = tape_inner.gradient(logp, x0)
    hessian = tape_outer.jacobian(grad, x0)
    precision = -hessian
    mean = tf.linalg.solve(precision, grad[:, None])[:, 0]
    return mean, precision


def _gaussian_log_prob(x: tf.Tensor, mean: tf.Tensor, precision: tf.Tensor) -> tf.Tensor:
    """``x``: ``[K, dim]``. Returns ``[K]`` log-densities."""
    dim = tf.cast(tf.shape(mean)[0], DTYPE)
    diff = x - mean[None, :]
    quad = tf.reduce_sum(diff * tf.linalg.matvec(precision, diff), axis=-1)
    sign, logdet = tf.linalg.slogdet(precision)
    return -0.5 * quad + 0.5 * logdet - 0.5 * dim * tf.cast(np.log(2.0 * np.pi), DTYPE)


SEED_TF = tf.random.Generator.from_seed(SEED)


def _build_q_for_context(fixture: dict):
    """~2 alternating exact-conditional micro-draws from a cold start,
    then freeze the resulting Gaussian product as q. Returns
    ((mean_eta, prec_eta), (mean_lambda, prec_lambda))."""
    eta_dim = N_SITES * NF
    lambda_dim = NF * N_SPECIES
    lambda_cur = tf.zeros([NF, N_SPECIES], dtype=DTYPE)

    mean_e, prec_e = _gaussian_params_via_autodiff(
        lambda eta_flat: eta_lambda_exact_conditional_log_target(
            tf.reshape(eta_flat, [1, N_SITES, NF]), lambda_cur[None], **fixture
        )[0],
        eta_dim,
    )
    cov_e = tf.linalg.inv(prec_e)
    eta_draw = mean_e + tf.linalg.matvec(
        tf.linalg.cholesky(cov_e), SEED_TF.normal([eta_dim], dtype=DTYPE)
    )
    eta_cur = tf.reshape(eta_draw, [N_SITES, NF])

    mean_l, prec_l = _gaussian_params_via_autodiff(
        lambda lambda_flat: eta_lambda_exact_conditional_log_target(
            eta_cur[None], tf.reshape(lambda_flat, [1, NF, N_SPECIES]), **fixture
        )[0],
        lambda_dim,
    )
    cov_l = tf.linalg.inv(prec_l)
    lambda_draw = mean_l + tf.linalg.matvec(
        tf.linalg.cholesky(cov_l), SEED_TF.normal([lambda_dim], dtype=DTYPE)
    )
    lambda_cur2 = tf.reshape(lambda_draw, [NF, N_SPECIES])

    # Second alternation: recompute Eta's conditional given the updated Lambda, freeze it as q_Eta.
    mean_e2, prec_e2 = _gaussian_params_via_autodiff(
        lambda eta_flat: eta_lambda_exact_conditional_log_target(
            tf.reshape(eta_flat, [1, N_SITES, NF]), lambda_cur2[None], **fixture
        )[0],
        eta_dim,
    )
    # q_Lambda is frozen as the conditional just used to draw lambda_draw (given eta_cur).
    return (mean_e2, prec_e2), (mean_l, prec_l)


def _association(Lambda: np.ndarray) -> np.ndarray:
    return np.einsum("...hs,...ht->...st", Lambda, Lambda)


def main() -> None:
    rng = np.random.default_rng(SEED)
    eta_dim = N_SITES * NF
    lambda_dim = NF * N_SPECIES
    dim = eta_dim + lambda_dim

    ess_fractions = []
    q_gaps, gold_gaps, baseline_gaps = [], [], []

    for ctx_idx in range(N_EVAL_CONTEXTS):
        fixture, Eta_true, Lambda_true = _build_fixture_with_known_truth(
            np.random.default_rng(SEED + 1000 + ctx_idx)
        )
        (mean_e, prec_e), (mean_l, prec_l) = _build_q_for_context(fixture)
        cov_e = tf.linalg.inv(prec_e)
        cov_l = tf.linalg.inv(prec_l)

        eta_draws = mean_e[None, :] + tf.matmul(
            SEED_TF.normal([K_IMPORTANCE_DRAWS, eta_dim], dtype=DTYPE), tf.linalg.cholesky(cov_e), transpose_b=True
        )
        lambda_draws = mean_l[None, :] + tf.matmul(
            SEED_TF.normal([K_IMPORTANCE_DRAWS, lambda_dim], dtype=DTYPE), tf.linalg.cholesky(cov_l), transpose_b=True
        )
        log_q = _gaussian_log_prob(eta_draws, mean_e, prec_e) + _gaussian_log_prob(lambda_draws, mean_l, prec_l)

        flat_draws = tf.concat([eta_draws, lambda_draws], axis=-1)
        target_log_prob_fn = oracle_hmc_target_log_prob_fn(n_sites=N_SITES, n_species=N_SPECIES, nf=NF, **fixture)
        log_p_true = target_log_prob_fn(flat_draws)

        log_w = log_p_true - log_q
        log_w_shifted = log_w - tf.reduce_max(log_w)
        w = tf.exp(log_w_shifted)
        ess = float((tf.reduce_sum(w) ** 2) / tf.reduce_sum(w ** 2))
        ess_fraction = ess / K_IMPORTANCE_DRAWS
        ess_fractions.append(ess_fraction)

        # Gold-standard HMC reference for the same context.
        init_rng = np.random.default_rng(SEED + 2000 + ctx_idx)
        gold_init = flatten_eta_lambda(
            tf.constant(init_rng.normal(size=(GOLD_CHAINS, N_SITES, NF)), dtype=DTYPE),
            tf.constant(init_rng.normal(size=(GOLD_CHAINS, NF, N_SPECIES)), dtype=DTYPE),
            n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
        )
        gold_samples, gold_accept_raw = run_oracle_hmc(
            target_log_prob_fn, gold_init,
            num_results=GOLD_RESULTS, num_burnin_steps=GOLD_BURNIN,
            num_leapfrog_steps=10, step_size=0.01, target_accept_prob=0.80, seed=SEED + 3000 + ctx_idx,
        )
        gold_accept = float(np.mean(np.asarray(gold_accept_raw)))
        gold_flat = np.asarray(gold_samples).reshape(-1, dim)
        gold_log_prob = target_log_prob_fn(tf.constant(gold_flat, dtype=DTYPE)).numpy()

        baseline_rng = np.random.default_rng(SEED + 4000 + ctx_idx)
        baseline_state = flatten_eta_lambda(
            tf.constant(baseline_rng.normal(size=(BASELINE_DRAWS, N_SITES, NF)), dtype=DTYPE),
            tf.constant(baseline_rng.normal(size=(BASELINE_DRAWS, NF, N_SPECIES)), dtype=DTYPE),
            n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
        )
        baseline_log_prob = target_log_prob_fn(baseline_state).numpy()

        gold_median = float(np.median(gold_log_prob))
        q_gap = float(np.median(log_p_true.numpy())) - gold_median
        baseline_gap = float(np.median(baseline_log_prob)) - gold_median
        q_gaps.append(q_gap)
        gold_gaps.append(0.0)
        baseline_gaps.append(baseline_gap)

        print(f"[{ctx_idx+1}/{N_EVAL_CONTEXTS}] ESS/K={ess_fraction:.4%}  "
              f"q_log_prob_gap_vs_gold={q_gap:+.2f} nats  baseline_gap={baseline_gap:+.2f} nats  "
              f"gold_accept={gold_accept:.3f}", flush=True)

    ess_fractions = np.array(ess_fractions)
    q_gaps, baseline_gaps = np.array(q_gaps), np.array(baseline_gaps)

    print(f"\n=== SUMMARY across {N_EVAL_CONTEXTS} contexts ===")
    print(f"ESS/K: median={np.median(ess_fractions):.4%}  p10={np.percentile(ess_fractions,10):.4%}  "
          f"mean={ess_fractions.mean():.4%}")
    print(f"q log-density gap vs gold-standard: median={np.median(q_gaps):.2f} nats")
    print(f"naive-prior-baseline gap vs gold-standard: median={np.median(baseline_gaps):.2f} nats")

    print("\n=== FALSIFICATION CHECK (ILRE-v2's own bar) ===")
    ess_negligible = np.median(ess_fractions) < 0.001
    q_indistinguishable_from_baseline = abs(np.median(q_gaps) - np.median(baseline_gaps)) < 0.5 * abs(np.median(baseline_gaps))
    print(f"median ESS/K < 0.1%: {ess_negligible}")
    print(f"q indistinguishable from naive baseline (within 50% of baseline's own gap): {q_indistinguishable_from_baseline}")
    if ess_negligible or q_indistinguishable_from_baseline:
        print("FALSIFIED: q has no usable overlap with the true posterior -- no classifier should be built.")
    else:
        print(f"NOT falsified. Median ESS/K = {np.median(ess_fractions):.4%} -- q has real, usable overlap. "
              f"Proceeding to build a classifier-based ratio estimator would be justified.")


if __name__ == "__main__":
    main()
