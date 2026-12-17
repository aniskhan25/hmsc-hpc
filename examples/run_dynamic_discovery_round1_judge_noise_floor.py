"""Synthesis-judge (round 1) independent check of the ROUND'S MEASUREMENT
APPARATUS, not of any one proposal.

Three of round 1's five proposals shipped a provably-inert internal control
arm (an arm that is distributionally identical to its own baseline by
construction), and all three inert arms measured an apparent 1.4-1.7x
"efficiency gain":

    proposal                 inert control arm                  measured
    -----------------------  ---------------------------------  --------
    Shrinkage-Absorbed       C'  (full arithmetic, then g := 1)   1.4988x
    MGP Factor-Slot Swap     B5  (sign flip, log alpha === 0)     1.7099x
    Gamma-Beta ASIS          sham (a = 0, bit-identical draw)     1.3706
                                  (= 102% of the real arm's
                                   log-gain; real arm was 1.3628)

A real gain cannot be distinguished from an inert one unless the null
distribution of the statistic is narrower than the claimed effect. Nobody
in this round measured that null. This script does, three ways:

  CHECK A  Null distribution of the exact Stage-2 statistic used by the
           slot-swap test (median over R replicates of
           min_k ESS(arm B)_k / min_k ESS(arm A)_k), with BOTH arms drawn
           from the same law, at this round's chain lengths and ESS levels.

  CHECK B  False-positive rate of the "|mean_A - mean_B| <= 3 * sqrt(
           mcse_A^2 + mcse_B^2)" correctness gate, as a function of the
           replicate count N and the number of scalars K checked. This is
           the gate that "failed" for Shrinkage-Absorbed (1 violation /
           20 scalars at N=3) and for Gamma-Beta ASIS.

  CHECK C  Independent invariance test of the Shrinkage-Absorbed move's
           exact-Gibbs conditional u ~ Gamma((n+nu*ns)/2, (A_h+nu*S_h)/2),
           written from the judge's own hand-derivation, NOT reusing the
           proposer's verify.py. Settles whether the Gate-1 "correctness
           failure" could have been a real derivation/implementation bug.

Pure numpy + tensorflow_probability (for the same ESS estimator the tests
used). Minutes, no HMSC model, no LUMI.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from scipy import stats

RNG = np.random.default_rng(20261012)


def ess_batch(series: np.ndarray) -> np.ndarray:
    """series: [n_steps, B] -> [B] ESS, same estimator the cheap tests use."""
    return tfp.mcmc.effective_sample_size(tf.constant(series, dtype=tf.float64)).numpy()


def ar1(n_steps: int, n_series: int, rho: float, rng) -> np.ndarray:
    """Stationary AR(1), [n_steps, n_series]. ESS/n -> (1-rho)/(1+rho)."""
    eps = rng.normal(size=(n_steps, n_series)) * np.sqrt(1.0 - rho ** 2)
    out = np.empty((n_steps, n_series))
    out[0] = rng.normal(size=n_series)
    for t in range(1, n_steps):
        out[t] = rho * out[t - 1] + eps[t]
    return out


def rho_for(ess_frac: float) -> float:
    return (1.0 - ess_frac) / (1.0 + ess_frac)


# ---------------------------------------------------------------------
# CHECK A: null distribution of the min-over-functionals ESS ratio
# ---------------------------------------------------------------------
def check_a():
    print("=" * 72)
    print("CHECK A: null distribution of  median_R [ min_k ESS_B / min_k ESS_A ]")
    print("         BOTH arms are the same process. Any deviation from 1.0 is noise.")
    print("=" * 72)
    configs = [
        # label,                     n_steps, K, R, ess_frac
        ("slot-swap Stage 2",            300, 30, 5, 0.03),
        ("slot-swap Stage 2 (ESS/n=.10)", 300, 30, 5, 0.10),
        ("shrinkage Gate 3",             300, 14, 3, 0.05),
        ("whitened Gate 3",              900,  2, 3, 0.13),
        ("Haar T2 (per-scalar, K=1)",    400,  1, 5, 0.05),
    ]
    n_mc = 400
    results = {}
    for label, n_steps, K, R, ess_frac in configs:
        rho = rho_for(ess_frac)
        stats_mc = np.empty(n_mc)
        chunk = 40
        done = 0
        while done < n_mc:
            m = min(chunk, n_mc - done)
            # 2 arms x R replicates x K functionals, all iid from the same law
            batch = ar1(n_steps, m * 2 * R * K, rho, RNG)
            e = ess_batch(batch).reshape(m, 2, R, K)
            mins = e.min(axis=3)                       # [m, 2, R]
            ratio = mins[:, 1, :] / np.maximum(mins[:, 0, :], 1e-12)
            stats_mc[done:done + m] = np.median(ratio, axis=1)
            done += m
        q = np.percentile(stats_mc, [5, 50, 90, 95, 97.5])
        p15 = float(np.mean(stats_mc >= 1.5))
        p20 = float(np.mean(stats_mc >= 2.0))
        p125 = float(np.mean(stats_mc >= 1.25))
        results[label] = dict(q=q.tolist(), p125=p125, p15=p15, p20=p20)
        print(f"\n  {label}:  n={n_steps}, K={K} functionals, R={R} replicates, "
              f"ESS/n={ess_frac:.2f} (ESS~{ess_frac*n_steps:.0f})")
        print(f"    null median={q[1]:.3f}   5th={q[0]:.3f}  90th={q[2]:.3f}  "
              f"95th={q[3]:.3f}  97.5th={q[4]:.3f}")
        print(f"    P(statistic >= 1.25) = {p125:.3f}    "
              f"P(>= 1.50) = {p15:.3f}    P(>= 2.00) = {p20:.3f}")
    return results


# ---------------------------------------------------------------------
# CHECK B: false-positive rate of the 3 x combined-MCSE correctness gate
# ---------------------------------------------------------------------
def check_b():
    print("\n" + "=" * 72)
    print("CHECK B: P(at least one violation) for the gate")
    print("         |mean_A - mean_B| > 3 * sqrt(mcse_A^2 + mcse_B^2)")
    print("         under the NULL (arms identical). K scalars, N replicates each.")
    print("=" * 72)
    n_mc = 200_000
    rows = []
    for N, K, who in [(3, 20, "Shrinkage-Absorbed Gate 1"),
                      (3,  8, "Gamma-Beta ASIS Gate 0"),
                      (5, 33, "slot-swap Stage 1"),
                      (5,  8, "Haar T1"),
                      (10, 20, "(N=10, project standard)"),
                      (20, 20, "(N=20)")]:
        a = RNG.normal(size=(n_mc, K, N))
        b = RNG.normal(size=(n_mc, K, N))
        se = np.sqrt(a.std(axis=2, ddof=1) ** 2 / N + b.std(axis=2, ddof=1) ** 2 / N)
        z = np.abs(a.mean(axis=2) - b.mean(axis=2)) / se
        per_scalar = float(np.mean(z > 3.0))
        any_viol = float(np.mean((z > 3.0).any(axis=1)))
        rows.append((who, N, K, per_scalar, any_viol))
        print(f"  {who:30s}  N={N:2d} K={K:2d}  "
              f"P(one scalar flags)={per_scalar:.4f}   "
              f"P(>=1 flag over K)={any_viol:.3f}")
    print("\n  (A gate that fires on a correct sampler most of the time carries")
    print("   almost no information about correctness, in either direction.)")
    return rows


# ---------------------------------------------------------------------
# CHECK C: judge's own invariance test of the three-way shrinkage move
# ---------------------------------------------------------------------
def check_c():
    print("\n" + "=" * 72)
    print("CHECK C: Shrinkage-Absorbed three-way move -- judge's own derivation.")
    print("  T_c: Eta_h -> c^-1 Eta_h, Lam_h -> c Lam_h, Psi_h -> c^-2 Psi_h.")
    print("  Claim: u = c^-2 ~ Gamma((n_sites + nu*ns)/2, (A_h + nu*S_h)/2).")
    print("  Test: draw EXACTLY from the local target, apply one move, compare.")
    print("=" * 72)
    n_sites, ns, nu, tau_h = 9, 6, 3.0, 2.3
    M = 400_000
    A = RNG.normal(size=(n_sites, n_sites))
    Q = A @ A.T + n_sites * np.eye(n_sites)        # Eta prior precision = iWg[a]
    Qi = np.linalg.inv(Q)
    Lq = np.linalg.cholesky(Qi)

    # exact iid draws from the local target:
    #   Psi_j ~ Gamma(nu/2, rate nu/2); Lam_j | Psi ~ N(0, (Psi_j tau)^-1);
    #   Eta   ~ N(0, Q^-1)
    Psi = RNG.gamma(nu / 2.0, 2.0 / nu, size=(M, ns))
    Lam = RNG.normal(size=(M, ns)) / np.sqrt(Psi * tau_h)
    Eta = RNG.normal(size=(M, n_sites)) @ Lq.T

    def stats4(Eta, Lam, Psi):
        return np.stack([
            np.log(np.sum(Eta ** 2, axis=1)),
            np.log(np.sum(Lam ** 2, axis=1)),
            np.mean(np.log(Psi), axis=1),
            np.einsum("mi,ij,mj->m", Eta, Q, Eta),
        ], axis=1)

    before = stats4(Eta, Lam, Psi)

    m_h = n_sites + nu * ns
    A_h = np.einsum("mi,ij,mj->m", Eta, Q, Eta)
    S_h = Psi.sum(axis=1)
    K_h = A_h + nu * S_h
    u = RNG.gamma(m_h / 2.0, 2.0 / K_h)
    g = np.sqrt(u)[:, None]
    after = stats4(Eta * g, Lam / g, Psi * g ** 2)

    print("  statistic                 before        after         z (combined MCSE)")
    names = ["log||Eta||^2", "log||Lambda||^2", "mean log Psi", "Eta' Q Eta"]
    zs = []
    for k, nm in enumerate(names):
        mb, ma = before[:, k].mean(), after[:, k].mean()
        se = np.sqrt(before[:, k].var(ddof=1) / M + after[:, k].var(ddof=1) / M)
        z = (ma - mb) / se
        zs.append(z)
        print(f"  {nm:24s} {mb:12.6f} {ma:12.6f}   {z:+8.3f}")
    print(f"  max |z| = {np.max(np.abs(zs)):.3f}   "
          f"(exact move => |z| < 3; a wrong shape parameter blows this up)")

    # and the deliberately-wrong variant the angle statement originally implied
    # (dropping the Lambda-prior log-normalizer -> shape off by n_species)
    u_bad = RNG.gamma((m_h - ns) / 2.0, 2.0 / K_h)
    g_bad = np.sqrt(u_bad)[:, None]
    after_bad = stats4(Eta * g_bad, Lam / g_bad, Psi * g_bad ** 2)
    zb = []
    for k in range(4):
        mb, ma = before[:, k].mean(), after_bad[:, k].mean()
        se = np.sqrt(before[:, k].var(ddof=1) / M + after_bad[:, k].var(ddof=1) / M)
        zb.append((ma - mb) / se)
    print(f"  control: shape missing the n_species log-normalizer -> "
          f"max |z| = {np.max(np.abs(zb)):.1f} (so the test HAS power)")
    return float(np.max(np.abs(zs))), float(np.max(np.abs(zb)))


# ---------------------------------------------------------------------
# CHECK D: Haar PX-DA shape, judge's own re-derivation
# ---------------------------------------------------------------------
def check_d():
    print("\n" + "=" * 72)
    print("CHECK D: Haar PX-DA orbit conditional shape D/2 vs (D+1)/2")
    print("=" * 72)
    D, M = 9, 400_000
    x = RNG.normal(size=(M, D))
    S = np.sum(x ** 2, axis=1)
    out = {}
    for label, shape in [("D/2", D / 2.0), ("(D+1)/2", (D + 1) / 2.0)]:
        g2 = RNG.gamma(shape=shape, scale=2.0 / S)
        after = g2 * S
        ks = stats.kstest(after, "chi2", args=(D,))
        out[label] = ks.pvalue
        print(f"  shape={label:8s}  mean={after.mean():.4f} (target {D})  "
              f"var={after.var():.4f} (target {2*D})  KS p={ks.pvalue:.3g}")
    return out


# ---------------------------------------------------------------------
# CHECK E: does the slot-swap test's inert sign-flip control INFLATE the
# ESS of the functional it actually monitored?
#
# The script monitors the upper triangle of G = Lambda @ Lambda.T (nf x nf),
# NOT the pre-registered Omega = Lambda.T @ Lambda (ns x ns). Under the
# null move (flip the signs of rows h and h2 of a uniformly random
# unordered pair), G[a,b] changes sign iff exactly one of a,b is in the
# flipped pair. For nf=3 every OFF-DIAGONAL entry therefore flips with
# probability 2/3 per sweep, giving the sign process lag-1 correlation
# 1*(1/3) + (-1)*(2/3) = -1/3. Multiplying a slow series by a strongly
# anti-correlated sign process WHITENS it, and the ESS estimator reads
# that as near-iid. If the off-diagonals are the slowest-mixing of the
# monitored functionals, the min-over-functionals ESS jumps -- with no
# change whatsoever to the chain's law.
# ---------------------------------------------------------------------
def check_e():
    print("\n" + "=" * 72)
    print("CHECK E: slot-swap null control -- artifact of a non-invariant functional?")
    print("=" * 72)
    nf, ns = 3, 8
    iu = np.triu_indices(nf)
    off = [k for k, (a, b) in enumerate(zip(*iu)) if a != b]
    print(f"  monitored G=Lambda@Lambda.T upper triangle has {len(iu[0])} entries, "
          f"{len(off)} of them off-diagonal")

    # 1. invariance of the two candidate functionals under both moves
    Lam = RNG.normal(size=(nf, ns))
    Lsw = Lam.copy(); Lsw[[0, 1], :] = Lsw[[1, 0], :]
    Lsf = Lam.copy(); Lsf[0] *= -1; Lsf[1] *= -1
    G = lambda L: (L @ L.T)[iu]
    Om = lambda L: L.T @ L
    print(f"    script's   G  : max|change| under SWAP = {np.max(np.abs(G(Lam)-G(Lsw))):.3e}"
          f"   under NULL sign-flip = {np.max(np.abs(G(Lam)-G(Lsf))):.3e}")
    print(f"    pre-reg'd Omega: max|change| under SWAP = {np.max(np.abs(Om(Lam)-Om(Lsw))):.3e}"
          f"   under NULL sign-flip = {np.max(np.abs(Om(Lam)-Om(Lsf))):.3e}")

    # 2. the ESS inflation, measured
    n_steps, n_series = 300, 2000
    for ess_frac in (0.03, 0.10):
        rho = rho_for(ess_frac)
        x = ar1(n_steps, n_series, rho, RNG)
        flip = RNG.random(size=(n_steps, n_series)) < (2.0 / 3.0)
        sign = np.cumprod(np.where(flip, -1.0, 1.0), axis=0)
        e_plain = ess_batch(x)
        e_flip = ess_batch(x * sign)
        print(f"    ESS/n={ess_frac:.2f}: plain median ESS={np.median(e_plain):7.2f}   "
              f"after inert sign-flip={np.median(e_flip):7.2f}   "
              f"inflation x{np.median(e_flip)/np.median(e_plain):.1f}")

    # 3. end-to-end: the min-over-30 statistic when the 3 off-diagonals are
    #    the slowest functionals and only they are sign-flipped
    n_mc, R, K_slow, K_fast = 300, 5, 3, 27
    stats_mc = np.empty(n_mc)
    done = 0
    while done < n_mc:
        m = min(30, n_mc - done)
        slow_a = ar1(n_steps, m * R * K_slow, rho_for(0.03), RNG)
        slow_b = ar1(n_steps, m * R * K_slow, rho_for(0.03), RNG)
        fast_a = ar1(n_steps, m * R * K_fast, rho_for(0.12), RNG)
        fast_b = ar1(n_steps, m * R * K_fast, rho_for(0.12), RNG)
        fl = RNG.random(size=(n_steps, m * R * K_slow)) < (2.0 / 3.0)
        sg = np.cumprod(np.where(fl, -1.0, 1.0), axis=0)
        ea = np.concatenate([ess_batch(slow_a).reshape(m, R, K_slow),
                             ess_batch(fast_a).reshape(m, R, K_fast)], axis=2).min(axis=2)
        eb = np.concatenate([ess_batch(slow_b * sg).reshape(m, R, K_slow),
                             ess_batch(fast_b).reshape(m, R, K_fast)], axis=2).min(axis=2)
        stats_mc[done:done + m] = np.median(eb / np.maximum(ea, 1e-12), axis=1)
        done += m
    print(f"\n    INERT-ARM statistic (null move only sign-flips the 3 slowest of 30):")
    print(f"      median = {np.median(stats_mc):.3f}   "
          f"5th-95th = [{np.percentile(stats_mc,5):.3f}, {np.percentile(stats_mc,95):.3f}]")
    print(f"      slot-swap test measured 1.710 for exactly this inert arm.")
    return float(np.median(stats_mc))


# ---------------------------------------------------------------------
# CHECK F: the OTHER correctness gate shape used this round -- a band on
# the ratio of the two arms' posterior SDs. Gamma-Beta ASIS's Gate 0
# required sd_ratio in [0.90, 1.10] for each monitored scalar. The
# posterior SD is itself estimated from an autocorrelated chain, so its
# own relative standard error is ~1/sqrt(2*ESS) per replicate. If that
# exceeds the band's half-width, the gate fires on a correct sampler --
# and indeed ASIS's provably-no-op a=0 SHAM arm also "violated" it.
# ---------------------------------------------------------------------
def check_f():
    print("\n" + "=" * 72)
    print("CHECK F: P(violation) for a posterior-SD-ratio band under the NULL")
    print("=" * 72)
    n_steps, n_mc = 600, 4000
    for ess_frac, K, band in [(0.025, 6, 0.10), (0.05, 6, 0.10), (0.10, 6, 0.10),
                              (0.05, 6, 0.25)]:
        rho = rho_for(ess_frac)
        R = 5
        ratios = np.empty((n_mc, K))
        done = 0
        while done < n_mc:
            m = min(200, n_mc - done)
            a = ar1(n_steps, m * K * R, rho, RNG).reshape(n_steps, m, K, R)
            b = ar1(n_steps, m * K * R, rho, RNG).reshape(n_steps, m, K, R)
            ratios[done:done + m] = (b.std(axis=0).mean(axis=2)
                                     / a.std(axis=0).mean(axis=2))
            done += m
        per = float(np.mean(np.abs(ratios - 1.0) > band))
        anyv = float(np.mean((np.abs(ratios - 1.0) > band).any(axis=1)))
        print(f"  ESS/n={ess_frac:.3f} (ESS~{ess_frac*n_steps:.0f}), N={R} reps, "
              f"K={K} scalars, band +-{band:.0%}:")
        print(f"      P(one scalar violates)={per:.3f}   P(>=1 violation)={anyv:.3f}")
    print("\n  ASIS Gate 0 used band +-10% at N=5 over 6 Gamma checks; both its")
    print("  real arm AND its provably-no-op a=0 sham violated it.")
    return None


if __name__ == "__main__":
    import sys
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    if only in ("all", "a"):
        a = check_a()
    if only in ("all", "b"):
        b = check_b()
    if only in ("all", "c"):
        c = check_c()
    if only in ("all", "d"):
        d = check_d()
    if only in ("all", "e"):
        e = check_e()
    if only in ("all", "f"):
        f_ = check_f()
    print("\n" + "=" * 72)
    print("JUDGE SUMMARY")
    print("=" * 72)
    print("  A: if P(null statistic >= 1.5) is large, every 1.2-2.1x efficiency")
    print("     number this round produced is inside its own noise floor.")
    print("  B: if P(>=1 flag) is large, a 'correctness failure' at N=3-5 is")
    print("     uninformative and must not be reported as a derivation bug.")
    print("  C: settles the Shrinkage move's math independently of its tester.")
    print("  D: settles the Haar shape independently of its proposer.")
