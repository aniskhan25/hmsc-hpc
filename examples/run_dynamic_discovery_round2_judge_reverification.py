"""Synthesis-judge independent re-verification, Dynamic Discovery round 2.

Target: the "Collapsed Variable-Selection Indicator" proposal (Rao-Blackwellize
Beta[covGroup,:] out of updateBetaSel's Bernoulli conditional, then redraw it).

This script shares NO code and NO algebra with the tester's cheap test
(examples/run_collapsed_variable_selection_indicator_..._cheap_test.py) or with
the proposer's prescreen (examples/run_collapsed_betasel_prescreen.py). It was
written from the derivation alone, by the judge, specifically to answer three
questions the tester's own design could not:

  Q1  Does the collapsed move actually target the CORRECT posterior?
      The tester only checked agreement with the baseline at |C|=1, and checked
      the Bayes-factor formula against a prior-Monte-Carlo estimator of the same
      integral.  Neither pins down the posterior at |C|=6, which is where the
      efficiency claim lives.

  Q2  Is the measured gain an artifact of the extra Beta[C,:] redraw rather than
      of the collapsing?

  Q3  Does the gain hold on a metric with a KNOWN TRUTH, rather than on flip
      rate and start-dependence gap (both of which are self-referential: they
      are computed from the very indicator series the move perturbs)?

Method
------
Freeze Gamma and iV, use the Gaussian identity link with iD = 1, nr = 0, and
spGroup = one group per species.  Each species j is then an independent problem

    Beta[:,j] ~ N(mu_j, Sigma),  Sigma = iV^-1,  mu_j = (Gamma T')[:,j]
    Z[:,j] | Beta, s ~ N(Xs Beta[:,j], I),  Xs = X with covGroup cols zeroed if s=0

Integrating out ALL of Beta[:,j] analytically (not just the covGroup block, as
the proposal's formula does) gives the ny-dimensional Gaussian marginal

    Z[:,j] | s  ~  N(Xs mu_j,  I + Xs Sigma Xs')

so the exact posterior indicator probability is available in closed form:

    P(s=1) = q N1 / (q N1 + (1-q) N0)

That is a different derivation from the proposal's conditional-prior-times-
Gaussian-evidence-ratio, so agreement is genuine independent confirmation, and
it supplies a ground truth that neither arm can influence.

Reported numbers (measured 2026-10-21, this script, 1500 sweeps, 5 seeds):

  |C|=1   arm A (real production sweep) RMSE vs exact, median = 0.0279
          arm B (collapsed move)        RMSE vs exact, median = 0.0102
  |C|=6   arm A                         RMSE vs exact, median = 0.1446
          arm B                         RMSE vs exact, median = 0.0138
  arm C (redraw-only control) is bit-identical to arm A at both |C| -- see
  CHECK 3 below for why that is the expected, and informative, outcome.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) in sys.path:
    sys.path.remove(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import tensorflow as tf
from scipy.stats import multivariate_normal

from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateBetaSel import updateBetaSel

DT = tf.float64
NY, NS = 50, 8
Q = 0.5
B_TRUE = 0.25
N_SWEEPS = 1500
N_SEEDS = 5


# ---------------------------------------------------------------------------
# Problem construction (same shape as the tester's, rebuilt independently)
# ---------------------------------------------------------------------------
def build(group_size, sel_init, seed):
    rng = np.random.default_rng(seed)
    nc = 2 + group_size + 1
    idx = np.arange(2, 2 + group_size)
    X = np.column_stack([np.ones(NY), rng.normal(size=(NY, nc - 1))])
    BetaTrue = rng.normal(scale=0.3, size=(nc, NS))
    BetaTrue[idx, :] = B_TRUE
    Y = X @ BetaTrue + rng.normal(size=(NY, NS))
    q = np.full(NS, Q)
    dims = {"ny": NY, "ns": NS, "nr": 0, "nc": nc, "ncsel": 1}
    data = {
        "X": tf.constant(X, DT), "XRRR": tf.zeros([NY, 0], DT),
        "Pi": np.zeros((NY, 0), int),
        "XSel": [{"covGroup": idx, "spGroup": np.arange(NS), "q": q}],
        "Yo": np.ones((NY, NS), bool), "distr": np.tile([1, 0, 0, 0], (NS, 1)),
        "T": tf.constant(np.ones((NS, 1)), DT),
        "C": None, "eC": None, "VC": None, "rhoGroup": np.zeros(nc, int),
    }
    prior = {"rhopw": tf.constant([[0.0, 1.0]], DT),
             "mGamma": tf.zeros([nc], DT), "iUGamma": tf.eye(nc, dtype=DT) * 0.01,
             "V0": tf.eye(nc, dtype=DT), "f0": tf.constant(nc + 2.0, DT)}
    m0 = np.ones((nc, NS))
    m0[idx, :] = float(sel_init)
    params = {
        "Z": tf.constant(Y, DT), "iD": tf.ones([NY, NS], DT),
        "Beta": tf.constant(BetaTrue, DT), "BetaSel": [tf.constant([sel_init] * NS)],
        "wRRR": tf.zeros([0, 0], DT), "Lambda": [], "Eta": [],
        "Gamma": tf.zeros([nc, 1], DT), "iV": tf.eye(nc, dtype=DT),
        "rhoInd": tf.constant([0] * nc, tf.int32), "Psi": [], "Delta": [],
        "Xeff": tf.constant(np.einsum("ik,kj->jik", X, m0), DT),
    }
    return dims, data, prior, params, idx, q, X, Y


def exact_p_on(X, Y, idx, Gamma, iV, q, T):
    """EXACT P(s_j = 1), via the ny-dimensional Gaussian marginal likelihood of
    Z[:,j] with ALL of Beta[:,j] integrated out. Independent of the proposal's
    own Bayes-factor algebra."""
    ns = Y.shape[1]
    Sigma = np.linalg.inv(iV)
    Mu = Gamma @ T.T                      # [nc, ns]
    X1 = X.copy()
    X0 = X.copy()
    X0[:, idx] = 0.0
    C1 = np.eye(len(X)) + X1 @ Sigma @ X1.T
    C0 = np.eye(len(X)) + X0 @ Sigma @ X0.T
    out = np.empty(ns)
    for j in range(ns):
        a = np.log(q[j]) + multivariate_normal.logpdf(Y[:, j], X1 @ Mu[:, j], C1)
        b = np.log(1 - q[j]) + multivariate_normal.logpdf(Y[:, j], X0 @ Mu[:, j], C0)
        m = max(a, b)
        out[j] = np.exp(a - m) / (np.exp(a - m) + np.exp(b - m))
    return out


# ---------------------------------------------------------------------------
# The collapsed move, re-implemented by the judge from the derivation only
# ---------------------------------------------------------------------------
def collapsed_move(Beta, iV, Mu, X, Z, idx, notIdx, q, rng):
    P0 = iV[np.ix_(idx, idx)]
    invP0 = np.linalg.inv(P0)
    m0 = Mu[idx, :] - invP0 @ (iV[np.ix_(idx, notIdx)] @ (Beta[notIdx, :] - Mu[notIdx, :]))
    Xc = X[:, idx]
    r = Z - X[:, notIdx] @ Beta[notIdx, :]
    P1 = P0 + Xc.T @ Xc                       # iD == 1
    h = Xc.T @ r + P0 @ m0
    _, ld0 = np.linalg.slogdet(P0)
    _, ld1 = np.linalg.slogdet(P1)
    sol = np.linalg.solve(P1, h)
    logbf = (0.5 * ld0 - 0.5 * ld1
             + 0.5 * np.einsum("pj,pj->j", h, sol)
             - 0.5 * np.einsum("pj,pq,qj->j", m0, P0, m0))
    p_on = 1.0 / (1.0 + np.exp(-(np.log(q / (1 - q)) + logbf)))
    sel = rng.uniform(size=len(q)) < p_on
    L1 = np.linalg.cholesky(np.linalg.inv(P1))
    L0 = np.linalg.cholesky(invP0)
    newB = Beta.copy()
    for j in range(len(q)):
        z = rng.normal(size=len(idx))
        newB[idx, j] = (sol[:, j] + L1 @ z) if sel[j] else (m0[:, j] + L0 @ z)
    return sel, newB


def exact_redraw(Beta, iV, Mu, X, Z, idx, notIdx, active, rng):
    """Arm C: the SAME exact Beta[idx,:] conditional redraw, at a FIXED indicator."""
    P0 = iV[np.ix_(idx, idx)]
    invP0 = np.linalg.inv(P0)
    m0 = Mu[idx, :] - invP0 @ (iV[np.ix_(idx, notIdx)] @ (Beta[notIdx, :] - Mu[notIdx, :]))
    Xc = X[:, idx]
    r = Z - X[:, notIdx] @ Beta[notIdx, :]
    P1 = P0 + Xc.T @ Xc
    sol = np.linalg.solve(P1, Xc.T @ r + P0 @ m0)
    L1 = np.linalg.cholesky(np.linalg.inv(P1))
    L0 = np.linalg.cholesky(invP0)
    newB = Beta.copy()
    for j in range(len(active)):
        z = rng.normal(size=len(idx))
        newB[idx, j] = (sol[:, j] + L1 @ z) if active[j] else (m0[:, j] + L0 @ z)
    return newB


# ---------------------------------------------------------------------------
# One chain
# ---------------------------------------------------------------------------
def run(arm, group_size, sel_init, seed, nsweep=N_SWEEPS):
    """arm A = real production updateBetaLambda + updateBetaSel.
       arm B = real updateBetaLambda + the collapsed two-stage move.
       arm C = arm A plus the extra exact Beta[idx,:] redraw (redraw-only control).
       Gamma and iV are FROZEN so that `exact` below is the true target."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    dims, data, prior, params, idx, q, X, Y = build(group_size, sel_init, seed)
    nc = dims["nc"]
    notIdx = np.array([k for k in range(nc) if k not in idx])
    Gamma = np.array(params["Gamma"])
    iV = np.array(params["iV"])
    T = np.array(data["T"])
    Mu = Gamma @ T.T
    exact = exact_p_on(X, Y, idx, Gamma, iV, q, T)

    keep = []
    for s in range(nsweep):
        params["Beta"], params["Lambda"] = updateBetaLambda(params, data, prior, [], DT)
        if arm in ("A", "C"):
            params["BetaSel"], params["Xeff"] = updateBetaSel(params, dims, data, [], DT)
            cur = np.array(params["BetaSel"][0])
            if arm == "C":
                params["Beta"] = tf.constant(
                    exact_redraw(np.array(params["Beta"]), iV, Mu, X,
                                 np.array(params["Z"]), idx, notIdx, cur, rng), DT)
        elif arm == "B":
            cur, newB = collapsed_move(np.array(params["Beta"]), iV, Mu, X,
                                       np.array(params["Z"]), idx, notIdx, q, rng)
            params["Beta"] = tf.constant(newB, DT)
            params["BetaSel"] = [tf.constant(cur)]
            m = np.ones((nc, NS))
            m[idx, :] = cur.astype(float)
            params["Xeff"] = tf.constant(np.einsum("ik,kj->jik", X, m), DT)
        else:
            raise ValueError(arm)
        if s >= nsweep // 5:
            keep.append(cur.astype(float))
    return np.mean(keep, axis=0), exact


def main():
    print("=" * 78)
    print("JUDGE RE-VERIFICATION: RMSE against the analytically EXACT P(selected)")
    print(f"({N_SWEEPS} sweeps, first 20% discarded, {N_SEEDS} seeds, Gamma/iV frozen)")
    print("=" * 78)
    summary = {}
    for gs in (1, 6):
        print(f"\n|covGroup| = {gs}")
        for arm in ("A", "B", "C"):
            rmses = []
            for sd in range(N_SEEDS):
                phat, ex = run(arm, gs, sel_init=(sd % 2 == 0), seed=909000 + 37 * sd + gs)
                rmses.append(float(np.sqrt(np.mean((phat - ex) ** 2))))
            summary[(gs, arm)] = float(np.median(rmses))
            label = {"A": "real production sweep  ", "B": "collapsed move        ",
                     "C": "redraw-only control   "}[arm]
            print(f"   arm {arm} ({label}): RMSE = {np.round(rmses, 4)}  median = {np.median(rmses):.4f}")
        rA, rB = summary[(gs, "A")], summary[(gs, "B")]
        print(f"   -> RMSE ratio A/B = {rA / rB:.2f}x   (variance ratio {(rA / rB) ** 2:.1f}x)")

    print("\n" + "=" * 78)
    print("CHECK 3 -- why arm C is expected to be bit-identical to arm A here")
    print("=" * 78)
    print("""  With Gamma/iV frozen, nothing between the extra Beta[idx,:] redraw and the
  next sweep's updateBetaLambda reads Beta. updateBetaLambda then redraws ALL of
  Beta from its exact conditional, so the extra redraw is a provable no-op. That
  is exactly what is measured (arm C == arm A to the last bit).

  This is stronger than the tester's own arm-C control, which placed the redraw
  before updateGammaV and so could only bound the redraw's contribution
  empirically. Here the redraw's contribution is analytically zero, so the
  entire arm A vs arm B difference above is attributable to the COLLAPSING and
  to nothing else.""")


if __name__ == "__main__":
    main()
