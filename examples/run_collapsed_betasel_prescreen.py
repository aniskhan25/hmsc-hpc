"""Prover-phase PRE-SCREEN for the "Collapsed Variable-Selection Indicator"
angle (Rao-Blackwellize Beta[covGroup,:] out of updateBetaSel's Bernoulli
conditional, then redraw it).

This is NOT the cheap test. It is the cheap, do-it-before-writing-any-move-code
screen the angle demanded of itself ("if the classical arm already flips freely
at this scale there is nothing to repair and the angle dies for free"), plus two
exactness checks of the closed-form evidence ratio against INDEPENDENT code
paths (grid quadrature / direct linear algebra), per the round-1 lesson that an
exactness gate's reference must not be built from the same formula it gates.

Three parts, all runnable standalone:

  PART 1  exactness of the collapsed log Bayes factor vs 2-D grid quadrature of
          the exact integrand, and of the post-indicator Gaussian conditional
          vs the same grid's weighted mean.  Independent code path: quadrature,
          not the Gaussian-evidence identity.

  PART 2  the premise behind the stickiness claim -- that when updateBetaSel
          masks a covariate OFF, updateBetaLambda's joint draw gives that
          coefficient block its CONDITIONAL PRIOR.  Checked directly on
          updateBetaLambda's own algebra (iU = iK + XE' iD XE, A = iK Mu +
          XE' iD Z, cf. updateBetaLambda.py:96-110) with the relevant Xeff
          columns zeroed, by comparing the induced conditional of b_C given
          b_{-C} against the prior conditional computed from iK alone.

  PART 3  the actual pre-screen: run the REAL, UNMODIFIED
          hmsc.updaters.updateBetaSel inside a real classical Gibbs loop
          (updateBetaLambda -> updateBetaSel -> updateGammaV) and measure the
          indicator flip rate per sweep per species, and the start-dependence
          gap between a chain started all-OFF and one started all-ON, as a
          function of the selection group size |covGroup|.

`export_native_utils.py` hardcodes `ncsel = 0` / `XSel = []` / `BetaSel = []`
(lines 52 / 77 / 172), so XSel has to be injected by hand here -- the injection
shape follows `hmsc/utils/import_utils.py:38-47,271-310` and
`hmsc/test/updateLambdaPriors_test.py:44-62`.

Note `tf_named_func` is a bare `tf.name_scope` wrapper (not a `tf.function`)
and `tf.autograph.experimental.set_loop_options` is a pure no-op outside
AutoGraph, so the production updater really does run unmodified in eager mode.

Scope: `data["C"] is None` (no phylogeny) -- the per-species factorization the
collapsed draw uses holds only there.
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

from hmsc.updaters.updateBetaSel import updateBetaSel
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateGammaV import updateGammaV

DTYPE = tf.float64


# --------------------------------------------------------------------------
# PART 1 -- collapsed log Bayes factor vs independent grid quadrature
# --------------------------------------------------------------------------
def collapsed_log_bayes_factor(Xc, d, r, P0, m0):
    """log p(r | sel=1) - log p(r | sel=0), Beta[C,j] exactly integrated out.

    Xc  [ny, p]  Xbase[:, covGroup]
    d   [ny]     iD[:, j]
    r   [ny]     S[:, j] - Xbase[:, -C] @ BetaEff[-C, j]
    P0  [p, p]   iV[C, C]                      (conditional prior precision)
    m0  [p]      conditional prior mean given Beta[-C, j]
    """
    P1 = P0 + Xc.T @ (d[:, None] * Xc)
    h = Xc.T @ (d * r) + P0 @ m0
    return (
        0.5 * np.linalg.slogdet(P0)[1]
        - 0.5 * np.linalg.slogdet(P1)[1]
        + 0.5 * h @ np.linalg.solve(P1, h)
        - 0.5 * m0 @ P0 @ m0
    ), P1, h


def part1_exactness(seed=7):
    rng = np.random.default_rng(seed)
    ny, p = 20, 2
    Xc = rng.normal(size=(ny, p))
    d = np.abs(rng.normal(size=ny)) + 0.3
    r = rng.normal(size=ny)
    P0 = np.array([[2.0, 0.6], [0.6, 1.4]])
    m0 = np.array([0.3, -0.7])

    lbf, P1, h = collapsed_log_bayes_factor(Xc, d, r, P0, m0)

    g = np.linspace(-8.0, 8.0, 2001)
    B1, B2 = np.meshgrid(g, g, indexing="ij")
    B = np.stack([B1.ravel(), B2.ravel()], 1)
    resid = r[None, :] - B @ Xc.T
    ll1 = -0.5 * (resid ** 2 * d[None, :]).sum(1)
    ll0 = -0.5 * ((r ** 2) * d).sum()
    dm = B - m0[None, :]
    lpr = (
        -0.5 * np.einsum("ni,ij,nj->n", dm, P0, dm)
        + 0.5 * np.linalg.slogdet(P0)[1]
        - p / 2 * np.log(2 * np.pi)
    )
    cell = (g[1] - g[0]) ** 2
    mx = (ll1 + lpr).max()
    lbf_quad = np.log(np.exp(ll1 + lpr - mx).sum() * cell) + mx - ll0

    w = np.exp(ll1 + lpr - mx)
    w /= w.sum()
    mean_quad = (B * w[:, None]).sum(0)
    mean_closed = np.linalg.solve(P1, h)

    print("PART 1 -- collapsed evidence ratio vs independent quadrature")
    print(f"  log BF closed form  = {lbf: .12f}")
    print(f"  log BF quadrature   = {lbf_quad: .12f}")
    print(f"  |difference|        = {abs(lbf - lbf_quad):.3e}")
    print(f"  sel=1 conditional mean closed = {mean_closed}")
    print(f"  sel=1 conditional mean quad   = {mean_quad}")
    print(f"  |difference|                  = {np.abs(mean_closed - mean_quad).max():.3e}\n")


# --------------------------------------------------------------------------
# PART 2 -- masked coefficients really do get their conditional prior
# --------------------------------------------------------------------------
def part2_masked_is_conditional_prior(seed=11):
    rng = np.random.default_rng(seed)
    ny, nc = 30, 5
    C_idx = [1, 3]
    notC = [k for k in range(nc) if k not in C_idx]

    iK = rng.normal(size=(nc, nc))
    iK = iK @ iK.T + nc * np.eye(nc)          # stands in for updateBetaLambda's iK
    Mu = rng.normal(size=nc)
    d = np.abs(rng.normal(size=ny)) + 0.3
    r = rng.normal(size=ny)

    XE = rng.normal(size=(ny, nc))
    XE[:, C_idx] = 0.0                        # exactly what bsMask does via Xeff

    iU = iK + XE.T @ (d[:, None] * XE)        # updateBetaLambda.py:96-103
    A = iK @ Mu + XE.T @ (d * r)              # updateBetaLambda.py:105-110
    post_cov = np.linalg.inv(iU)
    post_mean = post_cov @ A

    x_notC = rng.normal(size=len(notC))
    S11 = iU[np.ix_(C_idx, C_idx)]
    S12 = iU[np.ix_(C_idx, notC)]
    cond_mean = post_mean[C_idx] - np.linalg.solve(S11, S12 @ (x_notC - post_mean[notC]))

    K11 = iK[np.ix_(C_idx, C_idx)]
    K12 = iK[np.ix_(C_idx, notC)]
    prior_cond_mean = Mu[C_idx] - np.linalg.solve(K11, K12 @ (x_notC - Mu[notC]))

    print("PART 2 -- masked Beta rows are drawn from their CONDITIONAL PRIOR")
    print(f"  |cond precision - iV[C,C]| = {np.abs(S11 - K11).max():.3e}")
    print(f"  |cond mean - prior cond mean| = {np.abs(cond_mean - prior_cond_mean).max():.3e}\n")


# --------------------------------------------------------------------------
# PART 3 -- real updateBetaSel flip rate vs selection-group size
# --------------------------------------------------------------------------
def part3_prescreen(group_size, beta_true_sel, n_sweeps=150, seed=20261012,
                    ny=60, ns=8):
    tf.random.set_seed(seed)
    rng = np.random.default_rng(seed)
    nc, nt = 1 + group_size + 1, 1
    SEL = list(range(1, 1 + group_size))

    Xnp = np.column_stack([np.ones(ny), rng.normal(size=(ny, nc - 1))])
    BetaTrue = rng.normal(size=(nc, ns))
    BetaTrue[SEL, :] = beta_true_sel
    Y = Xnp @ BetaTrue + rng.normal(size=(ny, ns))
    X = tf.constant(Xnp, DTYPE)

    XSel = [{"covGroup": np.array(SEL), "spGroup": np.arange(ns),
             "q": np.full(ns, 0.5)}]
    modelDims = {"ny": ny, "ns": ns, "nr": 0, "nc": nc, "ncsel": 1}
    modelData = {
        "X": X, "XRRR": tf.zeros([ny, 0], DTYPE), "Pi": np.zeros((ny, 0), int),
        "XSel": XSel, "Yo": np.ones((ny, ns), bool),
        "distr": np.tile([1, 0, 0, 0], (ns, 1)),
        "T": tf.constant(np.ones((ns, nt)), DTYPE),
        "C": None, "eC": None, "VC": None, "rhoGroup": np.zeros(nc, int),
    }
    prior = {
        "rhopw": tf.constant([[0.0, 1.0]], DTYPE),
        "mGamma": tf.zeros([nt * nc], DTYPE),
        "iUGamma": tf.eye(nt * nc, dtype=DTYPE) * 0.01,
        "V0": tf.eye(nc, dtype=DTYPE), "f0": tf.constant(nc + 2, DTYPE),
    }

    out = {}
    for sel_init in (False, True):
        mask = np.ones((nc, ns))
        mask[SEL, :] = float(sel_init)
        params = {
            "Z": tf.constant(Y, DTYPE), "iD": tf.ones([ny, ns], DTYPE),
            "Beta": tf.constant(BetaTrue, DTYPE),
            "BetaSel": [tf.constant([sel_init] * ns)],
            "wRRR": tf.zeros([0, 0], DTYPE), "Lambda": [], "Eta": [],
            "Gamma": tf.zeros([nc, nt], DTYPE), "iV": tf.eye(nc, dtype=DTYPE),
            "rhoInd": tf.constant([0] * nc, tf.int32), "Psi": [], "Delta": [],
            "Xeff": tf.constant(np.einsum("ik,kj->jik", Xnp, mask), DTYPE),
        }
        series, flips = [], 0
        prev = np.array(params["BetaSel"][0])
        for _ in range(n_sweeps):
            params["Beta"], params["Lambda"] = updateBetaLambda(
                params, modelData, prior, [], DTYPE)
            params["BetaSel"], params["Xeff"] = updateBetaSel(
                params, modelDims, modelData, [], DTYPE)
            params["Gamma"], params["iV"] = updateGammaV(
                params, modelData, prior, DTYPE)
            cur = np.array(params["BetaSel"][0])
            flips += int((cur != prev).sum())
            prev = cur
            series.append(cur.mean())
        out[sel_init] = (float(np.mean(series)), flips / n_sweeps / ns)

    (p_off, f_off), (p_on, f_on) = out[False], out[True]
    print(f"  |C|={group_size}  b_true={beta_true_sel:.2f}  "
          f"fromOFF P(on)={p_off:.3f} flip/sw/sp={f_off:.5f}  |  "
          f"fromON P(on)={p_on:.3f} flip/sw/sp={f_on:.5f}  |  "
          f"start-dependence gap={abs(p_on - p_off):.3f}")
    return {"group_size": group_size, "p_off": p_off, "p_on": p_on,
            "flip_off": f_off, "flip_on": f_on, "gap": abs(p_on - p_off)}


def main():
    part1_exactness()
    part2_masked_is_conditional_prior()
    print("PART 3 -- REAL unmodified updateBetaSel, flip rate vs |covGroup|")
    print("  (intermediate-inclusion regime: b_true chosen so the indicator")
    print("   genuinely has something to mix over)")
    for group_size in (1, 3, 6):
        part3_prescreen(group_size, 0.25)


if __name__ == "__main__":
    main()
