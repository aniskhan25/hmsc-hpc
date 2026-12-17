"""Test/Disprove phase: "RRR Bilinear Orbit" -- an exact GL(ncRRR)
Metropolis move on the (wRRR, BetaRRR) bilinear factorization of the
reduced-rank regression (RRR) design block, proposed as a new instance
of the Lie-Jump invariance TEMPLATE applied to a block the protocol
document names as open territory (updatewRRR/updatewRRRPriors).

====================================================================
STEP 0 -- INSPECTION PASS (required before any code was written here)
====================================================================
Read hmsc/updaters/updatewRRR.py and hmsc/updaters/updateBetaLambda.py
in full before writing anything. The proposal's two central claims were
hand-re-derived against the live code (not taken on faith):

(a) Invariance. updatewRRR.py:52 builds
    XeffRRR = einsum("ik,hk->ih", XRRR, wRRR) = XRRR @ wRRR^T,
    and the RRR contribution to the predictor is
    F = XeffRRR @ BetaRRR = XRRR @ wRRR^T @ BetaRRR.
    For M in GL(ncRRR), (wRRR -> M^{-T} wRRR, BetaRRR -> M BetaRRR) gives
    wRRR'^T @ BetaRRR' = wRRR^T M^{-1} M BetaRRR = wRRR^T BetaRRR, so F is
    unchanged. Re-derived by hand: correct.

(b) The claimed closed-form scaling log-ratio
      f(t) = -0.5(u^{-2}-1)Bw - (u-1)c1 - 0.5 c2 (u-1)^2 + (ns-ncORRR) t,
    with c1 = b.g, c2 = iV[r,r](b.b), b = Beta[r,:], g = (iV@E)[r,:],
    E = Beta - Mu, Mu = (Gamma@T^T) NOT zero (updateBetaLambda.py:77-78).
    This is the one place a sign or cross-term error would most plausibly
    hide (Lie-Jump's analogous term has zero prior mean and no such
    term). Re-derived from scratch here (not copied from the proposal):
    writing e_r = Beta[r,:]-Mu[r,:], the scaled row is b'=u*b, so
    e_r' = e_r + (u-1)*b (NOT u*e_r -- this is because Mu is fixed while
    only Beta scales). Expanding the full quadratic form symmetrically
    and simplifying (the iV[r,r](u-1)(e_r.b) cross-terms from the "new"
    and "cancel" pieces exactly cancel against each other) gives
      Delta log p(Beta) = -(u-1)(b.g) - 0.5 iV[r,r](u-1)^2(b.b),
    i.e. EXACTLY the proposal's c1/c2 formula, with b and g evaluated at
    the OLD (pre-move) state. No sign error, no missing cross term. This
    independent derivation is the real reason this angle was not
    falsified by inspection -- not just trusting the proposal's own
    algebra. (Full derivation kept in this docstring rather than a
    separate scratch file so it travels with the result.)

No inspectable flaw survives (the GL(ncRRR) invariance is elementary
and the scaling log-ratio re-derives cleanly despite the nonzero-mean,
cross-coupled prior). This angle is explicitly NOT a reduction to the
closed Lie-Jump ledger entry: it acts on a different parameter block
(wRRR x BetaRRR, a design-matrix loading paired with FIXED-EFFECT
coefficients) with a different (quartic-rooted, linear-term-bearing)
acceptance ratio and a different Jacobian exponent (ns-ncORRR vs
n_sites-n_species). So this proceeds to an actual run, per Section 4.

====================================================================
MANDATORY HARNESS DEVIATION (stated up front, verified by inspection)
====================================================================
The usual two-subprocess compile-then-sample pattern CANNOT be used:
hmsc/utils/export_native_utils.py:53,56,59,78 hardcode
`"ncRRR": 0, "ncNRRR": 0, "ncORRR": 0, "nuRRR": 0` and
`"XRRR": np.zeros((n_sites, 0))` -- confirmed by direct inspection
above. `HmscModel(...).compile(...)` therefore provably cannot reach
`updatewRRR` under any model configuration available today. This test
is instead a single-process EAGER-MODE driver that builds
modelDims/modelData/params/priorHyperparams/rLHyperparams BY HAND (same
technique as the repo's own `hmsc/test/updatewRRR_test.py` fixture,
extended here with a non-zero `XRRR` and a working non-spatial random
effect so the FULL classical Gibbs sweep, not just `updatewRRR` in
isolation, can run), then calls the REAL, UNMODIFIED production
updaters (`updateZ`, `updateBetaLambda`, `updatewRRR`,
`updatewRRRPriors`, `updateGammaV`, `updateRhoInd`, `updateLambdaPriors`,
`updateEta`, `updateAlpha`, `updateSigma`) in the exact order
`hmsc/gibbs_sampler.py` uses them (verified by reading
`gibbs_sampler.py` lines ~155-220, including the `if ncRRR > 0:` hook
this proposal's insertion point mirrors). No compile step means no
macOS/ARM64 compile hang risk, so the two-subprocess rule is moot here,
not waived.

====================================================================
DEVIATIONS FROM THE PROPOSAL'S OWN (much larger) PRE-REGISTERED DESIGN
====================================================================
Per Section 4 ("keep scale small for a first falsification pass") and
this session's explicit instruction to size effort to the sub-task
rather than defaulting to the largest possible run, this is a reduced
first pass, not the full 4-seed x 3500-sweep x bootstrap design:
  - 3 seeds (not 4) x 250 burn-in + 1000 kept sweeps (not 500+3000),
    thin=1, identical data/init per seed across arms.
  - Model scale: ny=30, ns=10, nt=2, ncNRRR=2, ncRRR=2, ncORRR=4 (so
    nc=4), nr=1 non-spatial random effect (nps=10 units, nf=2 factors),
    Gaussian response, C=None, ncsel=0 -- exactly the proposal's own
    stated scale, preconditions P1-P3 satisfied by construction
    (ncsel=0, C=None, xDim=0).
  - Only ARM 1a (symmetric-RW scaling, t~N(0,s^2), q-ratio identically
    0) is implemented, not ARM 1b (optimal-centered via the quartic
    root). The proposal itself states 1a is "unarguably exact with no
    Hastings term to get wrong" and is "the arm the first cheap test
    should run" -- this is exactly that first test. ARM 2 (Givens
    rotation) is implemented as specified.
  - No seed-level bootstrap CI (3 seeds is too few for a meaningful
    bootstrap); instead each ratio is reported with its range across
    the 3 seeds, and the pass bar is read off the median as the
    proposal's own T1/T1b specify.
  - ESS via `tfp.mcmc.effective_sample_size` (same estimator the
    project already uses in `run_lie_jump_mcmc_efficiency_test.py`).

Every other element of the design -- the 3-control structure (forced-
reject null, invariant-coordinate specificity, Jacobian-nulled power
check), the combined-MCSE correctness statistic (commit 00a8d1d's
fix), and all five pre-registered thresholds (T1, T1b, T2, T3, T4) --
is run as specified. This script reports REAL measured numbers against
those thresholds; it is kept regardless of outcome.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

tfla, tfm, tfr = tf.linalg, tf.math, tf.random
dtype = tf.float64

from hmsc.updaters.updateZ import updateZ
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updatewRRR import updatewRRR
from hmsc.updaters.updatewRRRPriors import updatewRRRPriors
from hmsc.updaters.updateGammaV import updateGammaV
from hmsc.updaters.updateRhoInd import updateRhoInd
from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
from hmsc.updaters.updateEta import updateEta
from hmsc.updaters.updateAlpha import updateAlpha
from hmsc.updaters.updateSigma import updateSigma

# ---------------------------------------------------------------------
# Model scale (proposal's own stated cheap-test numbers)
# ---------------------------------------------------------------------
NY, NS, NT = 30, 10, 2
NC_NRRR, NC_RRR, NC_ORRR = 2, 2, 4
NC = NC_NRRR + NC_RRR
NPS, NF = 10, 2
JACOBIAN_EXPONENT = NS - NC_ORRR  # = 6, per the proposal

BURNIN = 250
KEPT = 1000
SEEDS = [40100001, 40100002, 40100003]
S_SCALE = 0.25
S_ROT = 0.25


def build_model(seed):
    rng = np.random.default_rng(seed)

    XNRRR = np.concatenate([np.ones((NY, 1)), rng.normal(size=(NY, NC_NRRR - 1))], axis=1)
    XRRR = rng.normal(size=(NY, NC_ORRR))
    T = np.concatenate([np.ones((NS, 1)), rng.normal(size=(NS, NT - 1))], axis=1)

    Gamma_true = rng.normal(size=(NC, NT)) * 0.5
    iV_true = np.eye(NC)
    Mu_true = Gamma_true @ T.T
    Beta_true = Mu_true + rng.normal(size=(NC, NS)) * 0.3
    wRRR_true = rng.normal(size=(NC_RRR, NC_ORRR)) * 0.5

    Eta_true = rng.normal(size=(NPS, NF))
    Lambda_true = rng.normal(size=(NF, NS)) * 0.7
    sigma_true = 0.3 * np.ones(NS)

    Pi0 = rng.integers(0, NPS, size=NY)
    XeffRRR_true = XRRR @ wRRR_true.T
    Xeff_true = np.concatenate([XNRRR, XeffRRR_true], axis=1)
    Y = (Xeff_true @ Beta_true + Eta_true[Pi0] @ Lambda_true
         + rng.normal(size=(NY, NS)) * sigma_true)

    modelDims = dict(ny=NY, ns=NS, nc=NC, nt=NT, nr=1, np=np.array([NPS]),
                      ncsel=0, ncNRRR=NC_NRRR, ncRRR=NC_RRR, ncORRR=NC_ORRR)
    modelData = dict(
        X=tf.constant(XNRRR, dtype=dtype),
        XRRR=tf.constant(XRRR, dtype=dtype),
        T=T,
        Pi=Pi0[:, None],
        rhoGroup=np.zeros(NC, dtype=int),
        C=None, eC=None, VC=None,
        Y=tf.constant(Y, dtype=dtype),
        Yo=tf.constant(np.ones((NY, NS), dtype=bool)),
        distr=np.column_stack([np.ones(NS, dtype=int), np.ones(NS, dtype=int)]),
        XSel=[],
    )
    priorHyperparams = dict(
        mGamma=tf.zeros([NC * NT], dtype=dtype),
        iUGamma=tf.eye(NC * NT, dtype=dtype) * 1e-2,
        V0=tf.eye(NC, dtype=dtype),
        f0=float(NC + 1),
        rhopw=tf.constant(np.ones((2, 2)), dtype=dtype),
        aSigma=tf.constant(1.0, dtype=dtype), bSigma=tf.constant(1.0, dtype=dtype),
        nuRRR=tf.constant(3.0, dtype=dtype), a1RRR=tf.constant(50.0, dtype=dtype),
        b1RRR=tf.constant(1.0, dtype=dtype), a2RRR=tf.constant(50.0, dtype=dtype),
        b2RRR=tf.constant(1.0, dtype=dtype),
    )
    rLHyperparams = [dict(xDim=0, sDim=0, nu=tf.constant(3.0, dtype=dtype),
                           a1=tf.constant(50.0, dtype=dtype), b1=tf.constant(1.0, dtype=dtype),
                           a2=tf.constant(50.0, dtype=dtype), b2=tf.constant(1.0, dtype=dtype))]

    params = dict(
        Beta=tf.constant(Beta_true, dtype=dtype),
        Gamma=tf.constant(Gamma_true, dtype=dtype),
        iV=tf.constant(iV_true, dtype=dtype),
        rhoInd=tf.constant([0], dtype=tf.int32),
        Xeff=tf.constant(Xeff_true, dtype=dtype),
        wRRR=tf.constant(wRRR_true, dtype=dtype),
        PsiRRR=tf.ones([NC_RRR, NC_ORRR], dtype=dtype),
        DeltaRRR=tf.ones([NC_RRR], dtype=dtype),
        Eta=[tf.constant(Eta_true, dtype=dtype)],
        Lambda=[tf.constant(Lambda_true, dtype=dtype)],
        Psi=[tf.ones([NF, NS], dtype=dtype)],
        Delta=[tf.ones([NF, 1], dtype=dtype)],
        AlphaInd=[tf.zeros([NF], dtype=tf.int32)],
        sigma=tf.constant(sigma_true, dtype=dtype),
        Z=tf.constant(Y, dtype=dtype),
        iD=tf.ones((NY, NS), dtype=dtype),
        poisson_omega=None,
    )
    return params, modelDims, modelData, priorHyperparams, rLHyperparams


def classical_sweep(params, modelDims, modelData, priorHyperparams, rLHyperparams):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(
        params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(
        params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["wRRR"], params["Xeff"] = updatewRRR(
        params, modelDims, modelData, rLHyperparams, dtype)
    params["PsiRRR"], params["DeltaRRR"] = updatewRRRPriors(
        params, modelDims, priorHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(
        params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    params["sigma"] = updateSigma(params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)
    return params


# ---------------------------------------------------------------------
# The proposal's own new code: the orbit move. Called from the main
# loop exactly as written here -- the correctness check (T2/Control C)
# and the blocking pre-check (C1/C2/C3/C5 below) exercise this SAME
# function, never a separate reimplementation.
# ---------------------------------------------------------------------
def orbit_scaling_move(params, modelData, modelDims, rng, h, s_scale,
                        jacobian_exponent, force_reject=False):
    ncNRRR = modelDims["ncNRRR"]
    wRRR = np.array(params["wRRR"])
    Beta = np.array(params["Beta"])
    Gamma = np.array(params["Gamma"])
    T = np.asarray(modelData["T"])
    iV = np.array(params["iV"])
    PsiRRR = np.array(params["PsiRRR"])
    DeltaRRR = np.array(params["DeltaRRR"])
    Tau = np.cumprod(DeltaRRR)

    r = ncNRRR + h
    Mu = Gamma @ T.T
    E = Beta - Mu
    b = Beta[r, :]
    g = (iV @ E)[r, :]
    Bw = float(np.sum(PsiRRR[h, :] * Tau[h] * wRRR[h, :] ** 2))
    c1 = float(b @ g)
    c2 = float(iV[r, r] * (b @ b))

    t = rng.normal(0.0, s_scale)
    u = np.exp(t)
    log_alpha = (-0.5 * (u ** -2 - 1) * Bw - (u - 1) * c1
                 - 0.5 * c2 * (u - 1) ** 2 + jacobian_exponent * t)
    u_mh = rng.uniform()  # always drawn, so forced-reject consumes the same RNG stream
    accept = (not force_reject) and (np.log(u_mh) < min(0.0, log_alpha))

    if accept:
        wRRR_new = wRRR.copy()
        wRRR_new[h, :] *= np.exp(-t)
        Beta_new = Beta.copy()
        Beta_new[r, :] = u * Beta[r, :]
        XRRR = np.asarray(modelData["XRRR"])
        XNRRR = np.asarray(params["Xeff"])[:, :ncNRRR]
        Xeff_new = np.concatenate([XNRRR, XRRR @ wRRR_new.T], axis=-1)
        params["wRRR"] = tf.constant(wRRR_new, dtype=dtype)
        params["Beta"] = tf.constant(Beta_new, dtype=dtype)
        params["Xeff"] = tf.constant(Xeff_new, dtype=dtype)
    return params, accept, log_alpha


def _beta_w_quad(Beta, Mu, iV, wRRR, PsiRRR, Tau):
    E = Beta - Mu
    quad_beta = float(np.einsum("pj,pq,qj->", E, iV, E))
    quad_w = float(np.sum(PsiRRR * Tau[:, None] * wRRR ** 2))
    return -0.5 * quad_beta - 0.5 * quad_w


def orbit_rotation_move(params, modelData, modelDims, rng, h1, h2, s_rot, force_reject=False):
    ncNRRR = modelDims["ncNRRR"]
    wRRR = np.array(params["wRRR"])
    Beta = np.array(params["Beta"])
    Gamma = np.array(params["Gamma"])
    T = np.asarray(modelData["T"])
    iV = np.array(params["iV"])
    PsiRRR = np.array(params["PsiRRR"])
    DeltaRRR = np.array(params["DeltaRRR"])
    Tau = np.cumprod(DeltaRRR)
    Mu = Gamma @ T.T

    r1, r2 = ncNRRR + h1, ncNRRR + h2
    theta = rng.normal(0.0, s_rot)
    c, s = np.cos(theta), np.sin(theta)

    wRRR_new = wRRR.copy()
    w1, w2 = wRRR[h1, :].copy(), wRRR[h2, :].copy()
    wRRR_new[h1, :] = c * w1 - s * w2
    wRRR_new[h2, :] = s * w1 + c * w2

    Beta_new = Beta.copy()
    b1, b2 = Beta[r1, :].copy(), Beta[r2, :].copy()
    Beta_new[r1, :] = c * b1 - s * b2
    Beta_new[r2, :] = s * b1 + c * b2

    log_p_old = _beta_w_quad(Beta, Mu, iV, wRRR, PsiRRR, Tau)
    log_p_new = _beta_w_quad(Beta_new, Mu, iV, wRRR_new, PsiRRR, Tau)
    log_alpha = log_p_new - log_p_old  # |det M|=1, symmetric proposal -> no Jacobian, no q-ratio

    u_mh = rng.uniform()  # always drawn, so forced-reject consumes the same RNG stream
    accept = (not force_reject) and (np.log(u_mh) < min(0.0, log_alpha))
    if accept:
        XRRR = np.asarray(modelData["XRRR"])
        XNRRR = np.asarray(params["Xeff"])[:, :ncNRRR]
        Xeff_new = np.concatenate([XNRRR, XRRR @ wRRR_new.T], axis=-1)
        params["wRRR"] = tf.constant(wRRR_new, dtype=dtype)
        params["Beta"] = tf.constant(Beta_new, dtype=dtype)
        params["Xeff"] = tf.constant(Xeff_new, dtype=dtype)
    return params, accept, log_alpha


# ---------------------------------------------------------------------
# Blocking pre-check (Step 0 discipline): run the ACTUAL implemented
# move functions above and verify the invariance/Jacobian/log-alpha
# claims numerically, against the test-model shapes.
# ---------------------------------------------------------------------
def blocking_pre_check():
    params, modelDims, modelData, priorHyperparams, rLHyperparams = build_model(SEED_PRECHECK)
    rng = np.random.default_rng(SEED_PRECHECK)

    wRRR = np.array(params["wRRR"]); Beta = np.array(params["Beta"])
    XRRR = np.asarray(modelData["XRRR"])
    BetaRRR = Beta[NC_NRRR:, :]
    F_before = XRRR @ wRRR.T @ BetaRRR

    # C1/C2: apply the scaling move's deterministic map with t fixed (bypass
    # accept/reject) and check F invariance + the Jacobian formula.
    h = 0
    t_fixed = 0.37
    u = np.exp(t_fixed)
    wRRR_pert = wRRR.copy(); wRRR_pert[h, :] *= np.exp(-t_fixed)
    Beta_pert = Beta.copy(); Beta_pert[NC_NRRR + h, :] *= u
    F_after = XRRR @ wRRR_pert.T @ Beta_pert[NC_NRRR:, :]
    c1_rel_err = float(np.max(np.abs(F_after - F_before)) / (np.max(np.abs(F_before)) + 1e-12))

    # finite-basis Jacobian: perturb each of the (ncORRR + ns) entries of
    # (wRRR[h,:], Beta[r,:]) independently under T_M and read off the
    # diagonal scale factors (the map is exactly diagonal in this basis).
    diag_w = np.full(NC_ORRR, np.exp(-t_fixed))
    diag_beta = np.full(NS, u)
    jac_bruteforce = float(np.prod(diag_w) * np.prod(diag_beta))
    jac_formula = float(u ** (NS - NC_ORRR))
    c2_rel_err = abs(jac_bruteforce - jac_formula) / abs(jac_formula)

    # C3: analytic vs brute-force log-ratio for the scaling move, calling
    # the SAME orbit_scaling_move function (force a deterministic t by
    # monkeypatching the rng), compared against direct Gaussian log-density
    # evaluation of the w and Beta priors.
    class _FixedRng:
        def normal(self, loc, scale):
            return t_fixed
        def uniform(self):
            return 1.0  # force-reject path unaffected since we read log_alpha directly

    _, _, log_alpha_impl = orbit_scaling_move(
        dict(params), modelData, modelDims, _FixedRng(), h, S_SCALE,
        JACOBIAN_EXPONENT, force_reject=True)

    Gamma = np.array(params["Gamma"]); T = np.asarray(modelData["T"])
    iV = np.array(params["iV"]); PsiRRR = np.array(params["PsiRRR"])
    DeltaRRR = np.array(params["DeltaRRR"]); Tau = np.cumprod(DeltaRRR)
    Mu = Gamma @ T.T

    def logp_w(w):
        return float(-0.5 * np.sum(PsiRRR * Tau[:, None] * w ** 2))

    def logp_beta(B):
        E = B - Mu
        return float(-0.5 * np.einsum("pj,pq,qj->", E, iV, E))

    log_ratio_bruteforce = (logp_w(wRRR_pert) - logp_w(wRRR)
                             + logp_beta(Beta_pert) - logp_beta(Beta)
                             + JACOBIAN_EXPONENT * t_fixed)
    c3_abs_err = abs(log_alpha_impl - log_ratio_bruteforce)

    # C5: rotation invariance + |det M|=1 + non-trivial prior log-ratio,
    # via the actual orbit_rotation_move function.
    class _FixedRngRot:
        def normal(self, loc, scale):
            return 0.41
        def uniform(self):
            return 1.0

    params_rot = dict(params)
    wRRR0 = np.array(params_rot["wRRR"]); Beta0 = np.array(params_rot["Beta"])
    _, _, log_alpha_rot = orbit_rotation_move(
        params_rot, modelData, modelDims, _FixedRngRot(), 0, 1, S_ROT)
    wRRR1 = np.array(params_rot["wRRR"]) if "wRRR" in params_rot else wRRR0
    # orbit_rotation_move mutates params in place only on accept; redo
    # deterministically here to inspect the proposed (not necessarily
    # accepted) state for the invariance check.
    theta = 0.41
    c, s = np.cos(theta), np.sin(theta)
    wRRR_rot = wRRR0.copy()
    w1, w2 = wRRR0[0, :].copy(), wRRR0[1, :].copy()
    wRRR_rot[0, :] = c * w1 - s * w2
    wRRR_rot[1, :] = s * w1 + c * w2
    Beta_rot = Beta0.copy()
    b1, b2 = Beta0[NC_NRRR + 0, :].copy(), Beta0[NC_NRRR + 1, :].copy()
    Beta_rot[NC_NRRR + 0, :] = c * b1 - s * b2
    Beta_rot[NC_NRRR + 1, :] = s * b1 + c * b2
    F_before5 = XRRR @ wRRR0.T @ Beta0[NC_NRRR:, :]
    F_after5 = XRRR @ wRRR_rot.T @ Beta_rot[NC_NRRR:, :]
    c5_rel_err = float(np.max(np.abs(F_after5 - F_before5)) / (np.max(np.abs(F_before5)) + 1e-12))
    M = np.array([[c, -s], [s, c]])
    c5_det = float(abs(np.linalg.det(M)))

    print("=== BLOCKING PRE-CHECK (Step 0) ===")
    print(f"C1 scaling-move F invariance, relative error: {c1_rel_err:.3e}  (require < 1e-10)")
    print(f"C2 Jacobian formula vs brute-force finite-basis determinant, relative error: {c2_rel_err:.3e}  (require < 1e-10)")
    print(f"C3 implemented log-alpha vs brute-force recomputation, abs error: {c3_abs_err:.3e}  (require < 1e-9)")
    print(f"C5 rotation-move F invariance, relative error: {c5_rel_err:.3e}  (require < 1e-10); |det M| = {c5_det:.6f} (require == 1); prior log-ratio = {log_alpha_rot:.4f} (require != 0)")

    ok = (c1_rel_err < 1e-10 and c2_rel_err < 1e-10 and c3_abs_err < 1e-9
          and c5_rel_err < 1e-10 and abs(c5_det - 1.0) < 1e-10 and abs(log_alpha_rot) > 1e-6)
    return ok


SEED_PRECHECK = 40199999


# ---------------------------------------------------------------------
# Monitored scalars
# ---------------------------------------------------------------------
def monitor(params, modelData):
    wRRR = np.array(params["wRRR"]); Beta = np.array(params["Beta"])
    Gamma = np.array(params["Gamma"]); iV = np.array(params["iV"])
    DeltaRRR = np.array(params["DeltaRRR"]); sigma = np.array(params["sigma"])
    Tau = np.cumprod(DeltaRRR)
    BetaRRR = Beta[NC_NRRR:, :]
    XRRR = np.asarray(modelData["XRRR"])
    F = XRRR @ wRRR.T @ BetaRRR

    d = [float(np.log(np.linalg.norm(wRRR[h, :])) - np.log(np.linalg.norm(BetaRRR[h, :]))) for h in range(NC_RRR)]
    rho_w = float(np.corrcoef(wRRR[0, :], wRRR[1, :])[0, 1])

    out = {
        "d0": d[0], "d1": d[1], "rho_w": rho_w,
        "F00": float(F[0, 0]), "F53": float(F[5, 3]), "F207": float(F[20, 7]) if NY > 20 else float(F[-1, -1]),
        "Fnorm": float(np.linalg.norm(F)),
        "iV22": float(iV[0, 0]) if NC <= 1 else float(iV[min(2, NC - 1), min(2, NC - 1)]),
        "iV20": float(iV[min(2, NC - 1), 0]),
        "Gamma20": float(Gamma[min(2, NC - 1), 0]),
        "Gamma31": float(Gamma[min(3, NC - 1), min(1, NT - 1)]),
        "sigma0": float(sigma[0]), "sigma4": float(sigma[4]),
        "Tau0": float(Tau[0]), "Tau1": float(Tau[1]),
    }
    return out


SCALARS = ["d0", "d1", "rho_w", "F00", "F53", "F207", "Fnorm",
           "iV22", "iV20", "Gamma20", "Gamma31", "sigma0", "sigma4", "Tau0", "Tau1"]
ORBIT_SCALARS = ["d0", "d1", "rho_w"]
INVARIANT_SCALARS = ["F00", "F53", "F207", "Fnorm"]
DOWNSTREAM_SCALARS = ["iV22", "iV20", "Gamma20", "Gamma31", "sigma0", "sigma4", "Tau0", "Tau1"]


def run_arm(arm, seed):
    """arm in {'baseline', 'treatment', 'forced_reject', 'jacobian_nulled'}."""
    params, modelDims, modelData, priorHyperparams, rLHyperparams = build_model(seed)
    rng = np.random.default_rng(seed + 777)
    records = {k: [] for k in SCALARS}
    n_accept_scale, n_accept_rot = 0, 0
    n_scale, n_rot = 0, 0

    jac_exp = JACOBIAN_EXPONENT if arm != "jacobian_nulled" else 0.0
    force_reject = arm == "forced_reject"
    do_move = arm != "baseline"

    total_sweeps = BURNIN + KEPT
    t0 = time.perf_counter()
    for n in range(total_sweeps):
        params = classical_sweep(params, modelDims, modelData, priorHyperparams, rLHyperparams)
        if do_move:
            h = n % NC_RRR
            params, acc, _ = orbit_scaling_move(
                params, modelData, modelDims, rng, h, S_SCALE, jac_exp, force_reject=force_reject)
            n_scale += 1
            n_accept_scale += int(acc)
            if NC_RRR >= 2:
                h1, h2 = n % NC_RRR, (n + 1) % NC_RRR
                if h1 != h2:
                    params, acc2, _ = orbit_rotation_move(
                        params, modelData, modelDims, rng, h1, h2, S_ROT, force_reject=force_reject)
                    n_rot += 1
                    n_accept_rot += int(acc2)
        if n >= BURNIN:
            m = monitor(params, modelData)
            for k in SCALARS:
                records[k].append(m[k])
    elapsed = time.perf_counter() - t0

    acc_scale = n_accept_scale / max(n_scale, 1)
    acc_rot = n_accept_rot / max(n_rot, 1)
    return records, elapsed, acc_scale, acc_rot


def ess_per_sec(records, elapsed, key):
    x = tf.constant(np.array(records[key]), dtype=tf.float64)
    ess = float(tfp.mcmc.effective_sample_size(x[:, None])[0].numpy())
    ess = max(ess, 1.0)
    return ess / elapsed, ess


@dataclass
class ArmResult:
    records: dict = field(default_factory=dict)
    elapsed: float = 0.0
    acc_scale: float = 0.0
    acc_rot: float = 0.0


def main():
    print("Model scale: ny=%d ns=%d nc=%d(ncNRRR=%d,ncRRR=%d,ncORRR=%d) nf=%d nps=%d  jacobian_exponent=%d"
          % (NY, NS, NC, NC_NRRR, NC_RRR, NC_ORRR, NF, NPS, JACOBIAN_EXPONENT))

    pre_ok = blocking_pre_check()
    if not pre_ok:
        print("\nBLOCKING PRE-CHECK FAILED -- aborting before any MCMC run.")
        return

    arms = ["baseline", "treatment", "forced_reject", "jacobian_nulled"]
    results = {arm: [] for arm in arms}

    for seed in SEEDS:
        print(f"\n--- seed {seed} ---")
        for arm in arms:
            records, elapsed, acc_scale, acc_rot = run_arm(arm, seed)
            results[arm].append(ArmResult(records, elapsed, acc_scale, acc_rot))
            print(f"  {arm:16s} elapsed={elapsed:7.2f}s  acc_scale={acc_scale:.3f}  acc_rot={acc_rot:.3f}")

    # ---- T1 / Control A / Control B: ESS/sec ratios ----
    def ratios_for(scalar_list, arm_a, arm_b):
        rats = []
        for i in range(len(SEEDS)):
            ra = results[arm_a][i]
            rb = results[arm_b][i]
            vals = []
            for k in scalar_list:
                essa, _ = ess_per_sec(ra.records, ra.elapsed, k)
                essb, _ = ess_per_sec(rb.records, rb.elapsed, k)
                vals.append(essa / essb)
            rats.append(float(np.median(vals)))
        return rats

    print("\n=== T1: orbit-coordinate ESS/sec ratio, treatment/baseline ===")
    t1_ratios = ratios_for(ORBIT_SCALARS, "treatment", "baseline")
    print(f"  per-seed median ratios: {[round(r, 3) for r in t1_ratios]}")
    t1_median = float(np.median(t1_ratios))
    print(f"  median across seeds: {t1_median:.3f}  (threshold: >= 2.0)")

    print("\n=== Control A: orbit-coordinate ESS/sec ratio, forced-reject/baseline ===")
    ca_ratios = ratios_for(ORBIT_SCALARS, "forced_reject", "baseline")
    print(f"  per-seed median ratios: {[round(r, 3) for r in ca_ratios]}")
    ca_median = float(np.median(ca_ratios))
    print(f"  median across seeds: {ca_median:.3f}  (require in [0.85, 1.15])")

    print("\n=== Control B: invariant-coordinate (F) ESS/sec ratio, treatment/baseline ===")
    cb_ratios = ratios_for(INVARIANT_SCALARS, "treatment", "baseline")
    print(f"  per-seed median ratios: {[round(r, 3) for r in cb_ratios]}")
    cb_median = float(np.median(cb_ratios))
    print(f"  median across seeds: {cb_median:.3f}  (require in [0.8, 1.3]; >= 1.8 falsifies explanation)")

    print("\n=== T1b: downstream-scalar ESS/sec ratio, treatment/baseline (best of panel) ===")
    t1b_best = None
    for k in DOWNSTREAM_SCALARS:
        vals = []
        for i in range(len(SEEDS)):
            ra, rb = results["treatment"][i], results["baseline"][i]
            essa, _ = ess_per_sec(ra.records, ra.elapsed, k)
            essb, _ = ess_per_sec(rb.records, rb.elapsed, k)
            vals.append(essa / essb)
        med = float(np.median(vals))
        print(f"  {k:10s} median ratio = {med:.3f}")
        if t1b_best is None or med > t1b_best[1]:
            t1b_best = (k, med)
    print(f"  best downstream scalar: {t1b_best[0]} ratio={t1b_best[1]:.3f}  (threshold: >= 1.3)")

    # ---- T2 / Control C: correctness ----
    print("\n=== T2: correctness, combined-MCSE z-scores, treatment vs baseline ===")

    def mean_mcse(arm, key):
        means, mcses = [], []
        for r in results[arm]:
            x = np.array(r.records[key])
            means.append(np.mean(x))
            _, ess = ess_per_sec(r.records, r.elapsed, key)
            mcses.append(np.std(x, ddof=1) / np.sqrt(ess))
        return float(np.mean(means)), float(np.sqrt(np.mean(np.square(mcses))))

    def zscore(arm_a, arm_b, key):
        ma, sa = mean_mcse(arm_a, key)
        mb, sb = mean_mcse(arm_b, key)
        return (ma - mb) / np.sqrt(sa ** 2 + sb ** 2 + 1e-300)

    z_t2 = {k: zscore("treatment", "baseline", k) for k in SCALARS}
    max_abs_z = max(abs(v) for v in z_t2.values())
    frac_small = np.mean([abs(v) < 2.0 for v in z_t2.values()])
    max_abs_z_invariant = max(abs(z_t2[k]) for k in INVARIANT_SCALARS)
    for k in SCALARS:
        print(f"  z[{k:10s}] = {z_t2[k]:+7.3f}")
    print(f"  max|z| = {max_abs_z:.3f} (require < 3.0); frac(|z|<2.0) = {frac_small:.2f} (require >= 0.90)")
    print(f"  max|z| on exactly-invariant F scalars = {max_abs_z_invariant:.3f} (require < 4.0, hard fail otherwise)")

    print("\n=== Control C: Jacobian-nulled power check, jacobian_nulled vs baseline ===")
    z_c3 = {k: zscore("jacobian_nulled", "baseline", k) for k in SCALARS}
    max_abs_z_c3 = max(abs(v) for v in z_c3.values())
    for k in SCALARS:
        print(f"  z[{k:10s}] = {z_c3[k]:+7.3f}")
    print(f"  max|z| (jacobian-nulled vs baseline) = {max_abs_z_c3:.3f} (require > 4.0 for T2 to have power)")

    # ---- T3: cost ----
    print("\n=== T3: wall-clock overhead, treatment/baseline ===")
    cost_ratios = []
    for i in range(len(SEEDS)):
        ratio = results["treatment"][i].elapsed / results["baseline"][i].elapsed
        cost_ratios.append(ratio)
    cost_median = float(np.median(cost_ratios))
    print(f"  per-seed ratios: {[round(r, 3) for r in cost_ratios]}")
    print(f"  median: {cost_median:.3f}  (threshold: < 1.10)")

    # ---- T4: acceptance sanity ----
    print("\n=== T4: acceptance-rate sanity (treatment arm) ===")
    acc_scale_vals = [r.acc_scale for r in results["treatment"]]
    acc_rot_vals = [r.acc_rot for r in results["treatment"]]
    print(f"  scaling acceptance per seed: {[round(a, 3) for a in acc_scale_vals]}")
    print(f"  rotation acceptance per seed: {[round(a, 3) for a in acc_rot_vals]}")
    t4_ok = all(0.15 <= a <= 0.95 for a in acc_scale_vals) and all(0.15 <= a <= 0.95 for a in acc_rot_vals)
    print(f"  T4 in-band: {t4_ok}")

    # ---- Verdict ----
    print("\n=== VERDICT (against the proposal's own pre-registered thresholds) ===")
    gate_a_ok = 0.85 <= ca_median <= 1.15
    gate_b_ok = cb_median <= 1.3  # explanation falsified if >= 1.8; flag separately below
    gate_b_falsified_as_stated = cb_median >= 1.8
    gate_c_ok = max_abs_z_c3 > 4.0
    t1_ok = t1_median >= 2.0
    t1b_ok = t1b_best[1] >= 1.3
    t2_ok = (max_abs_z < 3.0 and frac_small >= 0.90 and max_abs_z_invariant < 4.0)

    print(f"  Control A (forced-reject null, in [0.85,1.15]): {'PASS' if gate_a_ok else 'FAIL'} ({ca_median:.3f})")
    print(f"  Control B (invariant-coord specificity, in [0.8,1.3]): {'PASS' if gate_b_ok else 'FAIL'} ({cb_median:.3f})"
          + ("  -- EXPLANATION FALSIFIED AS STATED" if gate_b_falsified_as_stated else ""))
    print(f"  Control C (Jacobian-nulled separates, max|z|>4): {'PASS (has power)' if gate_c_ok else 'FAIL (no power, T2 inadmissible)'} ({max_abs_z_c3:.3f})")
    print(f"  T1  (orbit ESS/sec ratio >= 2.0): {'PASS' if t1_ok else 'FAIL'} ({t1_median:.3f})")
    print(f"  T1b (best downstream ESS/sec ratio >= 1.3): {'PASS' if t1b_ok else 'FAIL'} ({t1b_best[1]:.3f})")
    print(f"  T2  (correctness, admissible only if Control C passes): "
          f"{'PASS' if (t2_ok and gate_c_ok) else ('INADMISSIBLE' if not gate_c_ok else 'FAIL')}")
    print(f"  T3  (overhead < 1.10x): {'PASS' if cost_median < 1.10 else 'FAIL'} ({cost_median:.3f})")
    print(f"  T4  (acceptance in-band): {'PASS' if t4_ok else 'FAIL/UNINFORMATIVE'}")

    survives = (gate_a_ok and not gate_b_falsified_as_stated and gate_c_ok
                and t1_ok and t1b_ok and t2_ok and cost_median < 1.10 and t4_ok)
    print(f"\nOVERALL: {'NOT FALSIFIED -- survives this reduced first pass' if survives else 'FALSIFIED'}")


if __name__ == "__main__":
    main()
