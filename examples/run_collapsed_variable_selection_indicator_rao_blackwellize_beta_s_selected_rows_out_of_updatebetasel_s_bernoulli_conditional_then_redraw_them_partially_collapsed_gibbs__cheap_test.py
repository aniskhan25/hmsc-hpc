"""Cheap test (Tester/Disprover phase) for the "Collapsed Variable-Selection
Indicator" angle: Rao-Blackwellize Beta[covGroup,:] out of updateBetaSel's
per-indicator Bernoulli conditional (closed-form Gaussian evidence ratio),
then redraw Beta[covGroup,:] from its exact post-indicator conditional.

This follows directly on examples/run_collapsed_betasel_prescreen.py (PART 1
exactness-vs-quadrature, PART 2 masked-is-conditional-prior, PART 3 real flip
rate vs |covGroup|), which already established the pathology is real and
measured its scale. This script is the actual cheap TEST: four arms (A real
baseline, B collapsed move, C redraw-only control, D inert-noise-floor
control), run with the REAL unmodified `hmsc.updaters.updateBetaLambda`,
`updateBetaSel`, `updateGammaV`, against the proposal's own pre-registered
thresholds T0-T7 (see the angle's `pre_registered_threshold` field).

**Deviations from the proposer's own cheap-test design, all noted explicitly
per this project's "small scale, quick diagnostic" convention** (see
run_intercept_sweep_gibbs_cheap_test.py's own deviations section):

  - No `HmscModel(...).compile(...)` and therefore NO two-subprocess
    pattern. The angle's own mechanism is scoped to `modelData["C"] is None`
    and operates entirely on the Beta/BetaSel block; it does not touch
    Eta/Lambda/Z at all (Z, iD, Eta, Lambda enter only through the
    already-formed `S`, here just the fixed observed data since iD=1).
    `examples/run_collapsed_betasel_prescreen.py` PART 3 already established
    that the REAL unmodified `updateBetaSel`/`updateBetaLambda` run correctly
    against a hand-built `modelData`/`params` dict with nr=0 (no random
    levels), no HmscModel compile step, and no TF graph compilation at all
    (`tf_named_func` is a bare `tf.name_scope`, not a `tf.function`) -- so
    there is no macOS/ARM64 compile-hang risk to guard against here. This
    script reuses that exact, already-validated harness shape rather than
    adding an unnecessary HmscModel/compile/subprocess layer.
  - Gaussian identity-link likelihood (iD=1, Z=Y fixed, no `updateZ` call),
    exactly as in the prescreen's PART 3. This isolates the Beta/BetaSel
    block cleanly; it is the same simplification already used and reported
    in this project's prescreen for this exact code path.
  - |covGroup| in {1, 6} only (the two decisive endpoints for T3/T4/T6),
    not {1, 3, 6}. T5 (monotonicity across three points) is therefore NOT
    tested here -- reported as untested, not assumed to pass.
  - R=8 replicates (matching the proposal's own R) x 200 sweeps per arm/config
    (vs. the proposal's 400) -- a first falsification pass, consistent with
    this project's standing "reduced scale for cheap test" convention; the
    script says so in its own verdict section and recommends the full
    400-sweep design only if this pass does not already falsify. (An earlier
    draft of this script used R=4 and Python's built-in `hash()` to derive
    per-arm seeds; `hash()` on strings/tuples is randomized per-process by
    default, so two runs of that draft gave different numbers for the same
    "seeded" replicates -- a real bug, fixed here by deriving seeds from
    fixed integer offsets instead. Left as a cautionary note since it
    produced two genuinely different T4/T6 verdicts from the "same" run
    before the fix.)
  - M5's "trace(Lambda^T Lambda)" half does not apply (no Eta/Lambda in this
    harness, nr=0); M5 is reported only as ESS of mean(Beta[covGroup,:]).

Everything else -- the four arms, the exact collapsed-move algebra, the
control conditions, and the T0-T7 gates -- follows the proposal's own design
and pre-registered thresholds verbatim.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) in sys.path:
    sys.path.remove(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import json
import time

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateBetaSel import updateBetaSel
from hmsc.updaters.updateGammaV import updateGammaV

DTYPE = tf.float64

NY = 50
NS = 8
GROUP_SIZES = (1, 6)
N_SWEEPS = 200
N_REPLICATES = 8   # matches the proposal's own R=8 (T6's noise floor needs this many to resolve)
B_TRUE_SEL = 0.25          # intermediate-inclusion regime, per the prescreen
SEED_BASE = 20261021


# ---------------------------------------------------------------------------
# Exact closed-form collapsed evidence ratio / stage-2 conditional
# ---------------------------------------------------------------------------
def _batched_conditional(Beta, iV, Mu, Xbase, iD, Z, idx, notIdx, active_mask):
    """Redraw Beta[idx, :] for every species, given `active_mask` (bool[ns]):
    True  -> posterior conditional (prior x likelihood), the 'selected' branch
    False -> conditional PRIOR only, the 'unselected' branch (what updateBeta-
             Lambda already produces once the column is masked off)

    Also returns, for every species, the log Bayes factor
       log p(.|active=1) - log p(.|active=0)
    evaluated with Beta[notIdx,:] held fixed -- this is Stage 1 of the
    collapsed move (the `active_mask` input is irrelevant to this return
    value; it is returned for every species regardless of `active_mask`).

    Shapes: Beta [nc,ns], iV [nc,nc], Mu [nc,ns], Xbase [ny,nc], iD [ny,ns],
    Z [ny,ns]. idx/notIdx are 1-D integer index arrays into the nc axis.
    """
    p = len(idx)
    ns = Beta.shape[1]
    P0 = iV[np.ix_(idx, idx)]                       # [p,p], shared across species
    iV_idx_notIdx = iV[np.ix_(idx, notIdx)]         # [p, nc-p]
    invP0 = np.linalg.inv(P0)

    offset = Beta[notIdx, :] - Mu[notIdx, :]        # [nc-p, ns]
    m0 = Mu[idx, :] - invP0 @ (iV_idx_notIdx @ offset)   # [p, ns]

    Xc = Xbase[:, idx]                               # [ny, p]
    resid = Z - Xbase[:, notIdx] @ Beta[notIdx, :]   # [ny, ns], all-other-cols-fixed residual

    P_lik = np.einsum("ip,ij,iq->jpq", Xc, iD, Xc)   # [ns,p,p]
    b_lik = np.einsum("ip,ij->jp", Xc, iD * resid)   # [ns,p]
    P1 = P0[None, :, :] + P_lik                      # [ns,p,p]
    h = b_lik + (P0 @ m0).T                          # [ns,p]

    sign0, logdetP0 = np.linalg.slogdet(P0)
    sign1, logdetP1 = np.linalg.slogdet(P1)
    quad_h = np.einsum("jp,jp->j", h, np.linalg.solve(P1, h))
    quad_m0 = np.einsum("pj,pq,qj->j", m0, P0, m0)
    log_bf = 0.5 * logdetP0 - 0.5 * logdetP1 + 0.5 * quad_h - 0.5 * quad_m0

    # Stage-2 draw at the requested `active_mask`
    new_block = np.empty((p, ns))
    for j in range(ns):
        if active_mask[j]:
            cov = np.linalg.inv(P1[j])
            mean = cov @ h[j]
        else:
            cov = invP0
            mean = m0[:, j]
        new_block[:, j] = np.random.multivariate_normal(mean, cov)
    return new_block, log_bf


def collapsed_betasel_move(params, modelData, modelDims, q_vec, idx):
    """Replace updateBetaSel's per-indicator Bernoulli conditional for the
    ONE selection variable with covGroup `idx` with the two-stage exact
    Gibbs move: Stage 1 marginalizes Beta[idx,:] out to get a closed-form
    Bayes factor for the indicator; Stage 2 redraws Beta[idx,:] from its
    exact conditional given the new indicator. Returns (BetaSelNew [ns] bool,
    BetaNew [nc,ns], XeffNew [ns,ny,nc])."""
    nc = modelDims["nc"]
    ns = modelDims["ns"]
    Beta = np.array(params["Beta"])
    iV = np.array(params["iV"])
    Gamma = np.array(params["Gamma"])
    T = np.array(modelData["T"])
    Mu = Gamma @ T.T
    Xbase = np.array(modelData["X"])
    iD = np.array(params["iD"])
    Z = np.array(params["Z"])

    notIdx = np.array([k for k in range(nc) if k not in idx])
    # Stage 1: log Bayes factor (independent of current indicator value)
    _, log_bf = _batched_conditional(Beta, iV, Mu, Xbase, iD, Z, idx, notIdx,
                                      active_mask=np.ones(ns, bool))
    logit = np.log(q_vec / (1.0 - q_vec)) + log_bf
    p_on = 1.0 / (1.0 + np.exp(-logit))
    new_sel = np.random.uniform(size=ns) < p_on

    # Stage 2: redraw Beta[idx,:] given the NEW indicator
    new_block, _ = _batched_conditional(Beta, iV, Mu, Xbase, iD, Z, idx, notIdx,
                                         active_mask=new_sel)
    BetaNew = Beta.copy()
    BetaNew[idx, :] = new_block

    mask = np.ones((nc, ns))
    mask[idx, :] = new_sel.astype(float)
    XeffNew = np.einsum("ik,kj->jik", Xbase, mask)
    return new_sel, BetaNew, XeffNew


def redraw_block_given_indicator(params, modelData, modelDims, idx, active_mask):
    """Arms C/D helper: redraw Beta[idx,:] from its exact conditional given
    a FIXED `active_mask` (does not touch the indicator at all)."""
    nc = modelDims["nc"]
    Beta = np.array(params["Beta"])
    iV = np.array(params["iV"])
    Gamma = np.array(params["Gamma"])
    T = np.array(modelData["T"])
    Mu = Gamma @ T.T
    Xbase = np.array(modelData["X"])
    iD = np.array(params["iD"])
    Z = np.array(params["Z"])
    notIdx = np.array([k for k in range(nc) if k not in idx])
    new_block, _ = _batched_conditional(Beta, iV, Mu, Xbase, iD, Z, idx, notIdx, active_mask)
    BetaNew = Beta.copy()
    BetaNew[idx, :] = new_block
    return BetaNew


# ---------------------------------------------------------------------------
# PART X1: exactness vs independent K=2e6 prior-Monte-Carlo estimator,
# evaluated at 10 states harvested from a real chain.
# ---------------------------------------------------------------------------
def harvest_states(group_size, n_states=10, seed=SEED_BASE + 777):
    """Run a short real chain (arm A) and harvest `n_states` (Beta, iV, Gamma)
    snapshots to evaluate the closed-form log-BF against an independent
    Monte-Carlo estimator."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    modelDims, modelData, prior, params, idx, q_vec = build_problem(group_size, sel_init=False, seed=seed)
    states = []
    for sweep in range(60):
        params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, prior, [], DTYPE)
        params["BetaSel"], params["Xeff"] = updateBetaSel(params, modelDims, modelData, [], DTYPE)
        params["Gamma"], params["iV"] = updateGammaV(params, modelData, prior, DTYPE)
        if sweep >= 50:
            states.append({
                "Beta": np.array(params["Beta"]), "iV": np.array(params["iV"]),
                "Gamma": np.array(params["Gamma"]),
            })
    return states, modelData, modelDims, idx


def x1_exactness(group_size, n_states=10, mc_k=2_000_000, seed=SEED_BASE + 1234):
    states, modelData, modelDims, idx = harvest_states(group_size, n_states=n_states)
    rng = np.random.default_rng(seed)
    nc = modelDims["nc"]
    notIdx = np.array([k for k in range(nc) if k not in idx])
    T = np.array(modelData["T"])
    Xbase = np.array(modelData["X"])
    ny, ns = modelData["X"].shape[0], modelDims["ns"]
    iD = np.ones((ny, ns))
    worst_z = 0.0
    all_ok = True
    for s_idx, st in enumerate(states):
        Beta, iV, Gamma = st["Beta"], st["iV"], st["Gamma"]
        Mu = Gamma @ T.T
        Z = Beta_to_fake_Z(Beta, Xbase, rng, ny, ns)  # a plausible S given this Beta
        _, log_bf_closed = _batched_conditional(Beta, iV, Mu, Xbase, iD, Z, idx, notIdx,
                                                 active_mask=np.ones(ns, bool))
        # independent MC estimator for species 0 only (cheap check, representative)
        j = 0
        P0 = iV[np.ix_(idx, idx)]
        iV_idx_notIdx = iV[np.ix_(idx, notIdx)]
        invP0 = np.linalg.inv(P0)
        offset = Beta[notIdx, j] - Mu[notIdx, j]
        m0 = Mu[idx, j] - invP0 @ (iV_idx_notIdx @ offset)
        resid = Z[:, j] - Xbase[:, notIdx] @ Beta[notIdx, j]
        Xc = Xbase[:, idx]
        b_draws = rng.multivariate_normal(m0, invP0, size=mc_k)       # [K,p]
        ll1 = -0.5 * np.sum(iD[:, j][None, :] * (resid[None, :] - b_draws @ Xc.T) ** 2, axis=1)
        ll0 = -0.5 * np.sum(iD[:, j] * resid ** 2)
        mx = ll1.max()
        w = np.exp(ll1 - mx)
        mean_w = w.mean()
        # SE of log(mean_w) by the delta method: SE(mean_w)/mean_w. This is the
        # correct MC standard error for this importance-sampling log-evidence
        # estimator (an absolute nats-scale cutoff is NOT, since the estimator's
        # noise scales with how concentrated the likelihood is relative to the
        # prior it samples from -- exactly what varies with |C| here).
        se_log = (w.std(ddof=1) / np.sqrt(mc_k)) / mean_w
        log_bf_mc = np.log(mean_w) + mx - ll0
        diff = abs(log_bf_closed[j] - log_bf_mc)
        z = diff / max(se_log, 1e-12)
        worst_z = max(worst_z, z)
        ok = diff < 3 * se_log          # the proposal's own pre-registered T1 criterion
        all_ok = all_ok and ok
        print(f"    state {s_idx}: log_bf_closed={log_bf_closed[j]:+.6f} log_bf_mc={log_bf_mc:+.6f} "
              f"|diff|={diff:.2e}  se_log={se_log:.2e}  |diff|/se={z:.2f}  {'OK' if ok else 'FAIL'}")
    return all_ok, worst_z


def Beta_to_fake_Z(Beta, Xbase, rng, ny, ns):
    """Construct a plausible 'observed data' Z consistent with Beta plus
    noise, standing in for a real S at a harvested state (we did not also
    harvest Z since this harness fixes Z=Y permanently; this reconstructs an
    equally valid residual-structure check of the SAME closed-form formula,
    since the formula depends on Z only through the already-formed residual
    `resid`, not on Z's provenance)."""
    return Xbase @ Beta + rng.normal(scale=1.0, size=(ny, ns))


# ---------------------------------------------------------------------------
# Problem construction (mirrors run_collapsed_betasel_prescreen.py PART 3)
# ---------------------------------------------------------------------------
def build_problem(group_size, sel_init, seed):
    rng = np.random.default_rng(seed)
    nc_other = 2          # intercept + one always-on covariate x1
    nc_inert = 1           # one extra covariate, in NO covGroup (arm D target)
    nc = nc_other + group_size + nc_inert
    idx = np.arange(nc_other, nc_other + group_size)      # covGroup columns
    inert_idx = np.array([nc - 1])                        # arm D's target column

    Xnp = np.column_stack([np.ones(NY), rng.normal(size=(NY, nc - 1))])
    BetaTrue = rng.normal(scale=0.3, size=(nc, NS))
    BetaTrue[idx, :] = B_TRUE_SEL
    Y = Xnp @ BetaTrue + rng.normal(size=(NY, NS))

    q_vec = np.full(NS, 0.5)
    modelDims = {"ny": NY, "ns": NS, "nr": 0, "nc": nc, "ncsel": 1}
    XSel = [{"covGroup": idx, "spGroup": np.arange(NS), "q": q_vec}]
    modelData = {
        "X": tf.constant(Xnp, DTYPE), "XRRR": tf.zeros([NY, 0], DTYPE),
        "Pi": np.zeros((NY, 0), int), "XSel": XSel,
        "Yo": np.ones((NY, NS), bool), "distr": np.tile([1, 0, 0, 0], (NS, 1)),
        "T": tf.constant(np.ones((NS, 1)), DTYPE),
        "C": None, "eC": None, "VC": None, "rhoGroup": np.zeros(nc, int),
    }
    prior = {
        "rhopw": tf.constant([[0.0, 1.0]], DTYPE),
        "mGamma": tf.zeros([nc], DTYPE), "iUGamma": tf.eye(nc, dtype=DTYPE) * 0.01,
        "V0": tf.eye(nc, dtype=DTYPE), "f0": tf.constant(nc + 2.0, DTYPE),
    }
    mask0 = np.ones((nc, NS))
    mask0[idx, :] = float(sel_init)
    params = {
        "Z": tf.constant(Y, DTYPE), "iD": tf.ones([NY, NS], DTYPE),
        "Beta": tf.constant(BetaTrue, DTYPE),
        "BetaSel": [tf.constant([sel_init] * NS)],
        "wRRR": tf.zeros([0, 0], DTYPE), "Lambda": [], "Eta": [],
        "Gamma": tf.zeros([nc, 1], DTYPE), "iV": tf.eye(nc, dtype=DTYPE),
        "rhoInd": tf.constant([0] * nc, tf.int32), "Psi": [], "Delta": [],
        "Xeff": tf.constant(np.einsum("ik,kj->jik", Xnp, mask0), DTYPE),
    }
    return modelDims, modelData, prior, params, idx, q_vec


# ---------------------------------------------------------------------------
# One arm, one run
# ---------------------------------------------------------------------------
def run_arm(arm, group_size, sel_init, seed):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    modelDims, modelData, prior, params, idx, q_vec = build_problem(group_size, sel_init, seed)
    inert_idx = np.array([modelDims["nc"] - 1])

    sel_series = []
    beta_c_series = []
    flips = 0
    prev_sel = np.array(params["BetaSel"][0])

    t0 = time.perf_counter()
    for _ in range(N_SWEEPS):
        params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, prior, [], DTYPE)

        if arm == "A":  # real unmodified updateBetaSel, nothing else
            params["BetaSel"], params["Xeff"] = updateBetaSel(params, modelDims, modelData, [], DTYPE)
        elif arm == "B":  # collapsed move replaces updateBetaSel entirely
            new_sel, new_beta, new_xeff = collapsed_betasel_move(params, modelData, modelDims, q_vec, idx)
            params["BetaSel"] = [tf.constant(new_sel)]
            params["Beta"] = tf.constant(new_beta, DTYPE)
            params["Xeff"] = tf.constant(new_xeff, DTYPE)
        elif arm == "C":  # real updateBetaSel, then the SAME stage-2 redraw of Beta[idx,:]
            params["BetaSel"], params["Xeff"] = updateBetaSel(params, modelDims, modelData, [], DTYPE)
            cur_sel = np.array(params["BetaSel"][0])
            new_beta = redraw_block_given_indicator(params, modelData, modelDims, idx, cur_sel)
            params["Beta"] = tf.constant(new_beta, DTYPE)
        elif arm == "D":  # real updateBetaSel, then redraw an UNSELECTED inert column
            params["BetaSel"], params["Xeff"] = updateBetaSel(params, modelDims, modelData, [], DTYPE)
            new_beta = redraw_block_given_indicator(params, modelData, modelDims, inert_idx,
                                                     np.ones(NS, bool))
            params["Beta"] = tf.constant(new_beta, DTYPE)
        else:
            raise ValueError(arm)

        params["Gamma"], params["iV"] = updateGammaV(params, modelData, prior, DTYPE)

        cur_sel = np.array(params["BetaSel"][0])
        flips += int((cur_sel != prev_sel).sum())
        prev_sel = cur_sel
        sel_series.append(float(cur_sel.mean()))
        beta_c_series.append(float(np.mean(np.array(params["Beta"])[idx, :])))
    wall = time.perf_counter() - t0

    return {
        "sel_series": sel_series, "beta_c_series": beta_c_series,
        "flip_rate": flips / N_SWEEPS / NS, "wall_per_sweep": wall / N_SWEEPS,
    }


def ess(series):
    return float(tfp.mcmc.effective_sample_size(tf.constant(series, tf.float64)).numpy())


def main():
    print("=" * 78)
    print("T1 -- EXACTNESS vs independent K=2e6 prior-Monte-Carlo estimator")
    print("=" * 78)
    t1_results = {}
    for gs in GROUP_SIZES:
        print(f"  |C|={gs}:")
        ok, worst = x1_exactness(gs, n_states=10)
        t1_results[gs] = ok
        print(f"  |C|={gs}: T1 {'PASS' if ok else 'FAIL'} (worst |diff|/se over 10 states = {worst:.2f}, bar: <=3)")
    t1_pass = all(t1_results.values())

    print("\n" + "=" * 78)
    print(f"MAIN GRID: arms A/B/C/D x |C| in {GROUP_SIZES} x init in (OFF,ON) x "
          f"R={N_REPLICATES} x {N_SWEEPS} sweeps")
    print("=" * 78)

    results = {}  # results[gs][arm][init] = list over replicates of run_arm(...)
    for gs in GROUP_SIZES:
        results[gs] = {}
        for arm in ("A", "B", "C", "D"):
            results[gs][arm] = {}
            for sel_init in (False, True):
                runs = []
                for rep in range(N_REPLICATES):
                    # Deterministic seed (NOT Python's built-in hash(), which is
                    # randomized per-process by default and silently made every
                    # run of this script non-reproducible across processes).
                    arm_offset = {"A": 0, "B": 1, "C": 2, "D": 3}[arm]
                    seed = SEED_BASE + gs * 100000 + arm_offset * 10000 + int(sel_init) * 1000 + rep
                    runs.append(run_arm(arm, gs, sel_init, seed))
                results[gs][arm][sel_init] = runs
                flip_med = float(np.median([r["flip_rate"] for r in runs]))
                wall_med = float(np.median([r["wall_per_sweep"] for r in runs]))
                print(f"  |C|={gs} arm={arm} init={'ON ' if sel_init else 'OFF'}: "
                      f"median flip/sw/sp={flip_med:.5f}  median s/sweep={wall_med*1000:.3f}ms")

    def gap_of(gs, arm):
        p_off = [np.mean(r["sel_series"]) for r in results[gs][arm][False]]
        p_on = [np.mean(r["sel_series"]) for r in results[gs][arm][True]]
        return abs(np.median(p_off) - np.median(p_on)), np.array(p_off), np.array(p_on)

    def flip_of(gs, arm):
        return np.array([r["flip_rate"] for r in results[gs][arm][False] + results[gs][arm][True]])

    def wall_of(gs, arm):
        return np.array([r["wall_per_sweep"] for r in results[gs][arm][False] + results[gs][arm][True]])

    print("\n" + "=" * 78)
    print("GATES T0, T2, T3, T4, T6, T7 (T5 not tested: only 2 |C| values)")
    print("=" * 78)

    # T0 timing sanity
    t0_ok = True
    for gs in GROUP_SIZES:
        wA, wC, wD = wall_of(gs, "A"), wall_of(gs, "C"), wall_of(gs, "D")
        ok = (np.median(wC) > np.median(wA)) and (np.median(wD) > np.median(wA))
        t0_ok = t0_ok and ok
        print(f"  T0 |C|={gs}: t_A={np.median(wA)*1000:.3f}ms t_C={np.median(wC)*1000:.3f}ms "
              f"t_D={np.median(wD)*1000:.3f}ms  -> {'OK' if ok else 'VIOLATED (timings VOID)'}")

    # T2 correctness at |C|=1 (two-sample combined MCSE)
    gs1 = GROUP_SIZES[0]
    assert gs1 == 1
    pA = np.array([np.mean(r["sel_series"]) for r in results[gs1]["A"][False] + results[gs1]["A"][True]])
    pB = np.array([np.mean(r["sel_series"]) for r in results[gs1]["B"][False] + results[gs1]["B"][True]])
    seA = pA.std(ddof=1) / np.sqrt(len(pA))
    seB = pB.std(ddof=1) / np.sqrt(len(pB))
    t2_ok = abs(pA.mean() - pB.mean()) <= 2 * np.sqrt(seA**2 + seB**2)
    print(f"\n  T2 |C|=1: P_hat_A={pA.mean():.4f}(se={seA:.4f}) P_hat_B={pB.mean():.4f}(se={seB:.4f}) "
          f"|diff|={abs(pA.mean()-pB.mean()):.4f} vs 2*combined_se={2*np.sqrt(seA**2+seB**2):.4f} "
          f"-> {'OK' if t2_ok else 'VIOLATED'}")

    # T6 noise floor (all |C|)
    t6_ok = True
    for gs in GROUP_SIZES:
        fA, fD = flip_of(gs, "A"), flip_of(gs, "D")
        gA, _, _ = gap_of(gs, "A")
        gD, _, _ = gap_of(gs, "D")
        flip_ratio = np.median(fD) / np.median(fA) if np.median(fA) > 0 else float("nan")
        gap_ratio = gD / gA if gA > 0 else float("nan")
        ok = (0.7 <= flip_ratio <= 1.4) and (0.7 <= gap_ratio <= 1.4 if np.isfinite(gap_ratio) else True)
        t6_ok = t6_ok and ok
        print(f"  T6 |C|={gs}: flip_D/flip_A={flip_ratio:.3f}  gap_D/gap_A={gap_ratio:.3f} "
              f"-> {'OK' if ok else 'VIOLATED (resolving power insufficient)'}")

    # T4 mechanism control at |C|=1
    gs1 = GROUP_SIZES[0]
    fA1, fB1, fD1 = flip_of(gs1, "A"), flip_of(gs1, "B"), flip_of(gs1, "D")
    ratio_BA_1 = np.median(fB1) / np.median(fA1) if np.median(fA1) > 0 else float("nan")
    ratio_BD_1 = np.median(fB1) / np.median(fD1) if np.median(fD1) > 0 else float("nan")
    t4_ok = (0.8 <= ratio_BA_1 <= 1.6) and (0.8 <= ratio_BD_1 <= 1.6)
    print(f"\n  T4 |C|=1: flip_B/flip_A={ratio_BA_1:.3f}  flip_B/flip_D={ratio_BD_1:.3f} "
          f"(both must be in [0.8,1.6]) -> {'OK' if t4_ok else 'FALSIFIED (effect real but mechanism wrong, or no effect)'}")

    # T3 efficiency at |C|=max
    gs_max = GROUP_SIZES[-1]
    gB, _, _ = gap_of(gs_max, "B")
    gA, _, _ = gap_of(gs_max, "A")
    gC, _, _ = gap_of(gs_max, "C")
    fA, fB, fC = flip_of(gs_max, "A"), flip_of(gs_max, "B"), flip_of(gs_max, "C")
    cond1 = gB <= 0.25 * gA if gA > 0 else (gB <= 1e-9)
    cond2 = gB <= 0.25 * gC if gC > 0 else (gB <= 1e-9)
    cond3 = (np.median(fB) / np.median(fA) >= 5.0) if np.median(fA) > 0 else (np.median(fB) > 0)
    cond4 = (np.median(fB) / np.median(fC) >= 3.0) if np.median(fC) > 0 else (np.median(fB) > 0)
    t3_ok = cond1 and cond2 and cond3 and cond4
    print(f"\n  T3 |C|={gs_max}: gap A={gA:.4f} B={gB:.4f} C={gC:.4f}  "
          f"flip A={np.median(fA):.5f} B={np.median(fB):.5f} C={np.median(fC):.5f}")
    print(f"    gap_B<=0.25*gap_A: {cond1}  gap_B<=0.25*gap_C: {cond2}  "
          f"flip_B/flip_A>=5: {cond3} ({np.median(fB)/max(np.median(fA),1e-12):.2f})  "
          f"flip_B/flip_C>=3: {cond4} ({np.median(fB)/max(np.median(fC),1e-12):.2f})  "
          f"-> {'OK' if t3_ok else 'FALSIFIED'}")

    # T7 cost
    wA_max, wB_max = wall_of(gs_max, "A"), wall_of(gs_max, "B")
    cost_ratio = np.median(wB_max) / np.median(wA_max)
    t7_ok = cost_ratio <= 1.5
    print(f"\n  T7 |C|={gs_max}: median s/sweep B/A = {cost_ratio:.3f}x (bar <= 1.5x, predicted 1.03-1.13x) "
          f"-> {'OK' if t7_ok else 'FALSIFIED'}")

    print("\n" + "=" * 78)
    print("SECONDARY (non-gating): M5 ESS of mean(Beta[covGroup,:])")
    print("=" * 78)
    for gs in GROUP_SIZES:
        for arm in ("A", "B", "C", "D"):
            essvals = [ess(r["beta_c_series"]) for r in results[gs][arm][False] + results[gs][arm][True]]
            print(f"  |C|={gs} arm={arm}: median ESS(mean Beta[C,:]) = {np.median(essvals):.2f}")

    print("\n" + "=" * 78)
    print("FINAL VERDICT against the angle's OWN pre-registered thresholds T0-T7")
    print("=" * 78)
    print(f"  T0 timing sanity:        {'PASS' if t0_ok else 'VIOLATED -> all wall-clock numbers VOID'}")
    print(f"  T1 exactness:            {'PASS' if t1_pass else 'FAIL'}")
    print(f"  T2 correctness |C|=1:    {'PASS' if t2_ok else 'VIOLATED'}")
    print(f"  T6 noise floor:          {'PASS' if t6_ok else 'VIOLATED -> efficiency verdicts VOID at R={N_REPLICATES}'}")
    print(f"  T4 mechanism control:    {'PASS' if t4_ok else 'FALSIFIED (as mechanism claim)'}")
    print(f"  T3 efficiency |C|=max:   {'PASS' if t3_ok else 'FALSIFIED'}")
    print(f"  T7 cost:                 {'PASS' if t7_ok else 'FALSIFIED'}")
    print("  T5 monotonicity:         NOT TESTED (only |C| in {1,6} measured; deviation noted above)")

    if not t1_pass:
        verdict = "FALSIFIED: closed-form log Bayes factor does not match independent MC estimator -- derivation/implementation bug."
    elif not t2_ok:
        verdict = "FALSIFIED: collapsed move disagrees with the real baseline at |C|=1 where the baseline is known-correct -- bug."
    elif not t6_ok:
        verdict = "INCONCLUSIVE: inert control arm D moved more than the noise-floor band -- this R is too small to resolve any efficiency claim; rerun at higher R, do not reinterpret the raw numbers above as a result."
    elif not t4_ok:
        verdict = "FALSIFIED AS A MECHANISM CLAIM: the collapsed move's gain (if any) at |C|=1 is not confined to noise -- the stated prior-draw-probability mechanism is not what is driving any observed effect, independent of what T3 shows."
    elif not t3_ok:
        verdict = "FALSIFIED: does not clear its own efficiency bar at |C|=max."
    elif not t7_ok:
        verdict = "FALSIFIED ON COST: exact and mechanistically confirmed, but too expensive per sweep (same fate as ledger #12, Collapsed Holmes-Held)."
    else:
        verdict = ("NOT falsified by this reduced-scale pass (T0-T4,T6-T7 all pass; T5 untested). "
                   "Recommend the proposer's full design (|C| in {1,3,6}, R=8, 400 sweeps) before any production claim.")
    print(f"\n{verdict}")

    out = {
        "t0_ok": bool(t0_ok), "t1_ok": bool(t1_pass), "t2_ok": bool(t2_ok), "t3_ok": bool(t3_ok),
        "t4_ok": bool(t4_ok), "t6_ok": bool(t6_ok), "t7_ok": bool(t7_ok), "t5_tested": False,
        "cost_ratio_B_over_A_at_Cmax": float(cost_ratio),
        "verdict": verdict,
    }
    out_path = REPO_ROOT / "examples" / "collapsed_betasel_indicator_cheap_test_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nFull summary written to {out_path}")


if __name__ == "__main__":
    main()
