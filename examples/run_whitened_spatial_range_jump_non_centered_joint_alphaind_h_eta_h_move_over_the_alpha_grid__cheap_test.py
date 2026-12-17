"""Cheap first test for "Whitened Spatial-Range Jump": a non-centered
joint (AlphaInd[h], Eta[:,h]) move over the already-materialised 101-point
alpha grid, added to (never replacing) the classical sweep.

Claim under test: the GP-prior normaliser |W_a|^{-1/2} and the whitening
Jacobian |L_a| cancel EXACTLY for every grid index a (the standard
ancillary/non-centered reparameterisation, Yu & Meng 2011 / Murray & Adams
2010), so (i) a full-grid categorical re-draw of AlphaInd[h] at FIXED
whitened coordinate z = L_a^{-1} Eta[:,h] is an exact zero-rejection Gibbs
move, and (ii) this should mix AlphaInd much faster than classical Gibbs
(`updateAlpha`, which holds Eta fixed -- the perfectly-centered
parameterisation) when the likelihood is weakly informative about the
spatial field.

**Inspection phase (before any code was run):**
 - Read `hmsc/updaters/updateAlpha.py` directly: confirms the centered
   conditional log p(a|Eta_h) = log(alphapw[a,1]) - 0.5*detWg[a]
   - 0.5*Eta_h'iWg[a]Eta_h, Eta held fixed -- matches the proposal's
   starting point exactly.
 - Read `hmsc/utils/import_utils.py` (LiWg = chol(iWg), line 136) and
   `hmsc/utils/export_native_utils.py` (iWg/detWg construction, no LiWg):
   confirms the whitening factor is free on the production path and must
   be added (one `cholesky(iWg)`, O(gN*n^3), negligible) on the
   compile/export path this test necessarily uses.
 - Re-derived by hand: with C_a := chol(iWg[a]) (iWg[a]=C_a C_a'),
   L_a := C_a^{-T} satisfies L_a L_a' = (C_a C_a')^{-1} = W(a) exactly
   (checked both algebraically and numerically below, GATE 0). The
   quadratic-form invariance e'W_a^{-1}e = z'z (z=L_a^{-1}e) and the
   Jacobian/normaliser cancellation |L_a| = |W_a|^{1/2} are standard and
   verified numerically at GATE 0.
 - Checked `hmsc/updaters/updateEta.py` (`modelSpatialFull`) directly: for
   nf>=2 the joint Gibbs draw of Eta[:,0:nf] has CROSS-FACTOR terms
   (`LamInvSigLam[h,g]`, g!=h, whenever Lambda's rows are not exactly
   orthogonal under the iD-weighted inner product) that the proposal's own
   prose get right (R0 adds back only factor h's own current contribution,
   i.e. subtracts every OTHER factor's current contribution) but whose
   parenthetical shorthand ("= updateEta's `mu0[:,h]`") is actually WRONG
   in general -- `mu0[:,h]` from the real code does NOT subtract other
   factors' current contributions (it's the sufficient statistic for the
   whole nf-dimensional JOINT draw, not a per-factor conditional mean).
   The correct score uses g_u = mu0[u,h] - sum_{g!=h} LamInvSigLam[h,g]*
   Eta[u,g] (verified by hand against the Gaussian partitioned-conditional
   formula). This is a real but FIXABLE implementation detail, not a
   structural flaw in the whitening argument -- it is implemented
   correctly below (PART B, nf=2) and flagged here per Section 6's
   evidence-discipline requirement.
 - A second, more serious inspection finding concerns the proposal's own
   CONTROL 1 (arm A4, "FRESH-Z"), not the primary mechanism: resampling z
   from its unconditional PRIOR N(0,I) and then drawing a|z from the exact
   conditional is NOT a valid Gibbs/MH step for the joint target
   pi~(a,z) ~ w_a*exp(-0.5 z'z)*lik(L_a z), because the TRUE full
   conditional of z given a is N(0,I) REWEIGHTED by lik(L_a z), not plain
   N(0,I) -- the likelihood term is missing from the z-update with no
   Hastings correction. So A4, as literally specified in the proposal, is
   NOT "an equally exact move" as claimed; it is implemented below exactly
   as specified anyway (its purpose here is purely diagnostic/ablation,
   not a competing production candidate), and this finding is reported
   explicitly rather than silently fixed, per Section 6.
 - No flaw was found in the PRIMARY mechanism (A2) itself that would let
   this be falsified by inspection alone, so the cheap test below was
   actually written and run (real updaters only, no reimplementation of
   `updateAlpha`/`updateEta`/`updateZ`/`updateBetaLambda`/etc.).

**Deviations from the proposer's own test design (all noted, cheap-test
budget, see `run_intercept_sweep_gibbs_cheap_test.py` for precedent of
this style of disclosure):**
 - GATE 1 (exactness vs. closed form) uses a SEPARATE nf=1 compiled model
   (PART A) instead of freezing Eta[:,1] inside an nf=2 model. The real
   `updateEta` resamples the WHOLE nf-dimensional Eta block jointly in one
   conjugate draw every call; there is no way to ask it to hold Eta[:,1]
   fixed while redrawing Eta[:,0] without reimplementing it (forbidden).
   With nf=1 there is no other factor to freeze, so "chain REF = real
   updateEta + real updateAlpha" and "chain NEW = whitened move + real
   updateEta" are both literally the unmodified production functions, and
   Z/Beta/Lambda/Psi/Delta/sigma are frozen simply by never calling their
   updaters after the shared burn-in -- no hand-rolled substitute.
 - GATE 3/4 (efficiency) and GATE 5 (controls) use nf=2 (PART B), a single
   dose (lambda_scale=0.3, the mechanism's own most-favourable point) with
   3 seeds instead of 8, and 900 measured sweeps instead of 1200. The
   three-dose sweep (GATE 5c) and the local-MH arm (A3) were NOT run --
   out of scope for a first cheap-test pass; this is reported as
   untested, not as a pass.
 - Scale: 16 sites / 5 species (PART A), 20 sites / 6 species (PART B),
   well inside the "20-30 sites" cheap-test budget.

Mandatory two-subprocess compile-then-sample pattern (macOS/ARM64 hang
risk), following `run_lie_jump_mcmc_cheap_test.py` /
`run_intercept_sweep_gibbs_cheap_test.py` directly as templates. Real
classical updaters only, called directly from `hmsc/updaters/*.py`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- PART A --
A_N_SITES = 16
A_N_SPECIES = 5
A_BURNIN = 400
A_CHAIN_LEN = 4000
A_SEED_SIMULATE = 99400001
A_SEED_RUN = 99400501

# ---------------------------------------------------------------- PART B --
B_N_SITES = 20
B_N_SPECIES = 6
B_N_FACTORS = 2
B_LAMBDA_SCALE = 0.3
B_SHARED_BURNIN = 300
B_MEASURED_SWEEPS = 900
B_SEEDS = [99500001, 99500002, 99500003]
B_SEED_SIMULATE = 99500000

_A_COMPILE_SCRIPT = f"""
import sys
from pathlib import Path
import numpy as np
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])
dataset = simulate_spatial_latent_effect_dataset(
    n_sites={A_N_SITES}, n_species={A_N_SPECIES}, n_factors=1,
    distribution="probit", spatial_range=0.25, seed={A_SEED_SIMULATE},
)
model = HmscModel(
    Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
    study_design=dataset.study_design,
    random_levels={{
        "plot": {{
            "column": "plot", "type": "spatial_full",
            "coords": ["xcoord", "ycoord"], "nf": 1,
            "nfMin": 1, "nfMax": 1,
        }}
    }},
)
compiled = model.compile(out_dir / "compiled", chains=1)
(out_dir / "init_json_path.txt").write_text(str(compiled.init_json))
"""

_A_RUN_SCRIPT = f"""
import json
import sys
from pathlib import Path
import numpy as np
import scipy.linalg

from hmsc.utils.export_native_utils import load_native_params
from hmsc.updaters.updateZ import updateZ
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateGammaV import updateGammaV
from hmsc.updaters.updateRhoInd import updateRhoInd
from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
from hmsc.updaters.updateEta import updateEta
from hmsc.updaters.updateAlpha import updateAlpha

out_dir = Path(sys.argv[1])
init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)
dtype = np.float64
n_sites = {A_N_SITES}
rng = np.random.default_rng({A_SEED_RUN})

params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}

def classical_sweep(p):
    p["Z"], p["iD"], p["poisson_omega"] = updateZ(p, modelData, rLHyperparams, dtype=dtype)
    p["Beta"], p["Lambda"] = updateBetaLambda(p, modelData, priorHyperparams, rLHyperparams, dtype)
    p["Gamma"], p["iV"] = updateGammaV(p, modelData, priorHyperparams, dtype)
    p["rhoInd"] = updateRhoInd(p, modelData, priorHyperparams, dtype)
    p["Psi"], p["Delta"] = updateLambdaPriors(p, rLHyperparams, dtype)
    p["Eta"] = updateEta(p, modelDims, modelData, rLHyperparams, dtype)
    p["AlphaInd"] = updateAlpha(p, rLHyperparams, dtype)
    return p

print("PART A: shared burn-in...", flush=True)
for _ in range({A_BURNIN}):
    params = classical_sweep(params)
print("PART A: burn-in done", flush=True)

# ---- GATE 0: identity check against the REAL compiled iWg/detWg ----
iWg_full = np.asarray(rLHyperparams[0]["iWg"])     # [gN, n, n]
detWg_full = np.asarray(rLHyperparams[0]["detWg"]) # [gN]
alphapw = np.asarray(rLHyperparams[0]["alphapw"])  # [gN, 2]
gN = iWg_full.shape[0]

C_all = np.linalg.cholesky(iWg_full)  # [gN, n, n], C_a C_a' = iWg[a]  (== production "LiWg")
L_all = np.linalg.inv(C_all)
L_all = np.transpose(L_all, (0, 2, 1))  # L_a = inverse-transpose of C_a, so L_a L_a-transpose = W(a)

W_direct = np.linalg.inv(iWg_full)  # independent recomputation, for the W check only
err_LLt_W = np.max(np.abs(np.einsum("gij,gkj->gik", L_all, L_all) - W_direct))
err_LtiWgL_I = np.max(np.abs(np.einsum("gji,gjk,gkl->gil", L_all, iWg_full, L_all) - np.eye(n_sites)))
logdetL = np.sum(np.log(np.diagonal(L_all, axis1=1, axis2=2)), axis=1)
err_det = np.max(np.abs(2 * logdetL - detWg_full))

rng0 = np.random.default_rng(13)
n_trip = 200
round_trip_errs = []
cancel_errs = []
for _ in range(n_trip):
    a, ap = rng0.integers(0, gN, size=2)
    e = rng0.normal(size=n_sites)
    z = C_all[a].T @ e
    e2 = scipy.linalg.solve_triangular(C_all[ap].T, z, lower=False)
    z2 = C_all[ap].T @ e2
    e_back = scipy.linalg.solve_triangular(C_all[a].T, z2, lower=False)
    denom = max(np.linalg.norm(e), 1e-12)
    round_trip_errs.append(np.linalg.norm(e_back - e) / denom)
    logJ = logdetL[ap] - logdetL[a]              # log|L_a'| - log|L_a|  (full-map Jacobian)
    log_prior_ratio_normaliser = -0.5 * (detWg_full[ap] - detWg_full[a])
    cancel_errs.append(abs(logJ + log_prior_ratio_normaliser))

gate0 = {{
    "err_LLt_minus_W": float(err_LLt_W),
    "err_LtiWgL_minus_I": float(err_LtiWgL_I),
    "err_2logdetL_minus_detWg": float(err_det),
    "max_round_trip_rel_err": float(np.max(round_trip_errs)),
    "max_cancellation_err": float(np.max(cancel_errs)),
    "cond_W_min": float(np.min(np.linalg.cond(W_direct))),
    "cond_W_median": float(np.median(np.linalg.cond(W_direct))),
    "cond_W_max": float(np.max(np.linalg.cond(W_direct))),
}}
print("GATE 0:", json.dumps(gate0), flush=True)

gate0_pass = (
    gate0["err_LtiWgL_minus_I"] < 1e-10 and
    gate0["err_2logdetL_minus_detWg"] < 1e-10 and
    gate0["max_round_trip_rel_err"] < 1e-9 and
    gate0["max_cancellation_err"] < 1e-10
)
print(f"GATE 0 pass: {{gate0_pass}}", flush=True)

results = {{"gate0": gate0, "gate0_pass": bool(gate0_pass)}}

if gate0_pass:
    # ---- GATE 1: exactness vs. closed-form reference ----
    frozen = {{key: (list(value) if isinstance(value, list) else value) for key, value in params.items()}}

    Z = np.asarray(frozen["Z"])
    iD = np.asarray(frozen["iD"])
    Beta = np.asarray(frozen["Beta"])
    Xeff = np.asarray(frozen["Xeff"])
    Lambda0 = np.asarray(frozen["Lambda"][0])[0, :]  # nf=1 -> [ns]
    Pi = np.asarray(modelData["Pi"])[:, 0]

    LFix = Xeff @ Beta
    S = Z - LFix
    mu0 = np.bincount(Pi, weights=np.sum(iD * S * Lambda0[None, :], axis=1), minlength=n_sites)
    q = np.bincount(Pi, weights=np.sum(iD * (Lambda0 ** 2)[None, :], axis=1), minlength=n_sites)
    g = mu0

    # closed-form log p_ref(a) over all gN grid points
    logp_ref = np.empty(gN)
    for a in range(gN):
        Q_a = iWg_full[a] + np.diag(q)
        LQ = np.linalg.cholesky(Q_a)
        logdetQ = 2 * np.sum(np.log(np.diagonal(LQ)))
        x = scipy.linalg.cho_solve((LQ, True), g)
        logp_ref[a] = np.log(alphapw[a, 1]) - 0.5 * detWg_full[a] - 0.5 * logdetQ + 0.5 * (g @ x)
    logp_ref -= logp_ref.max()
    p_ref = np.exp(logp_ref); p_ref /= p_ref.sum()

    def primary_move(alpha0, e0, local_rng, z_override=None):
        z = z_override if z_override is not None else (C_all[alpha0].T @ e0)
        E_all = np.einsum("gij,j->gi", L_all, z)        # [gN, n]
        linear = E_all @ g
        quad = 0.5 * np.sum((E_all ** 2) * q[None, :], axis=1)
        scores = np.log(alphapw[:, 1]) + linear - quad
        scores -= scores.max()
        probs = np.exp(scores); probs /= probs.sum()
        a_new = local_rng.choice(gN, p=probs)
        return int(a_new), E_all[a_new]

    def run_chain(mode, n_iter, seed):
        local_rng = np.random.default_rng(seed)
        p = {{key: (list(value) if isinstance(value, list) else value) for key, value in frozen.items()}}
        counts = np.zeros(gN, dtype=np.int64)
        for _ in range(n_iter):
            if mode == "ref":
                p["AlphaInd"] = updateAlpha(p, rLHyperparams, dtype)
            elif mode == "new":
                a0 = int(np.asarray(p["AlphaInd"][0])[0])
                e0 = np.asarray(p["Eta"][0])[:, 0]
                a_new, e_new = primary_move(a0, e0, local_rng)
                p["AlphaInd"][0] = np.array([a_new], dtype=np.int32)
                p["Eta"][0] = e_new[:, None]
            p["Eta"] = updateEta(p, modelDims, modelData, rLHyperparams, dtype)
            counts[int(np.asarray(p["AlphaInd"][0])[0])] += 1
        return counts / n_iter

    phat_ref = run_chain("ref", {A_CHAIN_LEN}, {A_SEED_RUN} + 1)
    phat_new = run_chain("new", {A_CHAIN_LEN}, {A_SEED_RUN} + 2)

    tv_ref = 0.5 * np.sum(np.abs(phat_ref - p_ref))
    tv_new = 0.5 * np.sum(np.abs(phat_new - p_ref))
    n_eff = {A_CHAIN_LEN}
    mc_se = np.sqrt(np.maximum(p_ref * (1 - p_ref), 1e-12) / n_eff)
    mask = p_ref > 1e-3
    max_z_new = float(np.max(np.abs(phat_new[mask] - p_ref[mask]) / mc_se[mask])) if mask.any() else 0.0

    gate1 = {{
        "tv_ref": float(tv_ref),
        "tv_new": float(tv_new),
        "max_zscore_new_vs_mcse": max_z_new,
        "p_ref": p_ref.tolist(),
        "phat_ref": phat_ref.tolist(),
        "phat_new": phat_new.tolist(),
    }}
    gate1_pass = (tv_new < 0.02) and (tv_new <= 1.5 * max(tv_ref, 1e-9))
    gate1_falsified = (tv_new > 3 * max(tv_ref, 1e-9)) or (max_z_new > 5.0)
    print("GATE 1:", json.dumps({{k: v for k, v in gate1.items() if k not in ("p_ref","phat_ref","phat_new")}}), flush=True)
    print(f"GATE 1 pass: {{gate1_pass}}  falsified: {{gate1_falsified}}", flush=True)

    results["gate1"] = gate1
    results["gate1_pass"] = bool(gate1_pass)
    results["gate1_falsified"] = bool(gate1_falsified)

(out_dir / "partA_results.json").write_text(json.dumps(results))
print("PART A done", flush=True)
"""

_B_COMPILE_SCRIPT = f"""
import sys
from pathlib import Path
import numpy as np
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])
dataset = simulate_spatial_latent_effect_dataset(
    n_sites={B_N_SITES}, n_species={B_N_SPECIES}, n_factors={B_N_FACTORS},
    distribution="probit", spatial_range=0.25, lambda_scale={B_LAMBDA_SCALE},
    seed={B_SEED_SIMULATE},
)
model = HmscModel(
    Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
    study_design=dataset.study_design,
    random_levels={{
        "plot": {{
            "column": "plot", "type": "spatial_full",
            "coords": ["xcoord", "ycoord"], "nf": {B_N_FACTORS},
            "nfMin": {B_N_FACTORS}, "nfMax": {B_N_FACTORS},
        }}
    }},
)
compiled = model.compile(out_dir / "compiled", chains=1)
(out_dir / "init_json_path.txt").write_text(str(compiled.init_json))
"""

_B_RUN_SCRIPT = f"""
import json
import sys
from pathlib import Path
import numpy as np

from hmsc.utils.export_native_utils import load_native_params
from hmsc.updaters.updateZ import updateZ
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateGammaV import updateGammaV
from hmsc.updaters.updateRhoInd import updateRhoInd
from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
from hmsc.updaters.updateEta import updateEta
from hmsc.updaters.updateAlpha import updateAlpha

out_dir = Path(sys.argv[1])
seed_idx = int(sys.argv[2])
init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)
dtype = np.float64
nf = {B_N_FACTORS}
n_sites = {B_N_SITES}
seed = {B_SEEDS}[seed_idx]

iWg_full = np.asarray(rLHyperparams[0]["iWg"])
detWg_full = np.asarray(rLHyperparams[0]["detWg"])
alphapw = np.asarray(rLHyperparams[0]["alphapw"])
gN = iWg_full.shape[0]
C_all = np.linalg.cholesky(iWg_full)
L_all = np.transpose(np.linalg.inv(C_all), (0, 2, 1))
Pi = np.asarray(modelData["Pi"])[:, 0]

def classical_sweep(p):
    p["Z"], p["iD"], p["poisson_omega"] = updateZ(p, modelData, rLHyperparams, dtype=dtype)
    p["Beta"], p["Lambda"] = updateBetaLambda(p, modelData, priorHyperparams, rLHyperparams, dtype)
    p["Gamma"], p["iV"] = updateGammaV(p, modelData, priorHyperparams, dtype)
    p["rhoInd"] = updateRhoInd(p, modelData, priorHyperparams, dtype)
    p["Psi"], p["Delta"] = updateLambdaPriors(p, rLHyperparams, dtype)
    p["Eta"] = updateEta(p, modelDims, modelData, rLHyperparams, dtype)
    p["AlphaInd"] = updateAlpha(p, rLHyperparams, dtype)
    return p

def site_g_q_c(p):
    \"\"\"Per-factor g (linear coef), q (own-factor quadratic coef, per
    site), and c (nf x nf cross-factor quadratic coef, per site) for the
    nf=2 'Full' spatial level -- the exact ingredients of the full
    conditional of (AlphaInd[h], Eta[:,h]) given everything else (incl.
    the OTHER factor's CURRENT Eta column) fixed. Mirrors updateEta's own
    mu0 / LamInvSigLam formulas exactly (general per-site form, not
    assuming common iD across rows).\"\"\"
    Z = np.asarray(p["Z"]); iD = np.asarray(p["iD"]); Beta = np.asarray(p["Beta"])
    Xeff = np.asarray(p["Xeff"]); Lambda = np.asarray(p["Lambda"][0])  # [nf, ns]
    LFix = Xeff @ Beta
    S = Z - LFix  # nr=1 -> no other levels to subtract
    mu0 = np.stack([
        np.bincount(Pi, weights=np.sum(iD * S * Lambda[h][None, :], axis=1), minlength=n_sites)
        for h in range(nf)
    ], axis=1)  # [n, nf]
    q = np.stack([
        np.bincount(Pi, weights=np.sum(iD * (Lambda[h] ** 2)[None, :], axis=1), minlength=n_sites)
        for h in range(nf)
    ], axis=1)  # [n, nf]
    c01 = np.bincount(Pi, weights=np.sum(iD * (Lambda[0] * Lambda[1])[None, :], axis=1), minlength=n_sites)
    return mu0, q, c01

def whitened_primary_move(p, h, local_rng, fresh_z=False):
    Eta = np.asarray(p["Eta"][0]).copy()
    alpha_ind = np.asarray(p["AlphaInd"][0]).copy()
    other = 1 - h
    mu0, q, c01 = site_g_q_c(p)
    g = mu0[:, h] - c01 * Eta[:, other]
    qh = q[:, h]
    a0 = int(alpha_ind[h])
    e0 = Eta[:, h]
    z = local_rng.normal(size=n_sites) if fresh_z else (C_all[a0].T @ e0)
    E_all = np.einsum("gij,j->gi", L_all, z)
    scores = np.log(alphapw[:, 1]) + E_all @ g - 0.5 * np.sum((E_all ** 2) * qh[None, :], axis=1)
    scores -= scores.max()
    probs = np.exp(scores); probs /= probs.sum()
    a_new = local_rng.choice(gN, p=probs)
    Eta[:, h] = E_all[a_new]
    alpha_ind[h] = a_new
    p["Eta"][0] = Eta
    p["AlphaInd"][0] = alpha_ind
    return p

def centered_jump_move(p, h, local_rng, k=5):
    \"\"\"CONTROL A5: Metropolized move on AlphaInd[h] with Eta HELD FIXED
    (the strictly-worse, Metropolized version of what updateAlpha already
    does exactly via direct categorical draw). Must not help.\"\"\"
    alpha_ind = np.asarray(p["AlphaInd"][0]).copy()
    a0 = int(alpha_ind[h])
    Eta_h = np.asarray(p["Eta"][0])[:, h]
    delta = local_rng.integers(-k, k + 1)
    if delta == 0:
        delta = k
    a1 = a0 + delta
    if a1 < 0 or a1 >= gN:
        return p  # symmetric reject-if-outside window
    log_ratio = (
        np.log(alphapw[a1, 1]) - np.log(alphapw[a0, 1])
        - 0.5 * (detWg_full[a1] - detWg_full[a0])
        - 0.5 * (Eta_h @ iWg_full[a1] @ Eta_h - Eta_h @ iWg_full[a0] @ Eta_h)
    )
    if np.log(local_rng.uniform()) < min(0.0, log_ratio):
        alpha_ind[h] = a1
        p["AlphaInd"][0] = alpha_ind
    return p

def r_eff(a):
    return alphapw[a, 0] if a > 0 else 1.0

def run_arm(arm, n_iter, seed):
    local_rng = np.random.default_rng(seed)
    p = {{key: (list(value) if isinstance(value, list) else value) for key, value in shared_state.items()}}
    series = {{"r_eff_0": [], "r_eff_1": [], "beta00": [], "lam_lam_00": []}}
    for _ in range(n_iter):
        p = classical_sweep(p)
        if arm == "A1_baseline":
            pass
        elif arm == "A2_whitened_gibbs":
            for h in range(nf):
                p = whitened_primary_move(p, h, local_rng)
        elif arm == "A4_fresh_z":
            for h in range(nf):
                p = whitened_primary_move(p, h, local_rng, fresh_z=True)
        elif arm == "A5_centered_jump":
            for h in range(nf):
                p = centered_jump_move(p, h, local_rng)
        else:
            raise ValueError(arm)
        ai = np.asarray(p["AlphaInd"][0])
        series["r_eff_0"].append(float(r_eff(int(ai[0]))))
        series["r_eff_1"].append(float(r_eff(int(ai[1]))))
        series["beta00"].append(float(np.asarray(p["Beta"])[0, 0]))
        Lam = np.asarray(p["Lambda"][0])
        series["lam_lam_00"].append(float(Lam[0] @ Lam[0]))
    return series

print(f"PART B seed_idx={{seed_idx}}: shared burn-in...", flush=True)
params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}
burnin_rng_seed = seed + 777
for _ in range({B_SHARED_BURNIN}):
    params = classical_sweep(params)
shared_state = {{key: (list(value) if isinstance(value, list) else value) for key, value in params.items()}}
print(f"PART B seed_idx={{seed_idx}}: burn-in done", flush=True)

out = {{}}
for arm in ["A1_baseline", "A2_whitened_gibbs", "A4_fresh_z", "A5_centered_jump"]:
    print(f"  running arm {{arm}}...", flush=True)
    import time
    t0 = time.time()
    out[arm] = run_arm(arm, {B_MEASURED_SWEEPS}, seed + hash(arm) % 10000)
    out[arm]["wall_clock_sec"] = time.time() - t0

(out_dir / f"partB_seed{{seed_idx}}.json").write_text(json.dumps(out))
print(f"PART B seed_idx={{seed_idx}} done", flush=True)
"""


def main() -> None:
    import tempfile

    import os
    sub_env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)

        # ---------------------------------------------------------- PART A
        (out_dir / "compileA.py").write_text(_A_COMPILE_SCRIPT)
        print("PART A: compiling (subprocess)...", flush=True)
        subprocess.run([sys.executable, str(out_dir / "compileA.py"), str(out_dir)],
                        cwd=REPO_ROOT, env=sub_env, check=True)
        (out_dir / "runA.py").write_text(_A_RUN_SCRIPT)
        print(f"PART A: running GATE 0 + GATE 1 ({A_BURNIN} burn-in + {A_CHAIN_LEN}x2 chain, subprocess)...",
              flush=True)
        subprocess.run([sys.executable, str(out_dir / "runA.py"), str(out_dir)],
                        cwd=REPO_ROOT, env=sub_env, check=True)
        partA = json.loads((out_dir / "partA_results.json").read_text())

        # ---------------------------------------------------------- PART B
        (out_dir / "compileB.py").write_text(_B_COMPILE_SCRIPT)
        print("\nPART B: compiling (subprocess)...", flush=True)
        subprocess.run([sys.executable, str(out_dir / "compileB.py"), str(out_dir)],
                        cwd=REPO_ROOT, env=sub_env, check=True)
        (out_dir / "runB.py").write_text(_B_RUN_SCRIPT)
        partB_results = []
        for si in range(len(B_SEEDS)):
            print(f"\nPART B: seed {si+1}/{len(B_SEEDS)} "
                  f"({B_SHARED_BURNIN} burn-in + {B_MEASURED_SWEEPS} sweeps x 4 arms, subprocess)...",
                  flush=True)
            subprocess.run([sys.executable, str(out_dir / "runB.py"), str(out_dir), str(si)],
                            cwd=REPO_ROOT, env=sub_env, check=True)
            partB_results.append(json.loads((out_dir / f"partB_seed{si}.json").read_text()))

    # ================================================================ ANALYSIS
    import numpy as np
    import tensorflow as tf
    import tensorflow_probability as tfp

    def ess(series_1d):
        return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d, dtype=tf.float64)).numpy())

    print("\n" + "=" * 70)
    print("GATE 0 (identity, real compiled iWg/detWg)")
    print("=" * 70)
    g0 = partA["gate0"]
    for k, v in g0.items():
        print(f"  {k}: {v:.6g}")
    print(f"GATE 0 PASS: {partA['gate0_pass']}")

    if not partA["gate0_pass"]:
        verdict = "FALSIFIED at GATE 0 (identity check failed) -- exactness not realisable on this code path."
        print("\n" + verdict)
        summary = {"gate0": partA, "verdict": verdict}
        (REPO_ROOT / "examples" / "whitened_alpha_jump_cheap_test_results.json").write_text(
            json.dumps(summary, indent=2, default=str))
        return

    print("\n" + "=" * 70)
    print("GATE 1 (exactness vs. closed-form reference, nf=1 isolation model)")
    print("=" * 70)
    g1 = partA["gate1"]
    print(f"  TV(REF, p_ref)  = {g1['tv_ref']:.5f}   (Monte Carlo floor)")
    print(f"  TV(NEW, p_ref)  = {g1['tv_new']:.5f}")
    print(f"  max |z-score| of NEW vs binomial MC SE at p_ref>1e-3 grid points = {g1['max_zscore_new_vs_mcse']:.3f}")
    print(f"GATE 1 PASS: {partA['gate1_pass']}   FALSIFIED: {partA['gate1_falsified']}")

    gate1_hard_fail = partA["gate1_falsified"]

    print("\n" + "=" * 70)
    print("GATE 3/4 (efficiency + cost) and GATE 5 (controls) -- nf=2, lambda_scale=%.1f, %d seeds"
          % (B_LAMBDA_SCALE, len(B_SEEDS)))
    print("=" * 70)

    arms = ["A1_baseline", "A2_whitened_gibbs", "A4_fresh_z", "A5_centered_jump"]
    ess_per_sweep = {a: [] for a in arms}
    ess_per_sec = {a: [] for a in arms}
    wallclock = {a: [] for a in arms}
    means = {a: {"r_eff_0": [], "r_eff_1": [], "beta00": [], "lam_lam_00": []} for a in arms}

    for rep in partB_results:
        for a in arms:
            s = rep[a]
            min_reff = np.minimum(np.array(s["r_eff_0"]), np.array(s["r_eff_1"]))
            e = ess(min_reff)
            n = len(min_reff)
            wc = s["wall_clock_sec"]
            ess_per_sweep[a].append(e / n)
            ess_per_sec[a].append(e / wc if wc > 0 else float("nan"))
            wallclock[a].append(wc / n)
            for key in ("r_eff_0", "r_eff_1", "beta00", "lam_lam_00"):
                means[a][key].append(float(np.mean(s[key])))

    print("\nPre-condition check: baseline A1 ESS/sweep for min(r_eff) across factors:")
    base_ess_sweep = np.array(ess_per_sweep["A1_baseline"])
    print(f"  {base_ess_sweep}  (mean={base_ess_sweep.mean():.4f})")
    informative = bool(base_ess_sweep.mean() < 0.2)
    print(f"  informative (<0.2 required): {informative}")

    R_s = np.array(ess_per_sweep["A2_whitened_gibbs"]) / np.maximum(base_ess_sweep, 1e-9)
    median_R = float(np.median(R_s))
    try:
        from scipy.stats import wilcoxon
        if len(R_s) >= 2 and np.any(R_s != 1.0):
            stat, p_one_sided = wilcoxon(R_s - 1.0, alternative="greater")
        else:
            p_one_sided = 1.0
    except Exception:
        p_one_sided = float("nan")

    wc_ratio = np.array(wallclock["A2_whitened_gibbs"]) / np.maximum(np.array(wallclock["A1_baseline"]), 1e-12)
    median_wc_ratio = float(np.median(wc_ratio))
    ess_sec_ratio = np.array(ess_per_sec["A2_whitened_gibbs"]) / np.maximum(np.array(ess_per_sec["A1_baseline"]), 1e-12)
    median_ess_sec_ratio = float(np.median(ess_sec_ratio))

    print(f"\nESS/sweep ratio A2/A1 per seed: {R_s}")
    print(f"  median R_s = {median_R:.3f}  (bar: >= 2.0 pass / < 1.5 falsified)")
    print(f"  one-sided Wilcoxon p = {p_one_sided:.4f}  (bar: < 0.05)")
    print(f"\nWall-clock sweep-time ratio A2/A1 per seed: {wc_ratio}")
    print(f"  median = {median_wc_ratio:.3f}  (bar: <= 1.30)")
    print(f"\nESS/sec ratio A2/A1 per seed: {ess_sec_ratio}")
    print(f"  median = {median_ess_sec_ratio:.3f}  (bar: >= 1.6)")

    gate3_pass = median_R >= 2.0 and p_one_sided < 0.05
    gate3_falsified = median_R < 1.5 or p_one_sided >= 0.05
    gate4_pass = median_wc_ratio <= 1.30 and median_ess_sec_ratio >= 1.6

    print(f"\nGATE 3 (headline efficiency) PASS: {gate3_pass}  FALSIFIED: {gate3_falsified}")
    print(f"GATE 4 (cost) PASS: {gate4_pass}")

    print("\n--- GATE 2-lite: sweep-level correctness (A1 vs A2 posterior means, reduced scale) ---")
    for key in ("r_eff_0", "r_eff_1", "beta00", "lam_lam_00"):
        m1 = np.array(means["A1_baseline"][key]); m2 = np.array(means["A2_whitened_gibbs"][key])
        mcse1 = m1.std(ddof=1) / np.sqrt(len(m1)) if len(m1) > 1 else float("nan")
        mcse2 = m2.std(ddof=1) / np.sqrt(len(m2)) if len(m2) > 1 else float("nan")
        se_comb = float(np.sqrt(mcse1 ** 2 + mcse2 ** 2))
        diff = abs(m1.mean() - m2.mean())
        flag = "OK" if diff <= 3 * se_comb else ("VIOLATION(>4x)" if diff > 4 * se_comb else "BORDERLINE(3-4x)")
        print(f"  {key}: mean A1={m1.mean():.5f} A2={m2.mean():.5f} |diff|={diff:.5f} "
              f"se_comb(informal, N={len(B_SEEDS)} seeds)={se_comb:.5f} -> {flag}")

    print("\n--- GATE 5a: FRESH-Z control (A4) ---")
    R_s_A4 = np.array(ess_per_sweep["A4_fresh_z"]) / np.maximum(base_ess_sweep, 1e-9)
    print(f"  R_s(A4) per seed = {R_s_A4}  median={np.median(R_s_A4):.3f}  (bar: < 1.3 at this single dose)")
    gate5a_as_predicted = bool(np.median(R_s_A4) < 1.3)
    print(f"  GATE 5a as-predicted (whitening, not just 'any prior redraw', explains the gain): {gate5a_as_predicted}")
    print("  NOTE (flagged at inspection, see module docstring): A4 as literally specified (fresh z~N(0,I) "
          "then exact a|z draw) is NOT itself an exact sampler of the joint target -- it is missing the "
          "likelihood-reweighting term in the z-update. Its role here is diagnostic/ablation only.")

    print("\n--- GATE 5b: CENTERED-JUMP control (A5, null arm) ---")
    R_s_A5 = np.array(ess_per_sweep["A5_centered_jump"]) / np.maximum(base_ess_sweep, 1e-9)
    print(f"  R_s(A5) per seed = {R_s_A5}  median={np.median(R_s_A5):.3f}  (bar: in [0.8, 1.2])")
    gate5b_ok = bool(0.8 <= np.median(R_s_A5) <= 1.2)
    gate5b_void = bool(np.median(R_s_A5) >= 1.5)
    print(f"  GATE 5b in-range: {gate5b_ok}   VOID-triggering (>=1.5): {gate5b_void}")

    print("\n" + "=" * 70)
    print("OVERALL VERDICT (against the proposal's own pre-registered thresholds)")
    print("=" * 70)

    notes = []
    if not informative:
        notes.append("PRE-CONDITION FAILED: baseline A1 ESS/sweep for r_eff(AlphaInd) was NOT < 0.2 at this "
                      "scale/dose -- test may be under-informative about the mechanism regardless of other gates.")
    if gate1_hard_fail:
        verdict = "FALSIFIED at GATE 1 (exactness vs. closed form)."
    elif gate5b_void:
        verdict = "VOID: GATE 5b (centered-jump null control) shows a spurious effect (R_s >= 1.5) -- " \
                  "measurement or implementation artifact, result void pending diagnosis."
    elif gate3_falsified:
        verdict = "FALSIFIED at GATE 3 (headline efficiency: median R_s < 1.5 or p >= 0.05)."
    elif not gate4_pass:
        verdict = "FALSIFIED at GATE 4 (cost): efficiency gain not realized net of overhead, or ESS/sec too low."
    elif gate3_pass and gate4_pass and gate5a_as_predicted and gate5b_ok:
        verdict = "SURVIVES this cheap-test pass (GATES 0,1,3,4 clear; GATE 5 controls as predicted). " \
                  "NOTE: GATE 5c (three-dose sweep) and the local-MH arm (A3) were NOT run -- out of scope " \
                  "for this cheap-test budget -- so the mechanism's double-signed dose prediction remains " \
                  "UNTESTED, not confirmed. A full-scale follow-up with the 3-dose sweep is required before " \
                  "any production claim."
    else:
        verdict = "THRESHOLD MET ON EFFICIENCY BUT MECHANISM PARTIALLY UNEXPLAINED (GATE 5 did not fully " \
                  "confirm as predicted) -- report as threshold-met-mechanism-unexplained, not a win."

    print(verdict)
    for n in notes:
        print("  " + n)

    summary = {
        "gate0": partA["gate0"],
        "gate0_pass": partA["gate0_pass"],
        "gate1": {k: v for k, v in g1.items() if k not in ("p_ref", "phat_ref", "phat_new")},
        "gate1_pass": partA["gate1_pass"],
        "gate1_falsified": partA["gate1_falsified"],
        "precondition_informative": informative,
        "base_ess_per_sweep": base_ess_sweep.tolist(),
        "R_s_A2": R_s.tolist(),
        "median_R_s_A2": median_R,
        "wilcoxon_p_one_sided": float(p_one_sided),
        "median_wallclock_ratio_A2_A1": median_wc_ratio,
        "median_ess_per_sec_ratio_A2_A1": median_ess_sec_ratio,
        "gate3_pass": gate3_pass,
        "gate3_falsified": gate3_falsified,
        "gate4_pass": gate4_pass,
        "R_s_A4_fresh_z": R_s_A4.tolist(),
        "gate5a_as_predicted": gate5a_as_predicted,
        "R_s_A5_centered_jump": R_s_A5.tolist(),
        "gate5b_ok": gate5b_ok,
        "gate5b_void": gate5b_void,
        "verdict": verdict,
    }
    out_path = REPO_ROOT / "examples" / "whitened_alpha_jump_cheap_test_results.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nFull summary written to {out_path}")


if __name__ == "__main__":
    main()
