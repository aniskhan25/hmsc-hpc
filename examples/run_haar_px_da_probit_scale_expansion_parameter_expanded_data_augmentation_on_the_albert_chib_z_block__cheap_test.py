"""Cheap first test for the "Haar PX-DA Probit Scale Expansion" proposal
(parameter-expanded data augmentation on the Albert-Chib Z block).

CLAIM UNDER TEST. For a fully-observed, all-probit, mGamma=0 model, the
group G = (R_{>0}, x) acts on the augmented state by

    T_g: Z -> gZ, Beta -> gBeta, Gamma -> gGamma, Eta_r -> gEta_r (all r)

with Lambda, V/iV, Psi, Delta, AlphaInd, rhoInd, sigma held fixed. This
leaves the linear predictor L exactly equivariant (L -> gL) and the probit
likelihood exactly invariant (1{Z>0} = 1{gZ>0} for g>0), so the only
g-dependence in the augmented joint density is the quadratic form
S_tot = S_lik + S_beta + S_eta + S_gam, each of which scales as g^2 under
the action (checked analytically against hmsc/updaters/updateZ.py,
updateGammaV.py, updateEta.py -- see the conversation preceding this
script). By the Liu & Sabatti (2000) generalized-Gibbs/group-move theorem
with LEFT-HAAR measure dg/g on the multiplicative group, the exact
conditional is

    g^2 | theta ~ Gamma(shape = D/2, rate = S_tot/2),
    D = n_obs + nc*ns + nc*nt + sum_r np_r*nf_r

(shape D/2, NOT (D+1)/2 -- the proposer's own angle initially stated
(D+1)/2 and then corrected it; this was independently re-derived here
by hand from the N(0,I_D) toy case before writing any code: the Haar move
on a standard Gaussian must refresh ||x||^2 to its exact chi^2_D marginal,
which requires shape D/2 since g^2*||x||^2 ~ Gamma(D/2, 1/2) = chi^2_D
exactly under that choice and chi^2_(D+1) -- one degree of freedom too many
-- under (D+1)/2. Implemented as D/2 below.)

THIS DOES NOT REDUCE TO THE LEDGER: unlike failure #12 (Rao-Blackwellized
Z, which marginalizes Beta out of Z's conditional into a correlated
truncated MVN), this move marginalizes nothing -- `calculate_z_probit` in
hmsc/updaters/updateZ.py is called completely unmodified. Unlike Lie-Jump
(GL(nf) on Eta/Lambda, product-preserving, MH with Jacobian exponent
n_sites-n_species), this is a Gibbs draw (no accept/reject) on a
dilation group that genuinely changes L and requires the Z-augmentation
to exist at all. Unlike Intercept-Sweep (additive translation on the
Eta-Beta intercept direction), this is a multiplicative dilation touching
Z, Beta, Gamma, and all Eta blocks simultaneously.

Mandatory two-subprocess compile-then-sample pattern (macOS/ARM64
constraint), following run_intercept_sweep_gibbs_cheap_test.py /
run_lie_jump_mcmc_cheap_test.py directly as templates. Real updaters only:
updateZ, updateBetaLambda, updateGammaV, updateRhoInd, updateLambdaPriors,
updateEta, updateAlpha from hmsc/updaters/*.py, called unmodified. The
Haar move itself is a new, small Gibbs step built from scalar reductions
of quantities those updaters already compute (L, iD, iV, iWg, iUGamma) --
not a reimplementation of any updater's own sampling logic.

**Deviations from the proposer's own test design, for cheap-test speed**
(all noted explicitly, per this project's established convention -- see
run_intercept_sweep_gibbs_cheap_test.py's own deviation list):
  - Scale: 25 sites / 8 species / 2 factors / spatial_full (proposer's own
    numbers, D = 277 at this scale, as the proposer computed).
  - Burn-in/sweeps cut from the proposer's 150+1200 to 100+400, and
    N_REPLICATES from 6 to 5 -- mirrors the Intercept-Sweep cheap test's
    own reduction at the identical model scale, which is also why 25/8/2
    was chosen (an already-validated-cheap scale for this exact model
    shape on this machine).
  - THREE ARMS run: (A) baseline classical sweep, (B) exact Haar Gibbs
    move inserted between updateZ and updateBetaLambda, (C) placebo
    symmetric random-walk MH on log g at the same step scale (Control
    C2), exactly as the proposer specified.
  - Control C1 (mechanism-specificity dose-response across 3 signal
    levels, 2 arms x 3 reps x 3 levels) is NOT run in this first pass --
    it requires 3 additional simulated datasets and roughly doubles the
    script's runtime for a control that does not gate T1-T4. Flagged here
    as the explicit, honest scope cut (per Section 6: predicted-but-not-
    tested must be labeled, never presented as a result) and recommended
    as the next follow-up if T1-T4 pass.
  - sigma and updateNf are skipped (sigma is pinned at 1 for probit by
    construction and never touched; Nf is held fixed across the run so D
    does not change mid-chain), exactly as updateInterceptSweep's own
    cheap test skipped them for the same model shape.
  - updateAlpha (unpinned, real updater) IS included every sweep, unlike
    the Intercept-Sweep test which pinned alpha -- this proposal's
    mechanism is not alpha-dependent, so there is no reason to pin it; it
    is included for sweep realism instead.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SUBPROCESS_ENV = dict(os.environ)
_SUBPROCESS_ENV["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + _SUBPROCESS_ENV.get("PYTHONPATH", "")

N_SITES = 25
N_SPECIES = 8
N_FACTORS = 2
BURNIN = 100
RECORDED_SWEEPS = 400
N_REPLICATES = 5
SEED_SIMULATE = 99800001
SEED_BASE = 99950001

_COMPILE_SCRIPT = f"""
import sys
from pathlib import Path
import numpy as np
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])
dataset = simulate_spatial_latent_effect_dataset(
    n_sites={N_SITES}, n_species={N_SPECIES}, n_factors={N_FACTORS},
    distribution="probit", seed={SEED_SIMULATE},
)
model = HmscModel(
    Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
    study_design=dataset.study_design,
    random_levels={{
        "plot": {{
            "column": "plot", "type": "spatial_full",
            "coords": ["xcoord", "ycoord"], "nf": {N_FACTORS},
            "nfMin": {N_FACTORS}, "nfMax": {N_FACTORS},
        }}
    }},
)
compiled = model.compile(out_dir / "compiled", chains=1)
(out_dir / "init_json_path.txt").write_text(str(compiled.init_json))
"""

_RUN_SCRIPT = f"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import tensorflow as tf

from hmsc.utils.export_native_utils import load_native_params
from hmsc.updaters.updateZ import updateZ
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateGammaV import updateGammaV
from hmsc.updaters.updateRhoInd import updateRhoInd
from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
from hmsc.updaters.updateEta import updateEta
from hmsc.updaters.updateAlpha import updateAlpha

out_dir = Path(sys.argv[1])
replicate_index = int(sys.argv[2])
init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)
dtype = np.float64
nf = {N_FACTORS}
n_sites = {N_SITES}
n_species = {N_SPECIES}

# ---- Eligibility guard: exercised, not assumed ----
distr = modelData["distr"]
Yo = modelData["Yo"]
mGamma = priorHyperparams["mGamma"]
assert np.all(distr[:, 0] == 2), "Haar PX-DA move requires all-probit columns"
assert np.all(Yo), "Haar PX-DA move (as coded) requires fully-observed Y"
assert np.allclose(mGamma, 0.0), "Haar PX-DA move requires mGamma == 0"
assert modelData["C"] is None, "cheap test assumes no phylogeny (C is None) branch"

T = np.asarray(modelData["T"])      # [ns, nt]
iUGamma = np.asarray(priorHyperparams["iUGamma"])  # [nc*nt, nc*nt]
nc = modelDims["nc"]
ns = modelDims["ns"]
nt = modelDims["nt"]
nr = modelDims["nr"]
np_vec = np.asarray(modelDims["np"])
n_obs = int(np.sum(Yo))

iWg_full = np.asarray(rLHyperparams[0]["iWg"])  # [n_alpha_grid, n_units, n_units]

# D = Jacobian exponent of T_g: total # of coordinates scaled by g.
nf_vec = [int(np.asarray(initParList[0]["Lambda"][r]).shape[0]) for r in range(nr)]
D = n_obs + nc * ns + nc * nt + int(np.sum(np_vec * np.array(nf_vec)))
S_TOT_MIN = 1e-8

replicate_seed = {SEED_BASE} + replicate_index


def compute_L(params, data, rLHyperparams):
    X = np.asarray(params["Xeff"])
    Beta = np.asarray(params["Beta"])
    LFix = X @ Beta
    Pi = data["Pi"]
    LRanTotal = np.zeros_like(LFix)
    for r, rLPar in enumerate(rLHyperparams):
        Eta = np.asarray(params["Eta"][r])
        Lambda = np.asarray(params["Lambda"][r])
        xMat = rLPar.get("xMat")
        if xMat is None:
            LRan = Eta @ Lambda
        else:
            LRan = np.einsum("ih,ik,hjk->ij", Eta, np.asarray(xMat), Lambda)
        LRanTotal = LRanTotal + LRan[Pi[:, r]]
    return LFix + LRanTotal


def compute_S_tot(params, data, rLHyperparams):
    \"\"\"S_tot = S_lik + S_beta + S_eta + S_gam, the sufficient statistic of
    the exact Haar conditional g^2 ~ Gamma(D/2, S_tot/2). Every term here
    reuses quantities the real updaters already compute (L from updateZ's
    own formula, iD from updateZ, iV from updateGammaV, iWg from the
    spatial-prior rLHyperparams, iUGamma from priorHyperparams) -- no
    updater logic is reimplemented, only scalar reductions of their
    outputs.\"\"\"
    Z = np.asarray(params["Z"])
    iD = np.asarray(params["iD"])
    L = compute_L(params, data, rLHyperparams)
    S_lik = float(np.sum(iD * (Z - L) ** 2))

    Beta = np.asarray(params["Beta"])
    Gamma = np.asarray(params["Gamma"])
    iV = np.asarray(params["iV"])
    Mu = Gamma @ T.T
    E = Beta - Mu
    S_beta = float(np.einsum("cj,cd,dj->", E, iV, E))

    S_eta = 0.0
    for r, rLPar in enumerate(rLHyperparams):
        Eta_r = np.asarray(params["Eta"][r])
        if rLPar["sDim"] == 0:
            S_eta += float(np.sum(Eta_r ** 2))
        else:
            AlphaInd_r = np.asarray(params["AlphaInd"][r]).reshape(-1)
            nf_r = Eta_r.shape[1]
            for h in range(nf_r):
                iWg_h = iWg_full[int(AlphaInd_r[h])]
                eta_h = Eta_r[:, h]
                S_eta += float(eta_h @ iWg_h @ eta_h)

    gamma_vec = Gamma.T.reshape(-1)  # (t,c) flatten order, matching updateGammaV's own convention
    S_gam = float(gamma_vec @ iUGamma @ gamma_vec)

    S_tot = S_lik + S_beta + S_eta + S_gam
    return max(S_tot, S_TOT_MIN), (S_lik, S_beta, S_eta, S_gam)


def apply_scale(params, g):
    params["Z"] = np.asarray(params["Z"]) * g
    params["Beta"] = np.asarray(params["Beta"]) * g
    params["Gamma"] = np.asarray(params["Gamma"]) * g
    for r in range(nr):
        params["Eta"][r] = np.asarray(params["Eta"][r]) * g
    return params


def haar_gibbs_move(params, data, rLHyperparams, local_rng):
    \"\"\"Exact Gibbs draw: g^2 ~ Gamma(D/2, S_tot/2); theta <- T_g(theta).\"\"\"
    S_tot, _ = compute_S_tot(params, data, rLHyperparams)
    g2 = local_rng.gamma(shape=D / 2.0, scale=2.0 / S_tot)
    g = float(np.sqrt(max(g2, 1e-300)))
    return apply_scale(params, g), g


def haar_placebo_mh_move(params, data, rLHyperparams, local_rng, proposal_sd):
    \"\"\"Control C2: identical orbit, identical insertion point, but an
    exact symmetric random-walk MH step on log g instead of the closed-
    form Haar draw. log p(g) = D*log(g) - 0.5*g^2*S_tot + const, current
    state is g=1 (the orbit representative at the top of this move), so
    log alpha = min(0, D*log(g') - 0.5*(g'^2 - 1)*S_tot).\"\"\"
    S_tot, _ = compute_S_tot(params, data, rLHyperparams)
    log_g_prop = local_rng.normal(0.0, proposal_sd)
    g_prop = float(np.exp(log_g_prop))
    log_alpha = D * log_g_prop - 0.5 * (g_prop ** 2 - 1.0) * S_tot
    accept = np.log(local_rng.uniform()) < min(0.0, log_alpha)
    if accept:
        params = apply_scale(params, g_prop)
        return params, g_prop, True
    return params, 1.0, False


def classical_sweep(params, arm, local_rng, placebo_sd):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    info = {{}}
    if arm == "B":
        params, g = haar_gibbs_move(params, modelData, rLHyperparams, local_rng)
        info["g"] = g
    elif arm == "C":
        params, g, accepted = haar_placebo_mh_move(params, modelData, rLHyperparams, local_rng, placebo_sd)
        info["g"] = g
        info["accepted"] = accepted
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    return params, info


def tracked_scalars(params):
    Z = np.asarray(params["Z"])
    Beta = np.asarray(params["Beta"])
    Gamma = np.asarray(params["Gamma"])
    Lambda0 = np.asarray(params["Lambda"][0])
    Eta0 = np.asarray(params["Eta"][0])
    AlphaInd0 = np.asarray(params["AlphaInd"][0]).reshape(-1)

    rho_sq = np.sum(Z ** 2) + np.sum(Beta ** 2) + np.sum(Gamma ** 2) + np.sum(Eta0 ** 2)
    q1 = 0.5 * np.log(max(rho_sq, 1e-300))
    q2 = float(np.mean(Beta[0, :]))
    LamTLam = Lambda0.T @ Lambda0
    off_diag_mask = ~np.eye(LamTLam.shape[0], dtype=bool)
    q3 = float(np.mean(LamTLam[off_diag_mask])) if LamTLam.shape[0] > 1 else 0.0
    q4 = 0.0
    for h in range(Eta0.shape[1]):
        iWg_h = iWg_full[int(AlphaInd0[h])]
        eta_h = Eta0[:, h]
        q4 += float(eta_h @ iWg_h @ eta_h)
    return q1, q2, q3, q4


def run_branch(arm, tf_seed, np_seed, placebo_sd):
    tf.random.set_seed(tf_seed)
    local_rng = np.random.default_rng(np_seed)
    params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}

    q_series = []
    g_series = []
    accept_series = []
    t_start = time.perf_counter()
    for sweep in range({BURNIN} + {RECORDED_SWEEPS}):
        params, info = classical_sweep(params, arm, local_rng, placebo_sd)
        if sweep >= {BURNIN}:
            q_series.append(tracked_scalars(params))
            if "g" in info:
                g_series.append(info["g"])
            if "accepted" in info:
                accept_series.append(bool(info["accepted"]))
    elapsed = time.perf_counter() - t_start
    sec_per_sweep = elapsed / ({BURNIN} + {RECORDED_SWEEPS})
    q_series = np.array(q_series)  # [RECORDED_SWEEPS, 4]
    return {{
        "q": q_series.tolist(),
        "g": g_series,
        "accept": accept_series,
        "sec_per_sweep": sec_per_sweep,
    }}


proposal_sd = 1.0 / np.sqrt(2.0 * D)
result = {{"D": D, "proposal_sd": proposal_sd}}
for arm_name in ["A", "B", "C"]:
    base_seed = replicate_seed * 10 + {{"A": 0, "B": 1, "C": 2}}[arm_name]
    result[arm_name] = run_branch(arm_name, base_seed * 2, base_seed * 2 + 1, proposal_sd)

(out_dir / f"replicate_{{replicate_index}}.json").write_text(json.dumps(result))
print(f"replicate {{replicate_index}} done (D={{D}})", flush=True)
"""


def main() -> None:
    import tempfile
    import numpy as np
    import tensorflow as tf
    import tensorflow_probability as tfp

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_script_path = out_dir / "compile.py"
        compile_script_path.write_text(_COMPILE_SCRIPT)

        print("compiling HmscModel once (subprocess, shared across all replicates)...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True, env=_SUBPROCESS_ENV,
        )

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT)

        replicate_results = []
        for rep in range(N_REPLICATES):
            print(f"\\nreplicate {rep+1}/{N_REPLICATES} ({BURNIN} burn-in + "
                  f"{RECORDED_SWEEPS} sweeps x 3 arms, subprocess, seeded)...", flush=True)
            subprocess.run(
                [sys.executable, str(run_script_path), str(out_dir), str(rep)],
                cwd=REPO_ROOT, check=True, env=_SUBPROCESS_ENV,
            )
            replicate_results.append(json.loads((out_dir / f"replicate_{rep}.json").read_text()))

    D = replicate_results[0]["D"]
    proposal_sd = replicate_results[0]["proposal_sd"]
    print(f"\\nD (Jacobian exponent) = {D}, predicted per-step sd(log g) = 1/sqrt(2D) = {proposal_sd:.4f}")

    def ess(series_1d):
        return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d)).numpy())

    qnames = ["q1_log_rho", "q2_mean_intercept", "q3_lambda_offdiag", "q4_S_eta"]
    scalars = {"A": {}, "B": {}, "C": {}}
    for arm in ["A", "B", "C"]:
        for qi, qname in enumerate(qnames):
            scalars[arm][qname] = [np.array(r[arm]["q"])[:, qi] for r in replicate_results]

    print("\\n=== PER-REPLICATE ESS AND MEANS ===")
    summary = {"D": D, "proposal_sd": proposal_sd}
    ess_table = {}   # [arm][qname] -> list of ess over replicates
    mean_table = {}  # [arm][qname] -> list of replicate means
    sd_table = {}
    for arm in ["A", "B", "C"]:
        ess_table[arm] = {}
        mean_table[arm] = {}
        sd_table[arm] = {}
        for qname in qnames:
            series_list = scalars[arm][qname]
            ess_vals = [ess(s) for s in series_list]
            means = [float(s.mean()) for s in series_list]
            sds = [float(s.std(ddof=1)) for s in series_list]
            ess_table[arm][qname] = ess_vals
            mean_table[arm][qname] = means
            sd_table[arm][qname] = sds
            print(f"  [{arm}][{qname}] ess={np.round(ess_vals,1).tolist()} mean={np.round(means,4).tolist()}")

    # ---- Free diagnostic R (arm A only): does the exact move refresh the
    # orbit coordinate in one step, or does it itself random-walk? ----
    q1_sds_A = sd_table["A"]["q1_log_rho"]
    R_per_rep = [sd / proposal_sd for sd in q1_sds_A]
    R_median = float(np.median(R_per_rep))
    print(f"\\n=== FREE DIAGNOSTIC: R = sd_marginal(q1) / (1/sqrt(2D)) ===")
    print(f"R per replicate (arm A): {np.round(R_per_rep, 3).tolist()}")
    print(f"R median = {R_median:.3f}  "
          f"(R~=1: single-step refresh, large gain plausible; R>>1: move itself random-walks, low ceiling; "
          f"R<<1: move is a numerical no-op)")
    summary["R_median"] = R_median
    summary["R_per_rep"] = R_per_rep

    # ---- T1: correctness gate (combined-MCSE, both branches, per commit 00a8d1d) ----
    print("\\n=== T1: CORRECTNESS GATE (3x combined-MCSE vs arm A, per qname) ===")
    correctness_ok = True
    correctness_detail = {}
    for qname in qnames:
        mean_A = np.array(mean_table["A"][qname])
        mcse_A = float(mean_A.std(ddof=1) / np.sqrt(len(mean_A)))
        pooled_mean_A = float(mean_A.mean())
        correctness_detail[qname] = {"pooled_mean_A": pooled_mean_A, "mcse_A": mcse_A}
        for arm_x in ["B", "C"]:
            mean_X = np.array(mean_table[arm_x][qname])
            mcse_X = float(mean_X.std(ddof=1) / np.sqrt(len(mean_X)))
            pooled_mean_X = float(mean_X.mean())
            tol = 3.0 * np.sqrt(mcse_A ** 2 + mcse_X ** 2)
            diff = abs(pooled_mean_A - pooled_mean_X)
            ok = diff <= tol
            correctness_ok = correctness_ok and ok
            correctness_detail[qname][arm_x] = {
                "pooled_mean": pooled_mean_X, "mcse": mcse_X, "diff": diff, "tol_3mcse": tol, "ok": ok,
            }
            print(f"  [{qname}] A vs {arm_x}: |{pooled_mean_A:.4f} - {pooled_mean_X:.4f}| = {diff:.4f} "
                  f"vs 3*sqrt(mcseA^2+mcseX^2) = {tol:.4f} -> {'OK' if ok else 'VIOLATION'}")
    summary["correctness_ok"] = bool(correctness_ok)
    summary["correctness_detail"] = correctness_detail

    # ---- T2/T3: efficiency (ESS/sec ratio B/A) on the 4 pre-registered scalars ----
    sec_per_sweep_A = [r["A"]["sec_per_sweep"] for r in replicate_results]
    sec_per_sweep_B = [r["B"]["sec_per_sweep"] for r in replicate_results]
    sec_per_sweep_C = [r["C"]["sec_per_sweep"] for r in replicate_results]

    print("\\n=== T2/T3: ESS/sec RATIO (B/A), per pre-registered scalar ===")
    ess_per_sec_ratios = {}
    n_scalars_ge_150 = 0
    any_below_090 = False
    for qname in qnames:
        ratios = []
        for i in range(len(replicate_results)):
            essA = ess_table["A"][qname][i]
            essB = ess_table["B"][qname][i]
            eps_per_sec_A = essA / sec_per_sweep_A[i] / (BURNIN + RECORDED_SWEEPS)
            eps_per_sec_B = essB / sec_per_sweep_B[i] / (BURNIN + RECORDED_SWEEPS)
            ratios.append(eps_per_sec_B / eps_per_sec_A if eps_per_sec_A > 0 else float("nan"))
        median_ratio = float(np.median(ratios))
        ess_per_sec_ratios[qname] = {"ratios": ratios, "median": median_ratio}
        if median_ratio >= 1.50:
            n_scalars_ge_150 += 1
        if median_ratio < 0.90:
            any_below_090 = True
        print(f"  [{qname}] ESS/sec ratio (B/A) per replicate = {np.round(ratios,3).tolist()}  "
              f"median = {median_ratio:.3f}")
    summary["ess_per_sec_ratios"] = ess_per_sec_ratios

    # ---- T4: wall-clock sec/sweep ratio (B/A) ----
    mean_sec_A = float(np.mean(sec_per_sweep_A))
    mean_sec_B = float(np.mean(sec_per_sweep_B))
    mean_sec_C = float(np.mean(sec_per_sweep_C))
    sec_ratio_BA = mean_sec_B / mean_sec_A
    print(f"\\n=== T4: WALL-CLOCK sec/sweep ratio (B/A) ===")
    print(f"mean sec/sweep: A={mean_sec_A:.5f} B={mean_sec_B:.5f} C={mean_sec_C:.5f}  "
          f"ratio B/A = {sec_ratio_BA:.3f}  (bar: <= 1.10)")
    summary["mean_sec_per_sweep"] = {"A": mean_sec_A, "B": mean_sec_B, "C": mean_sec_C}
    summary["sec_ratio_BA"] = sec_ratio_BA

    # ---- Control C2: exact Haar (B) vs placebo random-walk MH (C) ----
    print("\\n=== CONTROL C2: exact Haar (B) vs placebo random-walk MH (C) ===")
    accept_rates = [float(np.mean(r["C"]["accept"])) if len(r["C"]["accept"]) > 0 else float("nan")
                     for r in replicate_results]
    mean_accept = float(np.mean(accept_rates))
    print(f"Arm C acceptance rate per replicate: {np.round(accept_rates,3).tolist()}  mean={mean_accept:.3f} "
          f"(manipulation check: must be in (0.05, 0.99))")
    c2_manip_ok = 0.05 < mean_accept < 0.99

    # ESJD of log(rho) = q1 for B vs C (rho = exp(q1), log rho = q1 directly, so
    # squared jump distance of q1 is already the ESJD of log rho).
    def esjd(series_1d):
        d = np.diff(series_1d)
        return float(np.mean(d ** 2))

    esjd_B = [esjd(np.array(r["B"]["q"])[:, 0]) for r in replicate_results]
    esjd_C = [esjd(np.array(r["C"]["q"])[:, 0]) for r in replicate_results]
    esjd_ratio = float(np.median(np.array(esjd_B) / np.array(esjd_C)))
    ess_sec_q1_B = [ess_table["B"]["q1_log_rho"][i] / sec_per_sweep_B[i] / (BURNIN + RECORDED_SWEEPS)
                    for i in range(len(replicate_results))]
    ess_sec_q1_C = [ess_table["C"]["q1_log_rho"][i] / sec_per_sweep_C[i] / (BURNIN + RECORDED_SWEEPS)
                    for i in range(len(replicate_results))]
    ess_sec_ratio_BC = float(np.median(np.array(ess_sec_q1_B) / np.array(ess_sec_q1_C)))
    print(f"ESJD(q1) ratio (B/C), median = {esjd_ratio:.3f}")
    print(f"ESS/sec(q1) ratio (B/C), median = {ess_sec_ratio_BC:.3f}  (bar: both >= 1.3 for C2 SUPPORTED)")

    if not c2_manip_ok:
        c2_outcome = "INCONCLUSIVE (arm C acceptance rate outside (0.05, 0.99))"
    elif esjd_ratio >= 1.3 and ess_sec_ratio_BC >= 1.3:
        c2_outcome = "SUPPORTED (exact Haar beats placebo RW by >= 1.3x on both ESJD and ESS/sec)"
    else:
        c2_outcome = "REFUTED (B ~= C: gain, if any, not attributable to the closed-form Haar conditional)"
    print(f"C2 outcome: {c2_outcome}")
    summary["control_c2"] = {
        "mean_accept_rate_C": mean_accept, "manip_ok": c2_manip_ok,
        "esjd_ratio_BC": esjd_ratio, "ess_per_sec_ratio_BC": ess_sec_ratio_BC, "outcome": c2_outcome,
    }
    summary["control_c1"] = "NOT RUN in this cheap-test pass (see script docstring deviation list); INCONCLUSIVE by omission."

    print("\\n=== FALSIFICATION VERDICT (proposal's own pre-registered T1-T4) ===")
    t1 = correctness_ok
    t2 = n_scalars_ge_150 >= 2
    t3 = not any_below_090
    t4 = sec_ratio_BA <= 1.10
    print(f"T1 correctness (blocking): {'PASS' if t1 else 'FAIL'}")
    print(f"T2 efficiency (>=1.50x on >=2/4 scalars): {n_scalars_ge_150}/4 scalars cleared -> {'PASS' if t2 else 'FAIL'}")
    print(f"T3 no-net-harm (no scalar < 0.90x): {'PASS' if t3 else 'FAIL'}")
    print(f"T4 wall-clock (sec/sweep ratio B/A <= 1.10): {sec_ratio_BA:.3f} -> {'PASS' if t4 else 'FAIL'}")

    if not t1:
        verdict = "FALSIFIED: correctness violation on T1 -- no efficiency number is interpreted as a finding."
    elif not (t2 and t3 and t4):
        verdict = "FALSIFIED: T1 passes but T2/T3/T4 did not all clear the proposal's own pre-registered bar."
    else:
        verdict = "NOT falsified by this cheap pass: T1-T4 all clear. Recommend Control C1 (dose-response) and the proposer's full-scale design before any production claim."
    print(verdict)
    summary["verdict"] = verdict
    summary["T1_T2_T3_T4"] = {"T1": t1, "T2": t2, "T3": t3, "T4": t4}

    out_summary_path = REPO_ROOT / "examples" / "haar_px_da_probit_scale_expansion_cheap_test_results.json"
    out_summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\\nFull summary written to {out_summary_path}")


if __name__ == "__main__":
    main()
