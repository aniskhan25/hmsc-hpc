"""Cheap test for the "Gamma-Beta ASIS Interweaving (centered/non-centered
interweaving of the trait-level hierarchical regression)" proposal.

Claim under test: `hmsc/updaters/updateGammaV.py` only ever draws
`Gamma ~ p(Gamma | Beta, iV, T)` -- the CENTERED-parameterization (CP)
conditional, in which the data (Z, X, iD) enter Gamma's draw ONLY through
Beta. Define the ancillary residual `E = Beta - Gamma @ T.T`. Because
`p(E | Gamma, V) = p(E | V)` does not depend on Gamma, `E` is ancillary for
Gamma, and conditioning on `E` instead of `Beta` gives a second, exact,
NON-CENTERED (NCP) full conditional for Gamma in which the V-prior term
drops out entirely and the data enter directly through the likelihood
(`X @ (Gamma @ T.T) ` appears linearly in `Z`). Composing the existing CP
draw (already in production) with one NCP draw -- Yu & Meng (2011) ASIS /
Papaspiliopoulos-Roberts-Skold interweaving -- is proposed as a new exact
Gibbs move, inserted immediately after `updateGammaV` in the sweep.

Analytic verification done BEFORE writing this script (by hand, against
the live code, not from memory):
  - `updateGammaV.py` lines 44-61 (C is None branch): confirmed Z, iD, X
    are absent from Gamma's CP conditional; only Beta, iV, T enter. The
    CP precision/mean are `iSigmaGamma = iUGamma + kron(T'T, iV)`,
    `mg0 = iUGamma @ mGamma + vec_(t,c)(iV @ Beta @ T)` with vectorization
    `g[t*nc+c] = Gamma[c,t]` (line 71's `reshape([nt,nc])` then transpose).
  - `updateBetaLambda.py` (C is None, nr>0 or 0 branch): confirmed
    `Beta[:,j] ~ N(Gamma@T[j,:], V)` via `iK = iV` (or block-diag with the
    Lambda-prior block when nr>0), and
    `Z[:,j] ~ N(X@Beta[:,j] + sum_r gather(Eta_r,Pi[:,r])@Lambda_r[:,j], diag(1/iD[:,j]))`.
  - Substituting `Beta = Gamma@T.T + E` into the Z-likelihood: the
    regressor on Gamma is `a_{(i,j),(t,c)} = X[i,c]*T[j,t]`, giving
    `Prec[(t,c),(t',c')] = sum_j T[j,t]T[j,t'] (X' diag(iD[:,j]) X)[c,c']`
    and `lin[(t,c)] = (X.T @ (iD*S) @ T)[c,t]` with
    `S = Z - R - X@E`, `R = sum_r gather(Eta_r,Pi[:,r])@Lambda_r`. Checked
    by hand term-by-term (see the proposal document for the full
    derivation); reproduced here in code as `Plik`/`blik`.
  - The CP->(Gamma,E) map is linear, block-triangular, unit-Jacobian
    diagonal blocks -> `|det J| = 1` exactly, so no Jacobian correction is
    needed when switching parameterizations.
  - At `a=0` the general-`a` family collapses algebraically to EXACTLY
    `updateGammaV`'s own CP formula (`Prec(0) = iUGamma + kron(T'T,iV)`,
    `lin(0) = iUGamma@mGamma + vec_(t,c)(iV@Beta@T)`, `Beta_new = Beta`),
    which is the SHAM control used below.

No inspectable mathematical flaw was found: this is a legitimate,
well-posed ASIS move, distinct from both ledger entries
`updateInterceptSweep.py` (likelihood-NULL Eta<->Beta[0,:] translation,
requires an intercept column, Eta/Beta[0,:] block) and `updateLieJump.py`
(GL(nf) rotation entirely inside Eta/Lambda) -- this move touches
Gamma<->Beta (trait-regression block), needs no intercept column, and
changes the likelihood value (unlike Intercept-Sweep's exact invariance).
So it is run here, not falsified by inspection.

Mandatory two-subprocess compile-then-sample pattern (macOS/ARM64
constraint), following `run_intercept_sweep_gibbs_cheap_test.py` as a
working template. All updaters called are the REAL ones from
`hmsc/updaters/*.py`; the only new code is the ASIS move itself
(`gamma_beta_asis`, implementing the proposal's own closed-form family),
no reimplementation of any existing updater.

**Deviations from the proposer's own test design, logged explicitly**:
  - Secondary metric restricted to `Beta[0,:].mean()` (the intercept
    covariate's species-mean) rather than all `nc` covariates, to keep
    the script a single clean number per branch; the primary metric
    already covers all three Gamma components via a min-over-c ESS/sec.
  - `k_hat` is recorded only in the baseline branch's RECORDED window
    (post burn-in), not burn-in sweeps, since that is the window the
    efficiency metrics themselves are computed over.
  - Config B runs only (baseline, ASIS) per the proposal's own design
    (no sham needed there); Config A runs all three branches.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

N_SITES = 12
N_SPECIES = 40
N_FACTORS = 2
BURNIN = 150
RECORDED_SWEEPS = 600
N_REPLICATES = 5
SEED_SIMULATE_A = 99700001
SEED_SIMULATE_B = 99700002
SEED_BASE = 99700101
BETA_SCALE_A = 0.02   # strong shrinkage, predicted k_hat ~ 0.21
BETA_SCALE_B = 1.20   # weak shrinkage, predicted k_hat ~ 0.94

_COMPILE_SCRIPT = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from pathlib import Path
import numpy as np
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])

def build(tag, seed, beta_scale):
    dataset = simulate_spatial_latent_effect_dataset(
        n_sites={N_SITES}, n_species={N_SPECIES}, n_factors={N_FACTORS},
        distribution="probit", seed=seed, beta_scale=beta_scale,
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
    compiled = model.compile(out_dir / f"compiled_{{tag}}", chains=1)
    (out_dir / f"init_json_path_{{tag}}.txt").write_text(str(compiled.init_json))

build("A", {SEED_SIMULATE_A}, {BETA_SCALE_A})
build("B", {SEED_SIMULATE_B}, {BETA_SCALE_B})
"""

_RUN_SCRIPT = f"""
import json
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
import time
from pathlib import Path
import numpy as np
import tensorflow as tf

from hmsc.utils.export_native_utils import load_native_params
from hmsc.utils.tfla_utils import kron
from hmsc.updaters.updateZ import updateZ
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateGammaV import updateGammaV
from hmsc.updaters.updateRhoInd import updateRhoInd
from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
from hmsc.updaters.updateEta import updateEta
from hmsc.updaters.updateAlpha import updateAlpha

out_dir = Path(sys.argv[1])
replicate_index = int(sys.argv[2])
dtype = np.float64

configs = {{}}
for tag in ["A", "B"]:
    init_json = (out_dir / f"init_json_path_{{tag}}.txt").read_text().strip()
    modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
        load_native_params(init_json)
    )
    configs[tag] = dict(
        modelDims=modelDims, modelData=modelData, priorHyperparams=priorHyperparams,
        rLHyperparams=rLHyperparams, initParList=initParList,
    )

replicate_seed = {SEED_BASE} + replicate_index


def gamma_beta_asis(params, modelData, priorHyperparams, a, rng):
    \"\"\"One exact Gibbs draw of Gamma from the a-family of (partially)
    non-centered conditionals, then maps back to Beta. a=0 reproduces
    updateGammaV's own centered conditional exactly (sham); a=1 is the
    fully non-centered (ancillary) conditional (ASIS).\"\"\"
    Beta = np.asarray(params["Beta"])      # [nc, ns]
    Gamma = np.asarray(params["Gamma"])    # [nc, nt]
    iV = np.asarray(params["iV"])          # [nc, nc]
    T = np.asarray(modelData["T"])         # [ns, nt]
    X = np.asarray(params["Xeff"])         # [ny, nc]
    Z = np.asarray(params["Z"])            # [ny, ns]
    iD = np.asarray(params["iD"])          # [ny, ns]
    Pi = np.asarray(modelData["Pi"])       # [ny, nr]
    EtaList = [np.asarray(e) for e in params["Eta"]]
    LambdaList = [np.asarray(l) for l in params["Lambda"]]
    mGamma = np.asarray(priorHyperparams["mGamma"])     # [nc*nt]
    iUGamma = np.asarray(priorHyperparams["iUGamma"])   # [nc*nt, nc*nt]

    nc, ns = Beta.shape
    nt = Gamma.shape[-1]
    nr = len(EtaList)

    GammaT = Gamma @ T.T                     # [nc, ns]
    E = Beta - a * GammaT                    # [nc, ns]

    R = np.zeros_like(Z)
    for r in range(nr):
        R = R + EtaList[r][Pi[:, r]] @ LambdaList[r]
    S = Z - R - X @ E                        # [ny, ns]

    # --- NCP (likelihood) term, weight a**2 ---
    XtDX = np.einsum("ic,ij,ik->jck", X, iD, X)              # [ns, nc, nc]
    Plik = np.einsum("jt,jf,jck->tcfk", T, T, XtDX).reshape(nt * nc, nt * nc)
    blik_ct = X.T @ (iD * S) @ T                              # [nc, nt]
    blik = blik_ct.T.reshape(-1)                              # vec_(t,c), c fastest

    # --- CP (prior/V) term, weight (1-a)**2 ---
    TtT = T.T @ T                                             # [nt, nt]
    Pcp = kron(TtT, iV).numpy() if hasattr(kron(TtT, iV), "numpy") else np.asarray(kron(TtT, iV))
    lin_cp_ct = iV @ E @ T                                    # [nc, nt]
    lin_cp = lin_cp_ct.T.reshape(-1)

    Prec = iUGamma + (1 - a) ** 2 * Pcp + a ** 2 * Plik
    lin = iUGamma @ mGamma + (1 - a) * lin_cp + a * blik

    L = np.linalg.cholesky(Prec)
    mean = np.linalg.solve(L.T, np.linalg.solve(L, lin))
    z = rng.normal(size=nt * nc)
    g = mean + np.linalg.solve(L.T, z)
    Gamma_new = g.reshape(nt, nc).T          # Gamma[c,t] = g[t*nc+c]

    Beta_new = E + a * (Gamma_new @ T.T)
    return Gamma_new, Beta_new


def measure_k_hat(params):
    \"\"\"k_hat = mean over species of trace(A_j (A_j + iV)^-1) / nc,
    A_j = X' diag(iD[:,j]) X. Realized shrinkage fraction (not assumed).\"\"\"
    X = np.asarray(params["Xeff"])
    iD = np.asarray(params["iD"])
    iV = np.asarray(params["iV"])
    nc = X.shape[1]
    ns = iD.shape[1]
    XtDX = np.einsum("ic,ij,ik->jck", X, iD, X)  # [ns, nc, nc]
    vals = []
    for j in range(ns):
        Aj = XtDX[j]
        vals.append(np.trace(Aj @ np.linalg.inv(Aj + iV)) / nc)
    return float(np.mean(vals))


def classical_sweep(params, modelData, priorHyperparams, modelDims, rLHyperparams):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    return params


def tail_sweep(params, modelData, priorHyperparams, modelDims, rLHyperparams):
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    return params


def run_branch(tag, a_or_none, np_seed, record_k=False):
    cfg = configs[tag]
    modelDims, modelData = cfg["modelDims"], cfg["modelData"]
    priorHyperparams, rLHyperparams = cfg["priorHyperparams"], cfg["rLHyperparams"]
    init = cfg["initParList"][0]

    # Eligibility assertions (blocking, checked once).
    assert modelData["C"] is None, "phylogeny present, move not eligible"
    Xeff0 = np.asarray(init["Xeff"])
    assert len(Xeff0.shape) == 2, "rank-3 Xeff not eligible for this test"
    assert modelDims["ncsel"] == 0, "ncsel>0 not eligible for this test"
    assert modelDims["ncRRR"] == 0, "ncRRR>0 not eligible for this test"
    T = np.asarray(modelData["T"])
    assert T.shape == (modelDims["ns"], 1), f"T shape {{T.shape}} != (ns,1)"

    rng = np.random.default_rng(np_seed)
    tf.random.set_seed(np_seed)
    params = {{key: (list(value) if isinstance(value, list) else value) for key, value in init.items()}}

    gamma_series = []  # list of [Gamma[0,0], Gamma[1,0], Gamma[2,0]]
    beta0_series = []  # Beta[0,:].mean()
    sigma_series = []
    k_series = []
    t0 = time.time()
    for sweep in range({BURNIN} + {RECORDED_SWEEPS}):
        params = classical_sweep(params, modelData, priorHyperparams, modelDims, rLHyperparams)
        if a_or_none is not None:
            params["Gamma"], params["Beta"] = gamma_beta_asis(params, modelData, priorHyperparams, a_or_none, rng)
        params = tail_sweep(params, modelData, priorHyperparams, modelDims, rLHyperparams)
        if sweep >= {BURNIN}:
            G = np.asarray(params["Gamma"])
            gamma_series.append(G[:, 0].tolist())
            beta0_series.append(float(np.mean(np.asarray(params["Beta"])[0, :])))
            sigma_series.append(float(np.mean(np.asarray(params["sigma"]))))
            if record_k:
                k_series.append(measure_k_hat(params))
    wall = time.time() - t0
    return {{
        "gamma": gamma_series, "beta0": beta0_series, "sigma": sigma_series,
        "k_hat": k_series, "wall_sec": wall,
    }}


result = {{}}
# --- Config A: strong shrinkage, three branches ---
base_seed_a = replicate_seed * 10 + 1
result["A_baseline"] = run_branch("A", None, base_seed_a * 3, record_k=True)
result["A_asis"] = run_branch("A", 1.0, base_seed_a * 3 + 1)
result["A_sham"] = run_branch("A", 0.0, base_seed_a * 3 + 2)

# --- Config B: weak shrinkage, two branches ---
base_seed_b = replicate_seed * 10 + 2
result["B_baseline"] = run_branch("B", None, base_seed_b * 3, record_k=True)
result["B_asis"] = run_branch("B", 1.0, base_seed_b * 3 + 1)

(out_dir / f"replicate_{{replicate_index}}.json").write_text(json.dumps(result))
print(f"replicate {{replicate_index}} done", flush=True)
"""


def main() -> None:
    import numpy as np
    import tensorflow as tf
    import tensorflow_probability as tfp

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_script_path = out_dir / "compile.py"
        compile_script_path.write_text(_COMPILE_SCRIPT)

        print("compiling HmscModel (configs A, B) once (subprocess, shared across replicates)...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True,
        )

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT)

        replicate_results = []
        for rep in range(N_REPLICATES):
            print(f"\nreplicate {rep + 1}/{N_REPLICATES} ({BURNIN} burn-in + {RECORDED_SWEEPS} "
                  f"sweeps x 5 branches, subprocess, seeded)...", flush=True)
            subprocess.run(
                [sys.executable, str(run_script_path), str(out_dir), str(rep)],
                cwd=REPO_ROOT, check=True,
            )
            replicate_results.append(json.loads((out_dir / f"replicate_{rep}.json").read_text()))

    def ess(series_1d):
        return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d)).numpy())

    def branch_stats(branches_key):
        """Per-replicate: worst-of-3 Gamma-component ESS/sec, Beta0 ESS/sec,
        wall-clock, and pooled mean/sd for correctness."""
        min_gamma_ess_per_sec = []
        beta0_ess_per_sec = []
        wall_secs = []
        gamma_means = []  # [nc] per replicate (pooled over sweeps)
        gamma_sds = []
        sigma_means = []
        for r in replicate_results:
            b = r[branches_key]
            gamma_arr = np.array(b["gamma"])  # [n_sweeps, nc]
            wall = b["wall_sec"]
            ess_components = [ess(gamma_arr[:, c]) for c in range(gamma_arr.shape[1])]
            min_ess = min(ess_components)
            min_gamma_ess_per_sec.append(min_ess / wall)
            beta0_ess_per_sec.append(ess(np.array(b["beta0"])) / wall)
            wall_secs.append(wall)
            gamma_means.append(gamma_arr.mean(axis=0))
            gamma_sds.append(gamma_arr.std(axis=0, ddof=1))
            sigma_means.append(float(np.mean(b["sigma"])))
        return {
            "min_gamma_ess_per_sec": np.array(min_gamma_ess_per_sec),
            "beta0_ess_per_sec": np.array(beta0_ess_per_sec),
            "wall_secs": np.array(wall_secs),
            "gamma_means": np.array(gamma_means),   # [N_REPLICATES, nc]
            "gamma_sds": np.array(gamma_sds),
            "sigma_means": np.array(sigma_means),
        }

    stats = {}
    for key in ["A_baseline", "A_asis", "A_sham", "B_baseline", "B_asis"]:
        stats[key] = branch_stats(key)

    # k_hat: measured in baseline branches only, pooled over replicates and recorded sweeps.
    k_hat_A = np.mean([np.mean(r["A_baseline"]["k_hat"]) for r in replicate_results])
    k_hat_B = np.mean([np.mean(r["B_baseline"]["k_hat"]) for r in replicate_results])

    def mcse_combined(means_a, means_b):
        se_a = means_a.std(ddof=1) / np.sqrt(len(means_a))
        se_b = means_b.std(ddof=1) / np.sqrt(len(means_b))
        return np.sqrt(se_a ** 2 + se_b ** 2)

    print("\n=== GATE 0: CORRECTNESS (Config A: baseline vs ASIS, baseline vs SHAM) ===")
    gate0_ok = True
    for move_key in ["A_asis", "A_sham"]:
        base = stats["A_baseline"]
        move = stats[move_key]
        for c in range(base["gamma_means"].shape[1]):
            pooled_base = base["gamma_means"][:, c].mean()
            pooled_move = move["gamma_means"][:, c].mean()
            tol = 2 * mcse_combined(base["gamma_means"][:, c], move["gamma_means"][:, c])
            diff = abs(pooled_move - pooled_base)
            ok = diff <= tol
            gate0_ok = gate0_ok and ok
            sd_ratio = move["gamma_sds"][:, c].mean() / base["gamma_sds"][:, c].mean()
            sd_ok = 0.90 <= sd_ratio <= 1.10
            gate0_ok = gate0_ok and sd_ok
            print(f"  [{move_key}] Gamma[{c},0]: base={pooled_base:+.4f} move={pooled_move:+.4f} "
                  f"diff={diff:.4f} tol={tol:.4f} -> {'OK' if ok else 'VIOLATION'}; "
                  f"sd_ratio={sd_ratio:.3f} -> {'OK' if sd_ok else 'VIOLATION'}")
        pooled_base_sigma = base["sigma_means"].mean()
        pooled_move_sigma = move["sigma_means"].mean()
        tol_sigma = 2 * mcse_combined(base["sigma_means"], move["sigma_means"]) if base["sigma_means"].std() > 0 or move["sigma_means"].std() > 0 else 1e-9
        diff_sigma = abs(pooled_move_sigma - pooled_base_sigma)
        sigma_ok = diff_sigma <= max(tol_sigma, 1e-9)
        gate0_ok = gate0_ok and sigma_ok
        print(f"  [{move_key}] mean sigma: base={pooled_base_sigma:.4f} move={pooled_move_sigma:.4f} "
              f"diff={diff_sigma:.6f} -> {'OK' if sigma_ok else 'VIOLATION'}")

    print(f"\nGATE 0 verdict: {'PASS' if gate0_ok else 'FAIL'}")

    print("\n=== GATE 1: CONTROL VALIDITY (measured k_hat) ===")
    print(f"  Config A (strong-shrinkage target) k_hat = {k_hat_A:.4f}  (need <= 0.35)")
    print(f"  Config B (weak-shrinkage target)   k_hat = {k_hat_B:.4f}  (need >= 0.85)")
    gate1_ok = (k_hat_A <= 0.35) and (k_hat_B >= 0.85)
    print(f"GATE 1 verdict: {'PASS' if gate1_ok else 'FAIL'}")

    def ratio_summary(move_key, base_key="A_baseline", metric="min_gamma_ess_per_sec"):
        r = stats[move_key][metric] / stats[base_key][metric]
        return r

    print("\n=== THRESHOLD 2: EFFICIENCY, PRIMARY (Config A, ASIS vs baseline) ===")
    ratio_A_primary = ratio_summary("A_asis", "A_baseline", "min_gamma_ess_per_sec")
    med_A_primary = float(np.median(ratio_A_primary))
    print(f"  per-replicate ratios: {[round(x,3) for x in ratio_A_primary.tolist()]}")
    print(f"  median ESS/sec ratio (ASIS/baseline, worst Gamma component) = {med_A_primary:.3f}  (need >= 3.0, range must exclude 1.0)")
    excludes_1 = (ratio_A_primary.min() > 1.0) or (ratio_A_primary.max() < 1.0)
    threshold2_pass = (med_A_primary >= 3.0) and excludes_1
    threshold2_subthreshold = (1.2 <= med_A_primary < 3.0)
    print(f"  range excludes 1.0x: {excludes_1}")
    print(f"THRESHOLD 2 verdict: {'PASS' if threshold2_pass else ('SUB-THRESHOLD POSITIVE' if threshold2_subthreshold else 'FALSIFIED')}")

    print("\n=== Secondary metric: Beta[0,:] species-mean ESS/sec (Config A, ASIS vs baseline) ===")
    ratio_A_secondary = ratio_summary("A_asis", "A_baseline", "beta0_ess_per_sec")
    med_A_secondary = float(np.median(ratio_A_secondary))
    print(f"  per-replicate ratios: {[round(x,3) for x in ratio_A_secondary.tolist()]}")
    print(f"  median ratio = {med_A_secondary:.3f}")

    print("\n=== THRESHOLD 3: MECHANISM, DOSE-RESPONSE (Config B, ASIS vs baseline) ===")
    ratio_B_primary = ratio_summary("B_asis", "B_baseline", "min_gamma_ess_per_sec")
    med_B_primary = float(np.median(ratio_B_primary))
    print(f"  per-replicate ratios: {[round(x,3) for x in ratio_B_primary.tolist()]}")
    print(f"  median ESS/sec ratio (ASIS/baseline, worst Gamma component) = {med_B_primary:.3f}  (need in [0.85, 1.25])")
    threshold3_pass = 0.85 <= med_B_primary <= 1.25
    dose_response_falsified = med_B_primary >= 1.5
    print(f"THRESHOLD 3 verdict: {'PASS' if threshold3_pass else ('MECHANISM FALSIFIED (generic decorrelation, not shrinkage ridge)' if dose_response_falsified else 'FAIL (unexpected low ratio)')}")

    print("\n=== THRESHOLD 4: MECHANISM, SHAM (Config A, a=0 sham vs baseline) ===")
    ratio_A_sham = ratio_summary("A_sham", "A_baseline", "min_gamma_ess_per_sec")
    med_A_sham = float(np.median(ratio_A_sham))
    print(f"  per-replicate ratios: {[round(x,3) for x in ratio_A_sham.tolist()]}")
    print(f"  median ESS/sec ratio (sham/baseline) = {med_A_sham:.3f}  (need in [0.85, 1.15])")
    threshold4_range_pass = 0.85 <= med_A_sham <= 1.15
    log_gain_sham = np.log(max(med_A_sham, 1e-9))
    log_gain_asis = np.log(max(med_A_primary, 1e-9))
    frac_reproduced = log_gain_sham / log_gain_asis if log_gain_asis != 0 else float("nan")
    print(f"  log-gain fraction reproduced by sham = {frac_reproduced:.3f}  (need < 0.5)")
    threshold4_pass = threshold4_range_pass and (frac_reproduced < 0.5)
    print(f"THRESHOLD 4 verdict: {'PASS' if threshold4_pass else 'MECHANISM FALSIFIED (sham reproduces the gain)'}")

    print("\n=== DIAGNOSTIC 5: COST ===")
    wall_base_A = stats["A_baseline"]["wall_secs"].mean()
    wall_asis_A = stats["A_asis"]["wall_secs"].mean()
    wall_sham_A = stats["A_sham"]["wall_secs"].mean()
    print(f"  mean wall-clock/branch (Config A, {BURNIN+RECORDED_SWEEPS} sweeps): "
          f"baseline={wall_base_A:.2f}s asis={wall_asis_A:.2f}s sham={wall_sham_A:.2f}s")
    print(f"  ASIS/baseline wall-clock ratio = {wall_asis_A/wall_base_A:.3f}  (predicted <= 1.15)")
    print(f"  ASIS/SHAM wall-clock ratio = {wall_asis_A/wall_sham_A:.3f}  (predicted within 1.05)")

    print("\n=== FINAL VERDICT (proposal's own pre-registered thresholds, in order) ===")
    if not gate0_ok:
        final = "FALSIFIED at GATE 0 (correctness): derivation bug, re-derive Prec/lin and (t,c) ordering."
    elif not gate1_ok:
        final = "NO MECHANISM VERDICT POSSIBLE: GATE 1 (control validity) failed -- configs did not span the intended k_hat range."
    elif not threshold2_pass:
        final = f"FALSIFIED at THRESHOLD 2 (efficiency): median ratio {med_A_primary:.3f} " + \
                ("is a sub-threshold positive, explicitly not rounded up to a win." if threshold2_subthreshold else "is below the 1.2x floor outright.")
    elif not threshold3_pass:
        final = f"FALSIFIED at THRESHOLD 3 (mechanism/dose-response): Config B ratio {med_B_primary:.3f} " + \
                ("indicates a generic decorrelation effect, not the claimed hierarchical-centering ridge." if dose_response_falsified else "is unexpectedly low.")
    elif not threshold4_pass:
        final = f"FALSIFIED at THRESHOLD 4 (mechanism/sham): sham reproduces {frac_reproduced:.1%} of ASIS's log-gain -- effect is not attributable to the parameterization switch."
    else:
        final = f"SURVIVES this cheap pass: Gate0 PASS, Gate1 PASS, Threshold2 PASS ({med_A_primary:.2f}x), Threshold3 PASS ({med_B_primary:.2f}x), Threshold4 PASS (sham {med_A_sham:.2f}x). Recommend a production-scale (N=10, realistic k) confirmation before any production claim."
    print(final)

    out_summary = {
        "k_hat_A": float(k_hat_A), "k_hat_B": float(k_hat_B),
        "gate0_ok": bool(gate0_ok), "gate1_ok": bool(gate1_ok),
        "median_ratio_A_primary": float(med_A_primary),
        "median_ratio_A_secondary": float(med_A_secondary),
        "median_ratio_B_primary": float(med_B_primary),
        "median_ratio_A_sham": float(med_A_sham),
        "frac_log_gain_reproduced_by_sham": float(frac_reproduced),
        "wall_base_A": float(wall_base_A), "wall_asis_A": float(wall_asis_A), "wall_sham_A": float(wall_sham_A),
        "final_verdict": final,
    }
    out_path = REPO_ROOT / "examples" / "gamma_beta_asis_cheap_test_results.json"
    out_path.write_text(json.dumps(out_summary, indent=2))
    print(f"\nFull summary written to {out_path}")


if __name__ == "__main__":
    main()
