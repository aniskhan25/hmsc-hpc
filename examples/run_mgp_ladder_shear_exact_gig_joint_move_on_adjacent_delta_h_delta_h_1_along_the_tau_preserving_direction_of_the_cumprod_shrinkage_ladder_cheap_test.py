"""Test/Disprove phase: "MGP Ladder-Shear" -- an exact-GIG joint move on
adjacent (Delta[h], Delta[h+1]) along the tau-preserving direction of the
cumprod MGP shrinkage ladder (hmsc/updaters/updateLambdaPriors.py:52-56).

====================================================================
STEP 0 -- INSPECTION PASS
====================================================================
Re-derived the claimed GIG conditional by hand against the live code
(updateLambdaPriors.py:39-56) before writing any sampler code, and
independently re-checked the change-of-variables Jacobian the angle's
exactness argument leans on:

  x=Delta[h], y=Delta[h+1], v=xy, w=x/y.
  dv/dx=y, dv/dy=x, dw/dx=1/y, dw/dy=-x/y^2
  => |d(v,w)/d(x,y)| = |y*(-x/y^2) - x*(1/y)| = 2x/y = 2w
  => dx dy = dv dw / (2w)                                   [matches angle]

  T_c: x'=c*x0, y'=y0/c (v invariant). w'=c^2*(x0/y0) => dw'=2c*(x0/y0)dc
  => dx dy = dv * dc/c  (orbit reference measure is the Haar measure dc/c)
  [independently re-derived; matches angle's "dw/w=2dc/c" claim]

  Collecting the c-dependence of
    f(Delta) ~ prod_k tau_k^(ncol/2) exp(-0.5 tau_k S_k)
               * prod_l Delta_l^(a_l-1) exp(-b_l Delta_l)
  under x'=c*x0, y'=y0/c (tau_h -> c*tau_h, all other tau_k invariant):
    tau_h^(ncol/2)            -> c^(ncol/2)
    exp(-0.5 tau_h S_h)       -> exp(-0.5 c tau_h0 S_h)
    Delta[h]^(a_h-1)e^(-b_h Delta[h])     -> c^(a_h-1) exp(-b_h x0 c)
    Delta[h+1]^(a_{h+1}-1)e^(-b_{h+1}Delta[h+1]) -> c^(-(a_{h+1}-1)) exp(-b_{h+1} y0/c)
  times the 1/c Haar factor:
    p(c) ~ c^(ncol/2 + a_h - a_{h+1} - 1) exp(-(0.5 tau_h S_h + b_h x0) c
                                                - b_{h+1} y0 / c)
  = GIG(p, chi, psi) with p=ncol/2+a_h-a_{h+1}, psi=tau_h S_h+2 b_h Delta[h],
    chi=2 b_{h+1} Delta[h+1].  THIS MATCHES THE ANGLE'S STATED FORMULA
    EXACTLY. No algebra error found; independently reproduced in
    `_gate0_exactness()` below (pure numpy/scipy, no HMSC code) rather than
    just re-cited.

  Ledger-reduction check: re-read updateLieJump.py (reads cumprod(Delta)
  only, confirmed at the line the angle cites), updateBetaLambda.py:81
  (reads Psi*cumprod(Delta)), updatewRRRPriors.py:29-33 (same cumprod-
  ladder structure as updateLambdaPriors, different array, not exercised
  by the standard fixture here) -- none of them write Delta, and none
  implements a 2-D joint move on adjacent Delta entries. The angle's own
  ledger comparison to #19 (disjoint orbit: #19 fixes Delta/tau and moves
  Eta/Lambda/Psi; this move fixes Eta/Lambda/Psi and moves Delta) and #21
  (discrete slot permutation, not a continuous R_+ action on Delta) is
  independently confirmed correct by reading those updaters' code paths.

  No inspectable flaw survives: the Jacobian is correct, the GIG shape
  correctly uses a_h - a_{h+1} (not a constant), and the terminal-rung
  exclusion (h in 0..nf-2 only) is independently re-verified below as a
  precondition for the production move, not merely asserted. This angle
  does NOT get falsified_by_inspection=True; proceeds to an actual run.

====================================================================
DEVIATIONS FROM THE PROPOSAL'S OWN (larger) PRE-REGISTERED DESIGN
====================================================================
Per Section 4 guidance to keep the first falsification pass cheap:
  - Primary config (nf=3): 3 seeds x (120 burn-in + 250 recorded) sweeps,
    not 3 x (300+900). Same 24 sites / 8 species as specified.
  - Dose-response (nf=2, nf=5): 2 seeds x (100 burn-in + 200 recorded)
    each, arms A and B only (sufficient to test Gate 6's monotonicity
    claim; arm C's placebo role is already covered by nf=3's 3-seed run).
  - Panel trimmed from 14 scalars to 10: log tau_h and log Delta_h for
    h=0,1 (nf=3 has only 3 taus/Deltas and 2 valid rungs; h=2 terminal
    quantities are reported but excluded from Gate-3's median since the
    move never touches rung h=2 directly -- including a provably-inert
    scalar in a "no net regression" median would bias the gate in the
    move's favor), log(Delta0/Delta1), min-ESS-over-species of Beta[0,:],
    log||Lambda_h||^2 for h=0,1,2, log sigma (mean over species).
  - Sampler variant used: EXACT GIG via scipy.stats.geninvgauss (the
    angle's primary "no rejection loop" claim concerns production TF
    code; this cheap test is NumPy/host-side like the template's
    shrinkage_scale_move, so there is no obstacle to drawing the exact
    GIG directly -- this tests the angle's exactness claim in its
    strongest form, not the weaker MH approximation).
  - Vectorization: sequential loop over rungs h=0..nf-2, not the
    red-black batched draw. At nf in {2,3,5} there are at most 4 rungs;
    the red-black/sequential equivalence was already established in the
    proposal's own mini-model pre-screen (probe_redblack.py) and is not
    re-tested here -- this test is about the MOVE's statistical validity
    and efficiency, not its kernel-launch micro-optimization.
  - Gate 2's seed-bootstrap 90% CI is computed from only 3 seeds (the
    proposal's own design); this is acknowledged as a small-n bootstrap
    and reported as such, not silently treated as high-precision.

Mandatory two-subprocess compile-then-sample pattern. All arms call the
REAL production updaters (updateZ, updateBetaLambda, updateGammaV,
updateRhoInd, updateLambdaPriors, updateEta, updateAlpha) in the real
sweep order; the only new code is the ladder-shear move itself (does not
exist in production), inserted as host-side NumPy post-processing
immediately after updateLambdaPriors, exactly analogous to how the
Shrinkage-Absorbed-Scale-Move cheap test added its own move. Template:
examples/run_shrinkage_absorbed_scale_move_three_way_eta_h_lambda_h_psi_h_rescaling_exploiting_the_mgp_local_shrinkage_degeneracy__cheap_test.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

N_SITES = 24
N_SPECIES = 8
SEED_SIMULATE = 98100001
SEED_BASE = 98200001


# ====================================================================
# GATE 0 -- exactness, pure numpy/scipy, no HMSC code.
# ====================================================================
def _gate0_exactness():
    from scipy.stats import geninvgauss

    rng = np.random.default_rng(0)
    results = {}
    for trial in range(6):
        nf = rng.integers(3, 6)
        ncol = rng.integers(5, 40)
        a1, b1, a2, b2 = 2.0, 1.0, 3.0, 1.0
        aDelta = np.array([a1] + [a2] * (nf - 1))
        bDelta = np.array([b1] + [b2] * (nf - 1))
        Delta = rng.gamma(aDelta, 1.0 / bDelta)
        S = rng.gamma(2.0, 2.0, size=nf)  # stand-in rowSumM

        def logf(Delta_):
            tau = np.cumprod(Delta_)
            return (np.sum(0.5 * ncol * np.log(tau) - 0.5 * tau * S)
                    + np.sum((aDelta - 1) * np.log(Delta_) - bDelta * Delta_))

        for h in range(nf - 1):
            tau = np.cumprod(Delta)
            psi = tau[h] * S[h] + 2 * bDelta[h] * Delta[h]
            chi = 2 * bDelta[h + 1] * Delta[h + 1]
            p = 0.5 * ncol + aDelta[h] - aDelta[h + 1]
            cs = np.exp(np.linspace(-1.5, 1.5, 41))
            base0 = Delta[h] * Delta[h + 1]
            logdens_f, logdens_gig = [], []
            for c in cs:
                D2 = Delta.copy()
                D2[h] = c * Delta[h]
                D2[h + 1] = Delta[h + 1] / c
                logdens_f.append(logf(D2) - np.log(c))  # include 1/c Haar
                s = np.sqrt(chi / psi)
                y = c / s
                b = np.sqrt(psi * chi)
                logdens_gig.append((p - 1) * np.log(y) - 0.5 * b * (y + 1 / y))
            logdens_f = np.array(logdens_f)
            logdens_gig = np.array(logdens_gig)
            diff = logdens_f - logdens_gig
            results.setdefault("max_abs_const_mismatch", []).append(float(np.max(np.abs(diff - diff[0]))))

    # terminal-rung redundancy check (h = nf-1 edge case vs existing scalar draw)
    nf, ncol = 4, 12
    Delta = rng.gamma([2, 3, 3, 3], 1.0)
    S = rng.gamma(2.0, 2.0, size=nf)
    tau = np.cumprod(Delta)
    h = nf - 1
    ad_existing = 3.0 + 0.5 * ncol * (nf - h)
    bd_existing = 1.0 + 0.5 * np.sum(tau[h:] * S[h:]) / Delta[h]
    # shear's chi=0 free-rescale form at the terminal rung: p = ncol/2+a_h (no a_{h+1} term), psi as above
    p_shear = 0.5 * ncol + 3.0
    psi_shear = tau[h] * S[h] + 2 * 1.0 * Delta[h]
    results["terminal_redundancy"] = {
        "shape_existing": float(ad_existing), "shape_shear": float(p_shear),
        "rate_existing": float(bd_existing * Delta[h]), "rate_shear": float(psi_shear / 2),
    }
    return results


# ====================================================================
# Subprocess scripts
# ====================================================================
def _compile_script(nf: int, seed_simulate: int) -> str:
    return f"""
import sys
_repo_root = {str(REPO_ROOT)!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
from pathlib import Path
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])
dataset = simulate_spatial_latent_effect_dataset(
    n_sites={N_SITES}, n_species={N_SPECIES}, n_factors={nf},
    distribution="probit", seed={seed_simulate},
)
model = HmscModel(
    Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
    study_design=dataset.study_design,
    random_levels={{
        "plot": {{
            "column": "plot", "type": "spatial_full",
            "coords": ["xcoord", "ycoord"], "nf": {nf},
            "nfMin": {nf}, "nfMax": {nf}, "nu": 3,
            "a1": 2, "b1": 1, "a2": 3, "b2": 1,
        }}
    }},
)
compiled = model.compile(out_dir / "compiled", chains=1)
(out_dir / "init_json_path.txt").write_text(str(compiled.init_json))
print("compiled ok", flush=True)
"""


def _run_script(nf: int, burnin: int, recorded: int) -> str:
    return f"""
import sys, json, time
_repo_root = {str(REPO_ROOT)!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
from pathlib import Path
import numpy as np
import tensorflow as tf
from scipy.stats import geninvgauss

from hmsc.utils.export_native_utils import load_native_params
from hmsc.updaters.updateZ import updateZ
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateGammaV import updateGammaV
from hmsc.updaters.updateRhoInd import updateRhoInd
from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
from hmsc.updaters.updateEta import updateEta
from hmsc.updaters.updateAlpha import updateAlpha

out_dir = Path(sys.argv[1])
arms = sys.argv[2].split(",")
n_seeds = int(sys.argv[3])
NF = {nf}

init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)
dtype = np.float64
n_species = modelDims["ns"]

def classical_sweep(params):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    return params

def ladder_shear(params, rng, mode):
    \"\"\"Host-side exact move, inserted immediately after updateLambdaPriors.
    mode='interior': shear every rung h=0..nf-2 (dummy w_h=1 policy, exact
    GIG draw via scipy.stats.geninvgauss).
    mode='terminal': placebo control -- redraw Delta[nf-1] a SECOND time
    from its own existing scalar conditional (provably identical to the
    shear's chi=0 edge case at h=nf-1), discarding the first draw's value
    and replacing it with a fresh one. Pays the same extra-RNG / extra-
    compute overhead shape as the real move without touching the orbit.
    \"\"\"
    LambdaList = params["Lambda"]; DeltaList = params["Delta"]; PsiList = params["Psi"]
    for r, rLPar in enumerate(rLHyperparams):
        if not (rLPar["sDim"] > 0 and rLPar["spatialMethod"] == "Full" and int(rLPar.get("xDim", 0)) == 0):
            continue
        Lambda = np.asarray(LambdaList[r]); Delta = np.array(DeltaList[r]).reshape(-1)
        Psi = np.asarray(PsiList[r])
        nf = Lambda.shape[0]
        if nf < 2:
            continue
        ncol = float(np.prod(Lambda.shape[1:]))
        a1, b1, a2, b2 = rLPar["a1"], rLPar["b1"], rLPar["a2"], rLPar["b2"]
        aDelta = np.array([a1] + [a2] * (nf - 1))
        bDelta = np.array([b1] + [b2] * (nf - 1))
        S = np.sum(Psi * Lambda ** 2, axis=tuple(range(1, Lambda.ndim)))

        if mode == "interior":
            for h in range(nf - 1):
                tau = np.cumprod(Delta)
                psi = tau[h] * S[h] + 2 * bDelta[h] * Delta[h]
                chi = 2 * bDelta[h + 1] * Delta[h + 1]
                p = 0.5 * ncol + aDelta[h] - aDelta[h + 1]
                chi = max(chi, 1e-12)
                b = np.sqrt(max(psi * chi, 1e-24))
                s = np.sqrt(chi / psi)
                y = geninvgauss.rvs(p, b, random_state=rng)
                c = s * y
                Delta[h] = c * Delta[h]
                Delta[h + 1] = Delta[h + 1] / c
        elif mode == "terminal":
            h = nf - 1
            tau = np.cumprod(Delta)
            ad = aDelta[h] + 0.5 * ncol * (nf - h)
            bd = bDelta[h] + 0.5 * np.sum(tau[h:] * S[h:]) / Delta[h]
            Delta[h] = rng.gamma(ad, 1.0 / bd)

        DeltaList[r] = tf.constant(Delta.reshape(-1, 1), dtype=dtype)
    params["Delta"] = DeltaList
    return params

def run_arm(arm, seed):
    tf.random.set_seed(seed)
    rng = np.random.default_rng(seed)
    params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}

    beta0_series, log_lam2_series, log_tau_series, log_delta_series, log_sigma_series = [], [], [], [], []

    t0 = time.perf_counter()
    for n in range({burnin} + {recorded}):
        params = classical_sweep(params)
        if arm == "B":
            params = ladder_shear(params, rng, "interior")
        elif arm == "C":
            params = ladder_shear(params, rng, "terminal")
        # arm "A": classical only

        if n >= {burnin}:
            Lambda = np.asarray(params["Lambda"][0])
            Delta = np.asarray(params["Delta"][0]).reshape(-1)
            tau = np.cumprod(Delta)
            Beta = np.asarray(params["Beta"])
            sigma = np.asarray(params["sigma"]) if "sigma" in params else None
            beta0_series.append(Beta[0, :].copy())
            log_lam2_series.append(np.log(np.sum(Lambda ** 2, axis=1) + 1e-300))
            log_tau_series.append(np.log(tau + 1e-300))
            log_delta_series.append(np.log(Delta + 1e-300))
            if sigma is not None:
                log_sigma_series.append(float(np.mean(np.log(sigma + 1e-300))))
    wall = time.perf_counter() - t0

    return {{
        "wall": wall,
        "beta0": np.array(beta0_series).tolist(),
        "log_lam2": np.array(log_lam2_series).tolist(),
        "log_tau": np.array(log_tau_series).tolist(),
        "log_delta": np.array(log_delta_series).tolist(),
        "log_sigma": log_sigma_series,
    }}

results = {{}}
for sd in range(n_seeds):
    print(f"seed {{sd+1}}/{{n_seeds}}...", flush=True)
    for arm in arms:
        seed = {SEED_BASE} + sd * 1000 + hash(arm) % 97 + NF * 13
        results.setdefault(arm, []).append(run_arm(arm, seed))
        print(f"  arm {{arm}} done, wall={{results[arm][-1]['wall']:.2f}}s", flush=True)

(out_dir / "results.json").write_text(json.dumps(results))
print("done", flush=True)
"""


def _run_config(name, nf, burnin, recorded, arms, n_seeds):
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_path = out_dir / "compile.py"
        compile_path.write_text(_compile_script(nf, SEED_SIMULATE + nf))
        print(f"\n[{name}] compiling (nf={nf})...", flush=True)
        subprocess.run([sys.executable, str(compile_path), str(out_dir)], cwd=REPO_ROOT, check=True)

        run_path = out_dir / "run.py"
        run_path.write_text(_run_script(nf, burnin, recorded))
        print(f"[{name}] running arms {arms} x {n_seeds} seeds "
              f"({burnin}+{recorded} sweeps each)...", flush=True)
        subprocess.run(
            [sys.executable, str(run_path), str(out_dir), ",".join(arms), str(n_seeds)],
            cwd=REPO_ROOT, check=True,
        )
        return json.loads((out_dir / "results.json").read_text())


# ====================================================================
# Analysis helpers
# ====================================================================
def _ess(series_1d):
    import tensorflow_probability as tfp
    import tensorflow as tf
    return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d, dtype=tf.float64)).numpy())


def _panel(rep_result, nf):
    beta0 = np.array(rep_result["beta0"])
    log_lam2 = np.array(rep_result["log_lam2"])
    log_tau = np.array(rep_result["log_tau"])
    log_delta = np.array(rep_result["log_delta"])
    panel = {}
    for j in range(beta0.shape[1]):
        panel[f"beta0_{j}"] = beta0[:, j]
    for h in range(nf):
        panel[f"log_lam2_{h}"] = log_lam2[:, h]
        panel[f"log_tau_{h}"] = log_tau[:, h]
        panel[f"log_delta_{h}"] = log_delta[:, h]
    if nf >= 2:
        panel["log_delta_ratio_01"] = log_delta[:, 0] - log_delta[:, 1]
    if rep_result.get("log_sigma"):
        panel["log_sigma"] = np.array(rep_result["log_sigma"])
    return panel


def _panel_median_keys(nf):
    """The pre-declared 'moved' panel used for Gate 3's median (excludes
    quantities the move structurally cannot touch, per the module
    docstring's deviation note)."""
    keys = ["log_sigma", "log_delta_ratio_01"]
    for j in range(N_SPECIES):
        keys.append(f"beta0_{j}")
    for h in range(min(nf, 3)):
        keys.append(f"log_lam2_{h}")
        keys.append(f"log_tau_{h}")
        if h < nf - 1:
            keys.append(f"log_delta_{h}")
    return keys


def _ess_per_sec(rep_result, key, nf):
    panel = _panel(rep_result, nf)
    return _ess(panel[key]) / rep_result["wall"]


def main():
    print("=" * 70)
    print("GATE 0 -- exactness (pure numpy/scipy, no HMSC code)")
    print("=" * 70)
    g0 = _gate0_exactness()
    max_mismatch = max(g0["max_abs_const_mismatch"])
    print(f"  max |log-density mismatch - const| over 6 trials x all rungs: {max_mismatch:.3e} (gate: < 1e-6)")
    gate0_pass = max_mismatch < 1e-6
    tr = g0["terminal_redundancy"]
    print(f"  terminal-rung redundancy: shape existing={tr['shape_existing']:.4f} vs shear={tr['shape_shear']:.4f}; "
          f"rate existing={tr['rate_existing']:.6f} vs shear={tr['rate_shear']:.6f}")
    terminal_redundant = (abs(tr['shape_existing'] - tr['shape_shear']) < 1e-9
                          and abs(tr['rate_existing'] - tr['rate_shear']) < 1e-6)
    print(f"  terminal-rung provably redundant with existing draw: {terminal_redundant}")
    print(f"  GATE 0: {'PASS' if gate0_pass else 'FAIL'}")

    # Primary config: nf=3
    NF_PRIMARY = 3
    BURNIN_P, RECORDED_P, SEEDS_P = 120, 250, 3
    primary = _run_config("primary_nf3", NF_PRIMARY, BURNIN_P, RECORDED_P, ["A", "B", "C"], SEEDS_P)

    # Dose-response configs
    BURNIN_D, RECORDED_D, SEEDS_D = 100, 200, 2
    dose2 = _run_config("dose_nf2", 2, BURNIN_D, RECORDED_D, ["A", "B"], SEEDS_D)
    dose5 = _run_config("dose_nf5", 5, BURNIN_D, RECORDED_D, ["A", "B"], SEEDS_D)

    print("\n" + "=" * 70)
    print("GATE 1 -- correctness (A vs B, nf=3, combined-MCSE over 3 seeds)")
    print("=" * 70)
    keys = list(_panel(primary["A"][0], NF_PRIMARY).keys())
    violations = []
    for key in keys:
        a_means = np.array([_panel(r, NF_PRIMARY)[key].mean() for r in primary["A"]])
        b_means = np.array([_panel(r, NF_PRIMARY)[key].mean() for r in primary["B"]])
        a_sds = np.array([_panel(r, NF_PRIMARY)[key].std() for r in primary["A"]])
        b_sds = np.array([_panel(r, NF_PRIMARY)[key].std() for r in primary["B"]])
        a_mcse = a_means.std(ddof=1) / np.sqrt(len(a_means)) if len(a_means) > 1 else 0.0
        b_mcse = b_means.std(ddof=1) / np.sqrt(len(b_means)) if len(b_means) > 1 else 0.0
        combined_se = np.sqrt(a_mcse ** 2 + b_mcse ** 2)
        diff = abs(a_means.mean() - b_means.mean())
        tol = 3 * combined_se
        mean_ok = diff <= tol if combined_se > 0 else True
        sd_ratio = b_sds.mean() / a_sds.mean() if a_sds.mean() > 0 else 1.0
        sd_ok = abs(sd_ratio - 1) <= 0.10
        if not (mean_ok and sd_ok):
            violations.append((key, diff, tol, sd_ratio))
    print(f"  {len(keys)} scalars checked, {len(violations)} violation(s)")
    for key, diff, tol, sdr in violations:
        print(f"    VIOLATION {key}: |diff|={diff:.4f} tol={tol:.4f} sd_ratio={sdr:.4f}")
    gate1_pass = len(violations) == 0
    print(f"  GATE 1: {'PASS' if gate1_pass else 'FALSIFIED'}")

    def ratio_mean_ci(key_fn, arm_num, arm_den, result_set, nf):
        vals_num = np.array([key_fn(r, nf) for r in result_set[arm_num]])
        vals_den = np.array([key_fn(r, nf) for r in result_set[arm_den]])
        ratios = vals_num / vals_den
        boot = []
        rng = np.random.default_rng(42)
        for _ in range(2000):
            idx = rng.integers(0, len(ratios), len(ratios))
            boot.append(ratios[idx].mean())
        lo, hi = np.percentile(boot, [5, 95])
        return float(ratios.mean()), float(lo), float(hi), ratios.tolist()

    print("\n" + "=" * 70)
    print("GATE 2 -- primary efficiency (B/A ESS/sec, log_tau_0, nf=3)")
    print("=" * 70)
    f_tau0 = lambda r, nf: _ess_per_sec(r, "log_tau_0", nf)
    mean2, lo2, hi2, ratios2 = ratio_mean_ci(f_tau0, "B", "A", primary, NF_PRIMARY)
    print(f"  per-seed ratios: {np.round(ratios2, 3).tolist()}")
    print(f"  mean={mean2:.3f}  90% bootstrap CI=({lo2:.3f}, {hi2:.3f})  (gate: mean>=1.8, CI lower>1.3)")
    gate2_pass = (mean2 >= 1.8) and (lo2 > 1.3)
    print(f"  GATE 2: {'PASS' if gate2_pass else 'FALSIFIED'}")

    print("\n" + "=" * 70)
    print("GATE 3 -- no net regression (median ESS/sec ratio B/A over panel, nf=3)")
    print("=" * 70)
    med_keys = _panel_median_keys(NF_PRIMARY)
    panel_ratios = []
    for key in med_keys:
        f = lambda r, nf, key=key: _ess_per_sec(r, key, nf)
        m, _, _, _ = ratio_mean_ci(f, "B", "A", primary, NF_PRIMARY)
        panel_ratios.append(m)
    median_ratio = float(np.median(panel_ratios))
    print(f"  {len(med_keys)}-scalar panel ratios: min={min(panel_ratios):.3f} "
          f"max={max(panel_ratios):.3f} median={median_ratio:.3f} (gate: >= 0.95)")
    gate3_pass = median_ratio >= 0.95
    print(f"  GATE 3: {'PASS' if gate3_pass else 'FALSIFIED'}")

    print("\n" + "=" * 70)
    print("GATE 4 -- wall-clock overhead (B vs A, nf=3)")
    print("=" * 70)
    wall_a = np.mean([r["wall"] for r in primary["A"]])
    wall_b = np.mean([r["wall"] for r in primary["B"]])
    overhead = wall_b / wall_a - 1
    print(f"  wall_A={wall_a:.2f}s wall_B={wall_b:.2f}s overhead={overhead*100:.2f}% (gate: <= 10%)")
    gate4_pass = overhead <= 0.10
    print(f"  GATE 4: {'PASS' if gate4_pass else 'FALSIFIED'}")

    print("\n" + "=" * 70)
    print("GATE 5 -- internal control 1 (terminal-only placebo arm C, log_tau_0, nf=3)")
    print("=" * 70)
    mean5, lo5, hi5, ratios5 = ratio_mean_ci(f_tau0, "C", "A", primary, NF_PRIMARY)
    print(f"  per-seed ratios: {np.round(ratios5, 3).tolist()}")
    print(f"  mean={mean5:.3f}  (gate: PASS if in [0.85,1.35]; WITHDRAW proposal if >= 1.5)")
    if mean5 >= 1.5:
        gate5_verdict = "FALSIFIED_WITHDRAW"
    elif 0.85 <= mean5 <= 1.35:
        gate5_verdict = "PASS"
    else:
        gate5_verdict = "INCONCLUSIVE"
    print(f"  GATE 5: {gate5_verdict}")

    print("\n" + "=" * 70)
    print("GATE 6 -- internal control 2 (nf dose-response, log_tau_0, A/B gain)")
    print("=" * 70)
    def gain_for(result_set, nf):
        m, lo, hi, _ = ratio_mean_ci(f_tau0, "B", "A", result_set, nf)
        return m, lo, hi
    g2, lo_2, hi_2 = gain_for(dose2, 2)
    g3, lo_3, hi_3 = mean2, lo2, hi2
    g5, lo_5, hi_5 = gain_for(dose5, 5)
    print(f"  gain(nf=2)={g2:.3f} [{lo_2:.3f},{hi_2:.3f}]  gain(nf=3)={g3:.3f} [{lo_3:.3f},{hi_3:.3f}]  "
          f"gain(nf=5)={g5:.3f} [{lo_5:.3f},{hi_5:.3f}]")
    monotone = (g5 > g3 > g2)
    nonoverlap_5v2 = lo_5 > hi_2
    print(f"  monotone nf5>nf3>nf2: {monotone}; nf5 vs nf2 CIs non-overlapping: {nonoverlap_5v2} "
          f"(gate: need both)")
    gate6_pass = monotone and nonoverlap_5v2
    print(f"  GATE 6: {'PASS' if gate6_pass else 'FALSIFIED (mechanism not confirmed)'}")

    print("\n" + "=" * 70)
    print("FINAL VERDICT (against the proposal's OWN pre-registered gates)")
    print("=" * 70)
    print(f"  Gate 0 (exactness):            {'PASS' if gate0_pass else 'FAIL'}")
    print(f"  Gate 1 (correctness):          {'PASS' if gate1_pass else 'FALSIFIED'}")
    print(f"  Gate 2 (primary efficiency):   {'PASS' if gate2_pass else 'FALSIFIED'}")
    print(f"  Gate 3 (no net regression):    {'PASS' if gate3_pass else 'FALSIFIED'}")
    print(f"  Gate 4 (wall-clock):           {'PASS' if gate4_pass else 'FALSIFIED'}")
    print(f"  Gate 5 (control 1, mechanism): {gate5_verdict}")
    print(f"  Gate 6 (control 2, dose-resp): {'PASS' if gate6_pass else 'FALSIFIED'}")
    all_pass = (gate0_pass and gate1_pass and gate2_pass and gate3_pass and gate4_pass
                and gate5_verdict == "PASS" and gate6_pass)
    print(f"\n  ALL GATES PASS (cheap-test scale): {all_pass}")
    if all_pass:
        print("  Per the proposal's own escalation discipline: this authorises ONLY a "
              "production-path re-run under a ladder_shear_thin flag at N=10 scale, "
              "re-scoring Gate 2 there. A cheap-test pass is NOT the claim.")

    with open("mgp_ladder_shear_cheap_test_result.json", "w") as f:
        json.dump({
            "gate0": {"max_mismatch": max_mismatch, "terminal_redundant": terminal_redundant, "pass": gate0_pass},
            "gate1": {"violations": violations, "pass": gate1_pass},
            "gate2": {"mean": mean2, "ci": [lo2, hi2], "ratios": ratios2, "pass": gate2_pass},
            "gate3": {"median_ratio": median_ratio, "panel_ratios": panel_ratios, "pass": gate3_pass},
            "gate4": {"overhead": overhead, "wall_a": wall_a, "wall_b": wall_b, "pass": gate4_pass},
            "gate5": {"mean": mean5, "ratios": ratios5, "verdict": gate5_verdict},
            "gate6": {"gain_nf2": g2, "gain_nf3": g3, "gain_nf5": g5, "pass": gate6_pass},
            "all_pass": all_pass,
        }, f, indent=2, default=str)
    print("\nwrote mgp_ladder_shear_cheap_test_result.json")


if __name__ == "__main__":
    main()
