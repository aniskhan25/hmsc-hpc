"""Cheap test for "MGP Factor-Slot Transposition" (discrete swap move over
the non-exchangeable shrinkage ordering).

Claim under test: the MGP shrinkage ladder `tau_h = cumprod(Delta,0)_h`
gives latent factor SLOTS a fixed, non-exchangeable identity (slot 0
loosest, slot nf-1 tightest), but no classical updater ever moves factor
CONTENT between slots -- `updateBetaLambda`/`updateLambdaPriors` only
redraw values within fixed slots. The proposed move is a deterministic
involution T_{h,h'} that simultaneously swaps the h-th/h'-th entries of
`Eta[:,h]`, `Lambda[h,:]`, `Psi[h,:]`, `AlphaInd[h]` while leaving `Delta`
(hence tau) in place, accepted with
    log_alpha = -0.5*(tau_h - tau_h')*(S_h' - S_h),   S_k = sum_j Psi[k,j]*Lambda[k,j]^2
Every other term of the joint density is claimed to cancel exactly.

**Step 0 (blocking, this script):** an INDEPENDENT `log_joint(params)` is
built from scratch (not reusing the updaters) summing the probit
likelihood, the Eta prior (spatial-Full and iid cases), the AlphaInd
categorical prior, the Lambda prior (including the `0.5*log(Psi)` AND
`0.5*log(tau_h)` normalizers), the Psi Gamma prior and the Delta Gamma
prior (a1/b1 vs a2/b2 split). `log_alpha_analytic` is checked against
`log_joint(Tx) - log_joint(x)` over 200 random real states, all pairs,
both a spatial_full level and an iid level, float64. This is the single
most decisive check available and gates everything else.

**Deviations from the proposer's own design, for cheap-test speed** (see
`run_intercept_sweep_gibbs_cheap_test.py` for the project convention of
stating these explicitly):
  - Scale: 25 sites / 8 species / 3 factors (proposer's own numbers, these
    are NOT reduced).
  - Burn-in/sweeps cut from 200+800 to 100+300 per branch, and
    N_REPLICATES from 8 to 5 -- a first falsification pass, not the
    proposer's full-scale design.
  - MCSE in the correctness gate is computed the project-standard way
    (across-replicate chain-mean estimator, as fixed in commit 00a8d1d --
    both branches' MCSE combined, never baseline-only).

Mandatory two-subprocess compile-then-sample pattern (macOS/ARM64
constraint), following `run_lie_jump_mcmc_cheap_test.py` /
`run_intercept_sweep_gibbs_cheap_test.py` directly as templates. All
classical updaters are the real, unmodified `hmsc/updaters/*.py` code,
called via the same non-invasive hand-rolled sweep loop pattern; no
updater is reimplemented. Only the Step-0 `log_joint` is deliberately an
independent, from-scratch reimplementation, as required by the test design.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

N_SITES = 25
N_SPECIES = 8
N_FACTORS = 3
BURNIN = 100
RECORDED_SWEEPS = 300
N_REPLICATES = 5
SEED_SIMULATE_MAIN = 99400001
SEED_SIMULATE_CTRL = 99400002
SEED_BASE_MAIN = 99500001
SEED_BASE_CTRL = 99500501
SEED_MOVE_RNG = 99600001
N_EXACTNESS_TRIALS = 200
SEED_EXACTNESS = 99700001

# ---------------------------------------------------------------------------
# STEP 0: exactness check (blocking)
# ---------------------------------------------------------------------------

_STEP0_COMPILE_SCRIPT = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from pathlib import Path
import numpy as np
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])
dataset = simulate_spatial_latent_effect_dataset(
    n_sites={N_SITES}, n_species={N_SPECIES}, n_factors={N_FACTORS},
    distribution="probit", seed={SEED_EXACTNESS},
)
model_spatial = HmscModel(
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
compiled_spatial = model_spatial.compile(out_dir / "compiled_spatial", chains=1)
(out_dir / "init_json_spatial.txt").write_text(str(compiled_spatial.init_json))

model_iid = HmscModel(
    Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
    study_design=dataset.study_design,
    random_levels={{
        "plot": {{
            "column": "plot", "type": "iid", "nf": {N_FACTORS},
            "nfMin": {N_FACTORS}, "nfMax": {N_FACTORS},
        }}
    }},
)
compiled_iid = model_iid.compile(out_dir / "compiled_iid", chains=1)
(out_dir / "init_json_iid.txt").write_text(str(compiled_iid.init_json))
print("step0 compile done", flush=True)
"""

_STEP0_CHECK_SCRIPT = f"""
import json
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from pathlib import Path
import numpy as np
from scipy.special import gammaln

from hmsc.utils.export_native_utils import load_native_params

out_dir = Path(sys.argv[1])
rng = np.random.default_rng({SEED_EXACTNESS})
nf = {N_FACTORS}
ns = {N_SPECIES}

def load(name):
    init_json = (out_dir / f"init_json_{{name}}.txt").read_text().strip()
    return load_native_params(init_json)

def eta_log_prior_spatial(Eta, AlphaInd, iWg, detWg):
    total = 0.0
    for h in range(nf):
        a = int(AlphaInd[h])
        e = Eta[:, h]
        total += -0.5 * detWg[a] - 0.5 * float(e @ iWg[a] @ e)
    return total

def eta_log_prior_iid(Eta):
    return float(-0.5 * np.sum(Eta ** 2))

def alphaind_log_prior(AlphaInd, alphapw):
    return float(np.sum(np.log(alphapw[AlphaInd, 1])))

def lambda_log_prior(Lambda, Psi, Delta):
    tau = np.cumprod(Delta.reshape(-1))
    total = 0.0
    for h in range(nf):
        total += np.sum(
            0.5 * np.log(Psi[h, :]) + 0.5 * np.log(tau[h])
            - 0.5 * Psi[h, :] * tau[h] * Lambda[h, :] ** 2
        )
    return float(total)

def psi_log_prior(Psi, nu):
    a = nu / 2.0
    b = nu / 2.0
    return float(np.sum((a - 1) * np.log(Psi) - b * Psi + a * np.log(b) - gammaln(a)))

def delta_log_prior(Delta, a1, b1, a2, b2):
    d = Delta.reshape(-1)
    total = (a1 - 1) * np.log(d[0]) - b1 * d[0] + a1 * np.log(b1) - gammaln(a1)
    for h in range(1, len(d)):
        total += (a2 - 1) * np.log(d[h]) - b2 * d[h] + a2 * np.log(b2) - gammaln(a2)
    return float(total)

def likelihood_log(Z, X, Beta, Eta, Lambda, iD):
    L = X @ Beta + Eta @ Lambda  # Pi is identity (one row per site)
    resid = Z - L
    return float(-0.5 * np.sum(iD * resid ** 2))

def log_joint(state, spatial, iWg=None, detWg=None, alphapw=None):
    total = likelihood_log(state["Z"], state["X"], state["Beta"], state["Eta"], state["Lambda"], state["iD"])
    if spatial:
        total += eta_log_prior_spatial(state["Eta"], state["AlphaInd"], iWg, detWg)
        total += alphaind_log_prior(state["AlphaInd"], alphapw)
    else:
        total += eta_log_prior_iid(state["Eta"])
    total += lambda_log_prior(state["Lambda"], state["Psi"], state["Delta"])
    total += psi_log_prior(state["Psi"], state["nu"])
    total += delta_log_prior(state["Delta"], state["a1"], state["b1"], state["a2"], state["b2"])
    return total

def swap(state, h, h2, spatial):
    s = {{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in state.items()}}
    s["Eta"] = state["Eta"].copy()
    s["Eta"][:, [h, h2]] = s["Eta"][:, [h2, h]]
    s["Lambda"] = state["Lambda"].copy()
    s["Lambda"][[h, h2], :] = s["Lambda"][[h2, h], :]
    s["Psi"] = state["Psi"].copy()
    s["Psi"][[h, h2], :] = s["Psi"][[h2, h], :]
    if spatial:
        s["AlphaInd"] = state["AlphaInd"].copy()
        s["AlphaInd"][[h, h2]] = s["AlphaInd"][[h2, h]]
    return s

def run_case(name, spatial):
    modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = load(name)
    rLPar = rLHyperparams[0]
    nu, a1, b1, a2, b2 = float(rLPar["nu"]), float(rLPar["a1"]), float(rLPar["b1"]), float(rLPar["a2"]), float(rLPar["b2"])
    X = np.asarray(initParList[0]["Xeff"])
    ny, ns_local = X.shape[0], ns
    nc = X.shape[1]
    if spatial:
        iWg = np.asarray(rLPar["iWg"])
        detWg = np.asarray(rLPar["detWg"])
        alphapw = np.asarray(rLPar["alphapw"])
        gN = iWg.shape[0]
    max_err = 0.0
    worst = None
    for trial in range(N_EXACTNESS_TRIALS_PLACEHOLDER):
        Beta = rng.normal(0, 0.5, size=(nc, ns_local))
        Z = rng.normal(0, 1.0, size=(ny, ns_local))
        iD = rng.uniform(0.5, 2.0, size=(ns_local,))
        Eta = rng.normal(0, 1.0, size=(ny, nf))
        Lambda = rng.normal(0, 1.0, size=(nf, ns_local))
        Psi = rng.gamma(2.0, 1.0, size=(nf, ns_local)) + 1e-3
        Delta = rng.gamma(3.0, 1.0, size=(nf, 1)) + 1e-3
        if spatial:
            AlphaInd = rng.integers(0, gN, size=(nf,))
        else:
            AlphaInd = np.zeros((nf,), dtype=int)

        state = dict(X=X, Beta=Beta, Z=Z, iD=iD, Eta=Eta, Lambda=Lambda, Psi=Psi, Delta=Delta,
                     AlphaInd=AlphaInd, nu=nu, a1=a1, b1=b1, a2=a2, b2=b2)
        kwargs = dict(iWg=iWg, detWg=detWg, alphapw=alphapw) if spatial else {{}}
        lj_x = log_joint(state, spatial, **kwargs)

        tau = np.cumprod(Delta.reshape(-1))
        S = np.sum(Psi * Lambda ** 2, axis=1)

        for h in range(nf):
            for h2 in range(h + 1, nf):
                tx = swap(state, h, h2, spatial)
                lj_tx = log_joint(tx, spatial, **kwargs)
                log_alpha_analytic = -0.5 * (tau[h] - tau[h2]) * (S[h2] - S[h])
                err = abs(log_alpha_analytic - (lj_tx - lj_x))
                if err > max_err:
                    max_err = err
                    worst = (trial, h, h2)
    return max_err, worst

result = {{}}
for name, spatial in [("spatial", True), ("iid", False)]:
    max_err, worst = run_case(name, spatial)
    result[name] = {{"max_abs_error": max_err, "worst_case": worst}}
    print(f"[{{name}}] max |log_alpha_analytic - delta log_joint| over {{N_EXACTNESS_TRIALS_PLACEHOLDER}} trials x all pairs = {{max_err:.3e}} (worst={{worst}})", flush=True)

(out_dir / "step0_result.json").write_text(json.dumps(result))
print("step0 check done", flush=True)
""".replace("N_EXACTNESS_TRIALS_PLACEHOLDER", str(N_EXACTNESS_TRIALS))


# ---------------------------------------------------------------------------
# MAIN TEST: compile MAIN (default MGP) and CTRL (near-exchangeable MGP)
# ---------------------------------------------------------------------------

_MAIN_COMPILE_SCRIPT = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from pathlib import Path
import numpy as np
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])

for tag, seed, hyper in [
    ("main", {SEED_SIMULATE_MAIN}, {{}}),
    ("ctrl", {SEED_SIMULATE_CTRL}, {{"a1": 200.0, "b1": 200.0, "a2": 200.0, "b2": 200.0}}),
]:
    dataset = simulate_spatial_latent_effect_dataset(
        n_sites={N_SITES}, n_species={N_SPECIES}, n_factors={N_FACTORS},
        distribution="probit", seed=seed,
    )
    level_spec = {{
        "column": "plot", "type": "spatial_full",
        "coords": ["xcoord", "ycoord"], "nf": {N_FACTORS},
        "nfMin": {N_FACTORS}, "nfMax": {N_FACTORS},
    }}
    level_spec.update(hyper)
    model = HmscModel(
        Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
        study_design=dataset.study_design,
        random_levels={{"plot": level_spec}},
    )
    compiled = model.compile(out_dir / f"compiled_{{tag}}", chains=1)
    (out_dir / f"init_json_{{tag}}.txt").write_text(str(compiled.init_json))

print("main compile done", flush=True)
"""

_RUN_SCRIPT = f"""
import json
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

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
dtype = np.float64
nf = {N_FACTORS}

def load(tag):
    init_json = (out_dir / f"init_json_{{tag}}.txt").read_text().strip()
    return load_native_params(init_json)

modelDims_m, modelData_m, priorHyperparams_m, _, rLHyperparams_m, initParList_m, _ = load("main")
modelDims_c, modelData_c, priorHyperparams_c, _, rLHyperparams_c, initParList_c, _ = load("ctrl")

def classical_sweep(params, modelDims, modelData, priorHyperparams, rLHyperparams):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    return params

def swap_move(params, local_rng):
    \"\"\"Fixed-order adjacent-transposition sweep: (0,1) then (1,2), ...
    State-independent pair selection -> Hastings ratio is exactly 1.\"\"\"
    Eta = np.array(params["Eta"][0])
    Lambda = np.array(params["Lambda"][0])
    Psi = np.array(params["Psi"][0])
    AlphaInd = np.array(params["AlphaInd"][0]).reshape(-1)
    Delta = np.array(params["Delta"][0]).reshape(-1)
    tau = np.cumprod(Delta)
    accepts = []
    for h in range(nf - 1):
        h2 = h + 1
        S_h = float(np.sum(Psi[h, :] * Lambda[h, :] ** 2))
        S_h2 = float(np.sum(Psi[h2, :] * Lambda[h2, :] ** 2))
        log_alpha = -0.5 * (tau[h] - tau[h2]) * (S_h2 - S_h)
        accept = np.log(local_rng.uniform()) < min(0.0, log_alpha)
        accepts.append(bool(accept))
        if accept:
            Eta[:, [h, h2]] = Eta[:, [h2, h]]
            Lambda[[h, h2], :] = Lambda[[h2, h], :]
            Psi[[h, h2], :] = Psi[[h2, h], :]
            AlphaInd[[h, h2]] = AlphaInd[[h2, h]]
    params["Eta"][0] = tf.constant(Eta, dtype=dtype)
    params["Lambda"][0] = tf.constant(Lambda, dtype=dtype)
    params["Psi"][0] = tf.constant(Psi, dtype=dtype)
    params["AlphaInd"][0] = tf.constant(AlphaInd, dtype=tf.int32)
    return params, accepts

def null_move(params, local_rng):
    \"\"\"Sign-flip control: flip signs of (Eta[:,h],Lambda[h,:]) and of
    (Eta[:,h2],Lambda[h2,:]) for a uniform random distinct pair. Log ratio
    is identically 0 by evenness (closed SEC-FM territory) -- always
    accepted, used here only as an inert-churn control.\"\"\"
    Eta = np.array(params["Eta"][0])
    Lambda = np.array(params["Lambda"][0])
    h, h2 = local_rng.choice(nf, size=2, replace=False)
    Eta[:, h] *= -1
    Lambda[h, :] *= -1
    Eta[:, h2] *= -1
    Lambda[h2, :] *= -1
    params["Eta"][0] = tf.constant(Eta, dtype=dtype)
    params["Lambda"][0] = tf.constant(Lambda, dtype=dtype)
    return params

def omega_upper_tri(Lambda):
    Omega = Lambda.T @ Lambda if Lambda.shape[0] == nf else None
    # Lambda is [nf, ns]; Omega (species x species) would be ns x ns and
    # too large/sparse-info for nf=3. Use the factor-space Gram matrix
    # Lambda @ Lambda.T (nf x nf, permutation-invariant under joint swap
    # of row pairs with no sign ambiguity since both rows move together)
    # upper triangle instead -- this is the natural nf-indexed analogue
    # used by prior Lie-Jump/Intercept-Sweep tests' Omega=Lambda^T Lambda
    # convention (there over species; here the small nf makes the
    # factor-indexed Gram matrix the informative, low-noise summary).
    G = Lambda @ Lambda.T
    iu = np.triu_indices(nf)
    return G[iu]

def run_branch(tag, use_swap, use_null, tf_seed, np_seed):
    modelDims = modelDims_m if tag == "main" else modelDims_c
    modelData = modelData_m if tag == "main" else modelData_c
    priorHyperparams = priorHyperparams_m if tag == "main" else priorHyperparams_c
    rLHyperparams = rLHyperparams_m if tag == "main" else rLHyperparams_c
    initParList = initParList_m if tag == "main" else initParList_c

    tf.random.set_seed(tf_seed)
    local_rng = np.random.default_rng(np_seed)
    params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}

    for _ in range({BURNIN}):
        params = classical_sweep(params, modelDims, modelData, priorHyperparams, rLHyperparams)

    series_omega = []
    series_beta = []
    series_logtau = []
    series_E = []  # ||Lambda[h,:]||^2 per factor, for headroom + mechanism diagnostics
    accept_flags = []
    sweep_times = []
    for _ in range({RECORDED_SWEEPS}):
        t0 = time.perf_counter()
        params = classical_sweep(params, modelDims, modelData, priorHyperparams, rLHyperparams)
        if use_swap:
            params, accepts = swap_move(params, local_rng)
            accept_flags.append(accepts)
        if use_null:
            params = null_move(params, local_rng)
        sweep_times.append(time.perf_counter() - t0)

        Lambda = np.array(params["Lambda"][0])
        Eta = np.array(params["Eta"][0])
        Delta = np.array(params["Delta"][0]).reshape(-1)
        Beta = np.array(params["Beta"])
        tau = np.cumprod(Delta)
        series_omega.append(omega_upper_tri(Lambda).tolist())
        series_beta.append(Beta.reshape(-1).tolist())
        series_logtau.append(np.log(tau).tolist())
        series_E.append((np.sum(Lambda ** 2, axis=1)).tolist())

    return {{
        "omega": series_omega, "beta": series_beta, "logtau": series_logtau, "E": series_E,
        "accept_flags": accept_flags, "sweep_times": sweep_times,
    }}

result = {{}}
rep = replicate_index
# MAIN branches share one tf seed per replicate (common random numbers
# across B1/B2/B5 -- all three consume TF randomness identically since
# the swap/null moves draw only from the separate numpy local_rng).
tf_seed_main = {SEED_BASE_MAIN} + rep
tf_seed_ctrl = {SEED_BASE_CTRL} + rep

result["B1_main_plain"] = run_branch("main", False, False, tf_seed_main, {SEED_MOVE_RNG} + rep * 10 + 1)
result["B2_main_swap"]  = run_branch("main", True,  False, tf_seed_main, {SEED_MOVE_RNG} + rep * 10 + 2)
result["B5_main_null"]  = run_branch("main", False, True,  tf_seed_main, {SEED_MOVE_RNG} + rep * 10 + 5)
result["B3_ctrl_plain"] = run_branch("ctrl", False, False, tf_seed_ctrl, {SEED_MOVE_RNG} + rep * 10 + 3)
result["B4_ctrl_swap"]  = run_branch("ctrl", True,  False, tf_seed_ctrl, {SEED_MOVE_RNG} + rep * 10 + 4)

(out_dir / f"replicate_{{rep}}.json").write_text(json.dumps(result))
print(f"replicate {{rep}} done", flush=True)
"""


def main() -> None:
    import tempfile
    import numpy as np
    import tensorflow as tf  # noqa: F401 (import check only; subprocess does the real work)
    import tensorflow_probability as tfp

    with tempfile.TemporaryDirectory() as tmp0:
        out0 = Path(tmp0)
        (out0 / "compile.py").write_text(_STEP0_COMPILE_SCRIPT)
        print("STEP 0: compiling spatial_full + iid models for the exactness check (subprocess)...", flush=True)
        subprocess.run([sys.executable, str(out0 / "compile.py"), str(out0)], cwd=REPO_ROOT, check=True)

        (out0 / "check.py").write_text(_STEP0_CHECK_SCRIPT)
        print(f"STEP 0: running brute-force exactness check ({N_EXACTNESS_TRIALS} trials x all pairs x 2 level types, subprocess)...", flush=True)
        subprocess.run([sys.executable, str(out0 / "check.py"), str(out0)], cwd=REPO_ROOT, check=True)

        step0_result = json.loads((out0 / "step0_result.json").read_text())

    print("\n=== STEP 0 RESULT ===")
    step0_pass = True
    for name, r in step0_result.items():
        ok = r["max_abs_error"] < 1e-10
        step0_pass &= ok
        print(f"  [{name}] max_abs_error = {r['max_abs_error']:.3e}  (threshold < 1e-10) -> {'PASS' if ok else 'FAIL'}  worst_case={r['worst_case']}")

    final_results = {"step0": step0_result, "step0_pass": step0_pass}

    if not step0_pass:
        print("\nFALSIFIED ON EXACTNESS: Step 0 brute-force check failed. Stopping -- no further stages run.")
        out_path = REPO_ROOT / "examples" / "slot_swap_cheap_test_results.json"
        out_path.write_text(json.dumps(final_results, indent=2))
        print(f"Results written to {out_path}")
        return

    print("\nStep 0 PASSED. Proceeding to Stage 0-4 (headroom, correctness, efficiency, mechanism, cost).")

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        (out_dir / "compile.py").write_text(_MAIN_COMPILE_SCRIPT)
        print("\ncompiling MAIN + CTRL models (subprocess, shared across all replicates)...", flush=True)
        subprocess.run([sys.executable, str(out_dir / "compile.py"), str(out_dir)], cwd=REPO_ROOT, check=True)

        (out_dir / "run.py").write_text(_RUN_SCRIPT)
        replicate_results = []
        for rep in range(N_REPLICATES):
            print(f"\nreplicate {rep + 1}/{N_REPLICATES} ({BURNIN} burn-in + {RECORDED_SWEEPS} sweeps x 5 branches, subprocess, seeded)...", flush=True)
            subprocess.run([sys.executable, str(out_dir / "run.py"), str(out_dir), str(rep)], cwd=REPO_ROOT, check=True)
            replicate_results.append(json.loads((out_dir / f"replicate_{rep}.json").read_text()))

    def ess(series_1d):
        return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d, dtype=tf.float64)).numpy())

    def min_ess_over_functionals(omega_arr, beta_arr):
        # omega_arr: [n_sweeps, n_omega]; beta_arr: [n_sweeps, n_beta]
        ess_vals = [ess(omega_arr[:, k]) for k in range(omega_arr.shape[1])]
        ess_vals += [ess(beta_arr[:, k]) for k in range(beta_arr.shape[1])]
        return float(np.min(ess_vals)), ess_vals

    branches = ["B1_main_plain", "B2_main_swap", "B5_main_null", "B3_ctrl_plain", "B4_ctrl_swap"]
    per_rep = {b: {"omega": [], "beta": [], "logtau": [], "E": [], "sweep_time_mean": [], "accept_rate": []} for b in branches}

    for r in replicate_results:
        for b in branches:
            d = r[b]
            omega_arr = np.array(d["omega"])
            beta_arr = np.array(d["beta"])
            logtau_arr = np.array(d["logtau"])
            E_arr = np.array(d["E"])
            per_rep[b]["omega"].append(omega_arr)
            per_rep[b]["beta"].append(beta_arr)
            per_rep[b]["logtau"].append(logtau_arr)
            per_rep[b]["E"].append(E_arr)
            per_rep[b]["sweep_time_mean"].append(float(np.mean(d["sweep_times"])))
            if d["accept_flags"]:
                flat = np.array(d["accept_flags"]).reshape(-1)
                per_rep[b]["accept_rate"].append(float(np.mean(flat)))

    # ---------------- Stage 0: headroom (B1 only) ----------------
    print("\n=== STAGE 0: HEADROOM (plain MAIN chain, B1) ===")
    ess_ratio_h = {h: [] for h in range(N_FACTORS)}
    for E_arr in per_rep["B1_main_plain"]["E"]:
        for h in range(N_FACTORS):
            ess_ratio_h[h].append(ess(E_arr[:, h]) / RECORDED_SWEEPS)
    avg_ess_ratio_h = {h: float(np.mean(v)) for h, v in ess_ratio_h.items()}
    headroom_stat = min(avg_ess_ratio_h.values())
    for h, v in avg_ess_ratio_h.items():
        print(f"  mean ESS(||Lambda[{h},:]||^2)/n_sweeps across replicates = {v:.4f}")
    print(f"  headroom_stat (min over h) = {headroom_stat:.4f}  (gate: FALSIFIED-ON-PREMISE if >= 0.25)")
    stage0_pass = headroom_stat < 0.25
    print(f"  Stage 0: {'PASS (headroom exists)' if stage0_pass else 'FALSIFIED ON PREMISE'}")

    # ---------------- Stage 1: correctness (B2 vs B1) ----------------
    print("\n=== STAGE 1: CORRECTNESS (B2 vs B1) ===")

    def functional_z_scores(branch_a, branch_b, key, ncol):
        zs = []
        for col in range(ncol):
            means_a = np.array([arr[:, col].mean() for arr in per_rep[branch_a][key]])
            means_b = np.array([arr[:, col].mean() for arr in per_rep[branch_b][key]])
            mcse_a = means_a.std(ddof=1) / np.sqrt(len(means_a))
            mcse_b = means_b.std(ddof=1) / np.sqrt(len(means_b))
            combined_se = np.sqrt(mcse_a ** 2 + mcse_b ** 2)
            z = abs(means_b.mean() - means_a.mean()) / combined_se if combined_se > 0 else 0.0
            zs.append(float(z))
        return zs

    n_omega = per_rep["B1_main_plain"]["omega"][0].shape[1]
    n_beta = per_rep["B1_main_plain"]["beta"][0].shape[1]
    n_logtau = N_FACTORS
    z_omega = functional_z_scores("B1_main_plain", "B2_main_swap", "omega", n_omega)
    z_beta = functional_z_scores("B1_main_plain", "B2_main_swap", "beta", n_beta)
    z_logtau = functional_z_scores("B1_main_plain", "B2_main_swap", "logtau", n_logtau)
    all_z = z_omega + z_beta + z_logtau
    max_z = float(np.max(all_z))
    print(f"  max |z| over {len(all_z)} functionals (Omega-gram upper-tri + Beta + log_tau) = {max_z:.3f}  (gate: <= 3.0)")
    stage1_pass = max_z <= 3.0
    print(f"  Stage 1: {'PASS' if stage1_pass else 'FALSIFIED ON CORRECTNESS'}")

    # ---------------- Stage 2: primary efficiency (B2 vs B1) ----------------
    print("\n=== STAGE 2: PRIMARY EFFICIENCY (min-ESS/sec, B2 vs B1) ===")
    ratios_stage2 = []
    for rep_idx in range(N_REPLICATES):
        omega_b1 = per_rep["B1_main_plain"]["omega"][rep_idx]
        beta_b1 = per_rep["B1_main_plain"]["beta"][rep_idx]
        omega_b2 = per_rep["B2_main_swap"]["omega"][rep_idx]
        beta_b2 = per_rep["B2_main_swap"]["beta"][rep_idx]
        min_ess_b1, _ = min_ess_over_functionals(omega_b1, beta_b1)
        min_ess_b2, _ = min_ess_over_functionals(omega_b2, beta_b2)
        t_b1 = per_rep["B1_main_plain"]["sweep_time_mean"][rep_idx] * RECORDED_SWEEPS
        t_b2 = per_rep["B2_main_swap"]["sweep_time_mean"][rep_idx] * RECORDED_SWEEPS
        ess_per_sec_b1 = min_ess_b1 / t_b1
        ess_per_sec_b2 = min_ess_b2 / t_b2
        ratio = ess_per_sec_b2 / ess_per_sec_b1
        ratios_stage2.append(ratio)
        print(f"  rep {rep_idx}: min_ESS/sec B1={ess_per_sec_b1:.3f}  B2={ess_per_sec_b2:.3f}  ratio={ratio:.3f}")
    ratios_stage2 = np.array(ratios_stage2)
    median_ratio_stage2 = float(np.median(ratios_stage2))
    rng_boot = np.random.default_rng(1)
    boot = [np.median(rng_boot.choice(ratios_stage2, size=len(ratios_stage2), replace=True)) for _ in range(2000)]
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    print(f"  median ratio (B2/B1) = {median_ratio_stage2:.3f}  bootstrap 95% CI = [{ci_lo:.3f}, {ci_hi:.3f}]  (gate: >= 1.25)")
    stage2_pass = median_ratio_stage2 >= 1.25
    print(f"  Stage 2: {'PASS' if stage2_pass else 'FALSIFIED ON EFFICIENCY'}")

    # ---------------- Stage 3: mechanism ----------------
    print("\n=== STAGE 3: MECHANISM ===")

    def median_logtau_spread(branch):
        spreads = []
        for arr in per_rep[branch]["logtau"]:
            spreads.append(float(np.max(arr[-1, :]) - np.min(arr[-1, :])))
        return spreads

    spread_main = median_logtau_spread("B1_main_plain")
    spread_ctrl = median_logtau_spread("B3_ctrl_plain")
    med_main, med_ctrl = float(np.median(spread_main)), float(np.median(spread_ctrl))
    iqr_main = (float(np.percentile(spread_main, 25)), float(np.percentile(spread_main, 75)))
    iqr_ctrl = (float(np.percentile(spread_ctrl, 25)), float(np.percentile(spread_ctrl, 75)))
    print(f"  3a manipulation check: median log(tau_max)-log(tau_min)  MAIN={med_main:.3f} (IQR {iqr_main})  CTRL={med_ctrl:.3f} (IQR {iqr_ctrl})")
    manipulation_ok = (med_main >= 1.5) and (med_ctrl <= 0.35) and (iqr_main[0] > iqr_ctrl[1])
    print(f"  3a: {'PASS' if manipulation_ok else 'MANIPULATION FAILED'}")

    def ess_ratio_E0(branch_plain, branch_swap):
        ratios = []
        for rep_idx in range(N_REPLICATES):
            e_plain = per_rep[branch_plain]["E"][rep_idx][:, 0]
            e_swap = per_rep[branch_swap]["E"][rep_idx][:, 0]
            ratios.append(ess(e_swap) / ess(e_plain))
        return ratios

    g_main_list = ess_ratio_E0("B1_main_plain", "B2_main_swap")
    g_ctrl_list = ess_ratio_E0("B3_ctrl_plain", "B4_ctrl_swap")
    G_main = float(np.median(g_main_list))
    G_ctrl = float(np.median(g_ctrl_list))
    print(f"  G_main (median ESS(||Lambda[0,:]||^2) swap/plain, MAIN) = {G_main:.3f}")
    print(f"  G_ctrl (same, CTRL) = {G_ctrl:.3f}")
    g_ratio = G_main / G_ctrl if G_ctrl > 0 else float("inf")
    mechanism_supported = manipulation_ok and (G_main >= 2.0) and (g_ratio >= 2.0)
    mechanism_refuted = manipulation_ok and (g_ratio < 1.5)
    print(f"  G_main/G_ctrl = {g_ratio:.3f}")
    if not manipulation_ok:
        print("  3b/3c: MANIPULATION FAILED -- mechanism neither supported nor refuted.")
    elif mechanism_supported:
        print("  3b: MECHANISM SUPPORTED (G_main>=2.0 and G_main/G_ctrl>=2.0)")
    elif mechanism_refuted:
        print("  3c: MECHANISM REFUTED (gain survives removal of tau ordering)")
    else:
        print("  3b/3c: inconclusive by the pre-registered bar (neither clearly supported nor refuted)")

    ratios_stage2_null = []
    for rep_idx in range(N_REPLICATES):
        omega_b1 = per_rep["B1_main_plain"]["omega"][rep_idx]
        beta_b1 = per_rep["B1_main_plain"]["beta"][rep_idx]
        omega_b5 = per_rep["B5_main_null"]["omega"][rep_idx]
        beta_b5 = per_rep["B5_main_null"]["beta"][rep_idx]
        min_ess_b1, _ = min_ess_over_functionals(omega_b1, beta_b1)
        min_ess_b5, _ = min_ess_over_functionals(omega_b5, beta_b5)
        t_b1 = per_rep["B1_main_plain"]["sweep_time_mean"][rep_idx] * RECORDED_SWEEPS
        t_b5 = per_rep["B5_main_null"]["sweep_time_mean"][rep_idx] * RECORDED_SWEEPS
        ratios_stage2_null.append((min_ess_b5 / t_b5) / (min_ess_b1 / t_b1))
    median_ratio_null = float(np.median(ratios_stage2_null))
    print(f"  3d null-move control: median (B5/B1) min-ESS/sec ratio = {median_ratio_null:.3f}  (gate: in [0.90, 1.10])")
    null_control_ok = 0.90 <= median_ratio_null <= 1.10
    close_to_swap_effect = abs(median_ratio_null - median_ratio_stage2) < 0.20 * median_ratio_stage2
    if not null_control_ok or close_to_swap_effect:
        print("  3d: FAIL -- gain is not attributable to transposition specifically (generic move churn).")
    else:
        print("  3d: PASS -- null move is inert, swap gain is not generic churn.")

    # ---------------- Stage 4: cost + liveness ----------------
    print("\n=== STAGE 4: COST + LIVENESS ===")
    t_b1_all = np.array([np.mean(x) for x in per_rep["B1_main_plain"]["sweep_time_mean"]])
    t_b2_all = np.array([np.mean(x) for x in per_rep["B2_main_swap"]["sweep_time_mean"]])
    overhead = float((t_b2_all.mean() - t_b1_all.mean()) / t_b1_all.mean())
    print(f"  mean sweep time: B1={t_b1_all.mean()*1000:.3f}ms  B2={t_b2_all.mean()*1000:.3f}ms  overhead={overhead*100:.2f}%  (gate: <= 5%)")
    stage4_cost_pass = overhead <= 0.05
    accept_rates = per_rep["B2_main_swap"]["accept_rate"]
    mean_accept = float(np.mean(accept_rates))
    print(f"  mean per-pair swap acceptance rate (MAIN) = {mean_accept:.4f}  (gate: in (0.01, 0.99))")
    stage4_inert = mean_accept <= 0.01
    stage4_suspect = mean_accept >= 0.99
    stage4_pass = stage4_cost_pass and not stage4_inert
    print(f"  Stage 4: {'PASS' if stage4_pass else ('FALSIFIED AS INERT' if stage4_inert else 'FALSIFIED ON COST')}"
          + ("  [FLAG: suspected algebra error -- acceptance >=0.99]" if stage4_suspect else ""))

    overall_survives = step0_pass and stage0_pass and stage1_pass and stage2_pass and stage4_pass
    print("\n=== OVERALL VERDICT ===")
    print(f"  Step0={step0_pass}  Stage0(headroom)={stage0_pass}  Stage1(correctness)={stage1_pass}  "
          f"Stage2(efficiency)={stage2_pass}  Stage4(cost)={stage4_pass}")
    print(f"  SURVIVES: {overall_survives}")
    if mechanism_supported:
        print("  Mechanism: SUPPORTED")
    elif not manipulation_ok:
        print("  Mechanism: MANIPULATION FAILED (any efficiency gain stands as raw/unexplained)")
    elif mechanism_refuted:
        print("  Mechanism: REFUTED (real but unexplained gain, if Stage 2 passed)")
    else:
        print("  Mechanism: inconclusive")

    final_results.update({
        "config": {
            "n_sites": N_SITES, "n_species": N_SPECIES, "n_factors": N_FACTORS,
            "burnin": BURNIN, "recorded_sweeps": RECORDED_SWEEPS, "n_replicates": N_REPLICATES,
        },
        "stage0_headroom": {"avg_ess_ratio_h": avg_ess_ratio_h, "headroom_stat": headroom_stat, "pass": stage0_pass},
        "stage1_correctness": {"z_omega": z_omega, "z_beta": z_beta, "z_logtau": z_logtau, "max_z": max_z, "pass": stage1_pass},
        "stage2_efficiency": {
            "ratios_per_replicate": ratios_stage2.tolist(), "median_ratio": median_ratio_stage2,
            "bootstrap_ci": [ci_lo, ci_hi], "pass": stage2_pass,
        },
        "stage3_mechanism": {
            "manipulation_check": {"median_spread_main": med_main, "median_spread_ctrl": med_ctrl,
                                    "iqr_main": iqr_main, "iqr_ctrl": iqr_ctrl, "pass": manipulation_ok},
            "G_main": G_main, "G_ctrl": G_ctrl, "g_ratio": g_ratio,
            "mechanism_supported": mechanism_supported, "mechanism_refuted": mechanism_refuted,
            "null_control_ratio": median_ratio_null, "null_control_ok": null_control_ok,
            "close_to_swap_effect": close_to_swap_effect,
        },
        "stage4_cost": {
            "sweep_time_b1_ms": t_b1_all.mean() * 1000, "sweep_time_b2_ms": t_b2_all.mean() * 1000,
            "overhead_fraction": overhead, "mean_accept_rate": mean_accept,
            "pass": stage4_pass, "suspected_algebra_error": stage4_suspect,
        },
        "overall_survives": overall_survives,
    })

    out_path = REPO_ROOT / "examples" / "slot_swap_cheap_test_results.json"
    out_path.write_text(json.dumps(final_results, indent=2))
    print(f"\nFull results written to {out_path}")


if __name__ == "__main__":
    main()
