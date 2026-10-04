"""Confirmation test for the CMA-ES-trained "Compatibility-Gated
Lie-Jump" policy (`pyhmsc/neural/lie_jump_policy.py`,
`examples/run_lie_jump_cmaes_training.py`), per step 3's final
validation: does the trained policy actually beat plain Gibbs and the
existing fixed-schedule Lie-Jump move at full scale, properly measured
(N=10 seeded replicates, same discipline as every other efficiency
measurement this session)?

Three branches share one seeded burn-in per replicate (same 60/15/3
scale, 1000 burn-in, 4000 retained sweeps, N=10 replicates as every
other confirmation test this session):
  A: plain classical Gibbs.
  B: classical Gibbs + the existing fixed-schedule Lie-Jump move.
  C: classical Gibbs + the CMA-ES-TRAINED policy move (loads
     runs/lie_jump_cmaes_training/final_best_policy_params.npy).

Reports C/A and C/B for trace(Lambda^T Lambda) (sanity only),
tau[0..2], Delta[0..2] -- same metrics, same decision framing as
docs/lie_jump_oracle_ceiling_pretest_result_2026-10-02.md.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_repo_root_str = str(REPO_ROOT)
sys.path = [p for p in sys.path if p != _repo_root_str]
sys.path.insert(0, _repo_root_str)

N_SITES = 60
N_SPECIES = 15
N_FACTORS = 3
SHARED_BURNIN = 1000
RETAINED_SWEEPS = 4000
N_REPLICATES = 10
SEED_SIMULATE = 99960001
SEED_BASE = 99970001
TRAINED_POLICY_PATH = REPO_ROOT / "runs" / "lie_jump_cmaes_training" / "final_best_policy_params.npy"

_COMPILE_SCRIPT = f"""
import sys
from pathlib import Path
_repo_root = {str(REPO_ROOT)!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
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
import time
import sys
from pathlib import Path
import numpy as np
_repo_root = {str(REPO_ROOT)!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
import tensorflow as tf
from scipy.stats import norm

from hmsc.utils.export_native_utils import load_native_params
from hmsc.updaters.updateZ import updateZ
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateGammaV import updateGammaV
from hmsc.updaters.updateRhoInd import updateRhoInd
from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
from hmsc.updaters.updateEta import updateEta
from hmsc.updaters.updateAlpha import updateAlpha
from pyhmsc.neural.lie_jump_policy import composite_move_policy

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
iWg_full = np.asarray(rLHyperparams[0]["iWg"])
theta_params = np.load({str(TRAINED_POLICY_PATH)!r})

replicate_seed = {SEED_BASE} + replicate_index

def classical_sweep(params):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    return params

tf.random.set_seed(replicate_seed)
params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}
for n in range({SHARED_BURNIN}):
    params = classical_sweep(params)
shared_state = {{key: (list(value) if isinstance(value, list) else value) for key, value in params.items()}}

def get_iwg(alpha_ind, h):
    return iWg_full[int(alpha_ind[h])]

def solve_c_star(A_h, B_h, ns, nsp):
    exponent = ns - nsp
    disc = exponent ** 2 + 4 * A_h * B_h
    u_star = (exponent + np.sqrt(disc)) / (2 * A_h)
    return 0.5 * np.log(u_star)

def matched_pair(alpha_ind, tau):
    best = None
    for h1 in range(nf):
        for h2 in range(h1 + 1, nf):
            same_alpha = int(alpha_ind[h1]) == int(alpha_ind[h2])
            tau_dist = abs(tau[h1] - tau[h2])
            score = (0 if same_alpha else 1, tau_dist)
            if best is None or score < best[0]:
                best = (score, h1, h2)
    return best[1], best[2]

def composite_move_fixed(params, local_rng, sweep_index):
    Eta = np.array(params["Eta"][0]); Lambda = np.array(params["Lambda"][0])
    alpha_ind = params["AlphaInd"][0]
    tau = np.cumprod(np.asarray(params["Delta"][0]).reshape(-1))
    Psi = np.asarray(params["Psi"][0])

    h1, h2 = matched_pair(alpha_ind, tau)
    theta = local_rng.normal(0.0, 0.3)
    c, s = np.cos(theta), np.sin(theta)
    Eta_r = Eta.copy(); Lambda_r = Lambda.copy()
    e_h1, e_h2 = Eta[:, h1].copy(), Eta[:, h2].copy()
    Eta_r[:, h1] = c * e_h1 - s * e_h2
    Eta_r[:, h2] = s * e_h1 + c * e_h2
    l_h1, l_h2 = Lambda[h1, :].copy(), Lambda[h2, :].copy()
    Lambda_r[h1, :] = c * l_h1 - s * l_h2
    Lambda_r[h2, :] = s * l_h1 + c * l_h2
    iWg_h1, iWg_h2 = get_iwg(alpha_ind, h1), get_iwg(alpha_ind, h2)
    old_q = e_h1 @ iWg_h1 @ e_h1 + e_h2 @ iWg_h2 @ e_h2
    new_q = Eta_r[:, h1] @ iWg_h1 @ Eta_r[:, h1] + Eta_r[:, h2] @ iWg_h2 @ Eta_r[:, h2]
    old_l = np.sum(Psi[h1, :] * tau[h1] * l_h1 ** 2) + np.sum(Psi[h2, :] * tau[h2] * l_h2 ** 2)
    new_l = np.sum(Psi[h1, :] * tau[h1] * Lambda_r[h1, :] ** 2) + np.sum(Psi[h2, :] * tau[h2] * Lambda_r[h2, :] ** 2)
    log_ratio = -0.5 * (new_q - old_q) - 0.5 * (new_l - old_l)
    if np.log(local_rng.uniform()) < min(0.0, log_ratio):
        Eta, Lambda = Eta_r, Lambda_r

    h = sweep_index % nf
    iWg_h = get_iwg(alpha_ind, h)
    A_h = max(float(Eta[:, h] @ iWg_h @ Eta[:, h]), 1e-8)
    B_h = max(float(tau[h] * np.sum(Psi[h, :] * Lambda[h, :] ** 2)), 1e-8)
    t_star_old = solve_c_star(A_h, B_h, n_sites, n_species)
    t = local_rng.normal(t_star_old, 0.1)
    exponent = n_sites - n_species
    log_target_ratio = (
        -0.5 * (np.exp(2 * t) - 1) * A_h
        - 0.5 * (np.exp(-2 * t) - 1) * B_h
        + exponent * t
    )
    A_h_new = np.exp(2 * t) * A_h
    B_h_new = np.exp(-2 * t) * B_h
    t_star_new = solve_c_star(A_h_new, B_h_new, n_sites, n_species)
    log_q_reverse = norm.logpdf(-t, loc=t_star_new, scale=0.1)
    log_q_forward = norm.logpdf(t, loc=t_star_old, scale=0.1)
    log_alpha = min(0.0, log_target_ratio + log_q_reverse - log_q_forward)
    if np.log(local_rng.uniform()) < log_alpha:
        Eta_s = Eta.copy(); Lambda_s = Lambda.copy()
        Eta_s[:, h] *= np.exp(t)
        Lambda_s[h, :] *= np.exp(-t)
        Eta, Lambda = Eta_s, Lambda_s

    params["Eta"][0] = Eta
    params["Lambda"][0] = Lambda
    return params

def run_branch(mover, tf_seed, np_seed):
    tf.random.set_seed(tf_seed)
    local_rng = np.random.default_rng(np_seed)
    p = {{key: (list(value) if isinstance(value, list) else value) for key, value in shared_state.items()}}
    trace_series, tau_series, delta_series = [], [], []
    t0 = time.time()
    for sweep in range({RETAINED_SWEEPS}):
        p = classical_sweep(p)
        if mover == "fixed":
            p = composite_move_fixed(p, local_rng, sweep)
        elif mover == "trained":
            p = composite_move_policy(p, theta_params, local_rng, iWg_full, n_sites, n_species, nf)
        Lambda = np.asarray(p["Lambda"][0])
        Delta = np.asarray(p["Delta"][0]).reshape(-1)
        trace_series.append(float(np.sum(Lambda ** 2)))
        tau_series.append(np.cumprod(Delta).copy())
        delta_series.append(Delta.copy())
    wall_clock = time.time() - t0
    return np.array(trace_series), np.array(tau_series), np.array(delta_series), wall_clock

trace_a, tau_a, delta_a, wall_a = run_branch(None, replicate_seed * 3, replicate_seed * 3)
trace_b, tau_b, delta_b, wall_b = run_branch("fixed", replicate_seed * 3 + 1, replicate_seed * 3 + 1)
trace_c, tau_c, delta_c, wall_c = run_branch("trained", replicate_seed * 3 + 2, replicate_seed * 3 + 2)

result = {{
    "trace_a": trace_a.tolist(), "tau_a": tau_a.tolist(), "delta_a": delta_a.tolist(), "wall_a": wall_a,
    "trace_b": trace_b.tolist(), "tau_b": tau_b.tolist(), "delta_b": delta_b.tolist(), "wall_b": wall_b,
    "trace_c": trace_c.tolist(), "tau_c": tau_c.tolist(), "delta_c": delta_c.tolist(), "wall_c": wall_c,
}}
(out_dir / f"replicate_{{replicate_index}}.json").write_text(json.dumps(result))
print(f"replicate {{replicate_index}} done: wall_a={{wall_a:.1f}}s wall_b={{wall_b:.1f}}s wall_c={{wall_c:.1f}}s", flush=True)
"""


def main() -> None:
    import tempfile
    import numpy as np
    import tensorflow as tf
    import tensorflow_probability as tfp

    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + child_env.get("PYTHONPATH", "")

    run_dir = REPO_ROOT / "runs" / "lie_jump_trained_policy_confirmation"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir = run_dir

    compile_script_path = out_dir / "compile.py"
    compile_script_path.write_text(_COMPILE_SCRIPT)
    if not (out_dir / "init_json_path.txt").exists():
        print("compiling HmscModel once (subprocess, shared across all replicates)...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True, env=child_env,
        )

    run_script_path = out_dir / "run.py"
    run_script_path.write_text(_RUN_SCRIPT)

    replicate_results = []
    for rep in range(N_REPLICATES):
        rep_file = out_dir / f"replicate_{rep}.json"
        if rep_file.exists():
            replicate_results.append(json.loads(rep_file.read_text()))
            continue
        print(f"\nreplicate {rep+1}/{N_REPLICATES} ({SHARED_BURNIN} burn-in + "
              f"{RETAINED_SWEEPS} sweeps x 3 branches, subprocess, seeded)...", flush=True)
        subprocess.run(
            [sys.executable, str(run_script_path), str(out_dir), str(rep)],
            cwd=REPO_ROOT, check=True, env=child_env,
        )
        replicate_results.append(json.loads(rep_file.read_text()))

    def ess(series_1d):
        return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d)).numpy())

    def ratio_for(name, extract_fn, num_key, den_key):
        ratios = []
        for r in replicate_results:
            series_num = extract_fn(np.array(r[f"trace_{num_key}"]), np.array(r[f"tau_{num_key}"]), np.array(r[f"delta_{num_key}"]))
            series_den = extract_fn(np.array(r[f"trace_{den_key}"]), np.array(r[f"tau_{den_key}"]), np.array(r[f"delta_{den_key}"]))
            e_num, e_den = ess(series_num), ess(series_den)
            ratios.append((e_num / r[f"wall_{num_key}"]) / (e_den / r[f"wall_{den_key}"]))
        ratios = np.array(ratios)
        mean = ratios.mean()
        se = ratios.std(ddof=1) / np.sqrt(len(ratios))
        ci_lo, ci_hi = mean - 1.96 * se, mean + 1.96 * se
        print(f"{name:24s} ratios across {len(ratios)} reps: {np.round(ratios, 3).tolist()}")
        print(f"{'':24s} mean={mean:.3f}  95% CI=[{ci_lo:.3f}, {ci_hi:.3f}]")
        return mean, ci_lo, ci_hi

    extractors = {
        "trace(Lambda^T Lambda)": lambda t, tau, d: t,
        "tau[0]": lambda t, tau, d: tau[:, 0],
        "tau[1]": lambda t, tau, d: tau[:, 1],
        "tau[2]": lambda t, tau, d: tau[:, 2],
        "Delta[0]": lambda t, tau, d: d[:, 0],
        "Delta[1]": lambda t, tau, d: d[:, 1],
        "Delta[2]": lambda t, tau, d: d[:, 2],
    }

    print("\n=== C/A: TRAINED POLICY vs PLAIN GIBBS ===")
    ca_summary = {}
    for name, fn in extractors.items():
        ca_summary[name] = ratio_for(f"{name} C/A", fn, "c", "a")

    print("\n=== B/A: FIXED-SCHEDULE LIE-JUMP vs PLAIN GIBBS (this run) ===")
    ba_summary = {}
    for name, fn in extractors.items():
        ba_summary[name] = ratio_for(f"{name} B/A", fn, "b", "a")

    print("\n=== C/B: TRAINED POLICY vs FIXED-SCHEDULE (did training help?) ===")
    cb_summary = {}
    for name, fn in extractors.items():
        cb_summary[name] = ratio_for(f"{name} C/B", fn, "c", "b")

    print("\n=== DECISION ===")
    tau_delta_names = ["tau[0]", "tau[1]", "tau[2]", "Delta[1]", "Delta[2]"]
    for name in tau_delta_names:
        ca_mean, ca_lo, ca_hi = ca_summary[name]
        cb_mean, cb_lo, cb_hi = cb_summary[name]
        print(f"{name}: C/A {ca_mean:.3f} [{ca_lo:.3f},{ca_hi:.3f}]   "
              f"C/B {cb_mean:.3f} [{cb_lo:.3f},{cb_hi:.3f}]")


if __name__ == "__main__":
    main()
