"""Efficiency gate for Lie-Jump MCMC, following its own cheap test's
"necessary-not-sufficient" caveat (see
`docs/lie_jump_mcmc_cheap_test_result_2026-10-02.md`): does augmenting
classical Gibbs with a composite Lie-Jump move (structurally-matched
rotation + closed-form-optimal scaling, the two best-performing
categories from the cheap test) produce a real ESS/wall-clock-second
gain over plain classical Gibbs alone?

This directly mirrors the methodology already used for exact-gradient
HMC (closed result #5: posterior-correct, 0.9999 correlation, but 193x
short on this exact metric) and mass-matrix preconditioning (#6: only
1.3x) -- same scalar summary (trace of the gauge-invariant
`Lambda@Lambda^T`, i.e. sum of squared `Lambda` entries, used
throughout this session's tests), same `tfp.mcmc.effective_sample_size`
estimator.

Two branches from the SAME post-burn-in state: (A) plain classical
Gibbs, no moves; (B) classical Gibbs + one composite Lie-Jump move
(matched-pair rotation, then closed-form-optimal scaling on a cycling
factor) every sweep. Both measure wall-clock time (including whatever
move overhead branch B pays) and compute ESS/wall-clock-second on the
same scalar summary.

No preregistration, no ledger seeds (seed `99400001`+).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

N_SITES = 60
N_SPECIES = 15
N_FACTORS = 3
SHARED_BURNIN = 1000
RETAINED_SWEEPS = 4000
SEED_SIMULATE = 99400001
SEED_TEST = 99500001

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
import time
import sys
from pathlib import Path
import numpy as np
from scipy.stats import norm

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
nf = {N_FACTORS}
n_sites = {N_SITES}
n_species = {N_SPECIES}
iWg_full = np.asarray(rLHyperparams[0]["iWg"])

params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}

def classical_sweep(params):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    return params

print("shared burn-in...", flush=True)
for n in range({SHARED_BURNIN}):
    params = classical_sweep(params)
print("shared burn-in done", flush=True)
shared_state = {{key: (list(value) if isinstance(value, list) else value) for key, value in params.items()}}

def get_iwg(alpha_ind, h):
    return iWg_full[int(alpha_ind[h])]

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

def solve_c_star(A_h, B_h, ns, nsp):
    exponent = ns - nsp
    disc = exponent ** 2 + 4 * A_h * B_h
    u_star = (exponent + np.sqrt(disc)) / (2 * A_h)
    return 0.5 * np.log(u_star)

def composite_move(params, local_rng, sweep_index):
    Eta = np.array(params["Eta"][0]); Lambda = np.array(params["Lambda"][0])
    alpha_ind = params["AlphaInd"][0]
    tau = np.cumprod(np.asarray(params["Delta"][0]).reshape(-1))
    Psi = np.asarray(params["Psi"][0])

    # --- rotation half (matched pair) ---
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

    # --- scaling half (closed-form optimal), cycling through factors ---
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

def run_branch(use_moves, seed):
    local_rng = np.random.default_rng(seed)
    p = {{key: (list(value) if isinstance(value, list) else value) for key, value in shared_state.items()}}
    scalar_series = []
    t0 = time.time()
    for sweep in range({RETAINED_SWEEPS}):
        p = classical_sweep(p)
        if use_moves:
            p = composite_move(p, local_rng, sweep)
        Lambda = np.asarray(p["Lambda"][0])
        scalar_series.append(float(np.sum(Lambda ** 2)))
    wall_clock = time.time() - t0
    return np.array(scalar_series), wall_clock

print("branch A: plain classical Gibbs...", flush=True)
series_a, wall_a = run_branch(use_moves=False, seed={SEED_TEST} + 1)
print(f"  done, wall_clock={{wall_a:.2f}}s", flush=True)

print("branch B: classical Gibbs + composite Lie-Jump move...", flush=True)
series_b, wall_b = run_branch(use_moves=True, seed={SEED_TEST} + 2)
print(f"  done, wall_clock={{wall_b:.2f}}s", flush=True)

result = {{
    "series_a": series_a.tolist(), "wall_a": wall_a,
    "series_b": series_b.tolist(), "wall_b": wall_b,
}}
(out_dir / "efficiency_result.json").write_text(json.dumps(result))
print("done", flush=True)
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

        print("compiling HmscModel (subprocess)...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True,
        )

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT)

        print(f"\nrunning efficiency comparison ({SHARED_BURNIN} shared burn-in + "
              f"{RETAINED_SWEEPS} retained sweeps x 2 branches, subprocess)...", flush=True)
        subprocess.run(
            [sys.executable, str(run_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True,
        )

        result = json.loads((out_dir / "efficiency_result.json").read_text())

    series_a = np.array(result["series_a"])
    series_b = np.array(result["series_b"])
    wall_a, wall_b = result["wall_a"], result["wall_b"]

    ess_a = float(tfp.mcmc.effective_sample_size(tf.constant(series_a)).numpy())
    ess_b = float(tfp.mcmc.effective_sample_size(tf.constant(series_b)).numpy())
    ess_per_sec_a = ess_a / wall_a
    ess_per_sec_b = ess_b / wall_b

    print("\n=== SUMMARY ===")
    print(f"Branch A (plain classical Gibbs):        ESS={ess_a:.1f}  wall_clock={wall_a:.2f}s  "
          f"ESS/sec={ess_per_sec_a:.4f}")
    print(f"Branch B (classical + Lie-Jump moves):    ESS={ess_b:.1f}  wall_clock={wall_b:.2f}s  "
          f"ESS/sec={ess_per_sec_b:.4f}")
    print(f"\nper-sweep wall-clock overhead: A={wall_a/RETAINED_SWEEPS*1000:.2f}ms/sweep  "
          f"B={wall_b/RETAINED_SWEEPS*1000:.2f}ms/sweep  "
          f"(B is {wall_b/wall_a:.2f}x A's per-sweep cost)")
    print(f"\nESS/sec ratio, B/A: {ess_per_sec_b/ess_per_sec_a:.3f}x")

    print("\n=== DECISION ===")
    if ess_per_sec_b > ess_per_sec_a * 1.1:
        print(f"REAL EFFICIENCY GAIN: Lie-Jump moves improve ESS/sec by {ess_per_sec_b/ess_per_sec_a:.2f}x "
              f"over plain classical Gibbs.")
    elif ess_per_sec_b > ess_per_sec_a * 0.9:
        print("NO MEANINGFUL DIFFERENCE: Lie-Jump moves neither help nor hurt ESS/sec materially -- "
              "matches the pattern of every local/augmentation mechanism tried in this research line so far "
              "(HMC, preconditioning, control variate all capped near 1x or worse).")
    else:
        print(f"REGRESSION: Lie-Jump moves make ESS/sec WORSE by {ess_per_sec_a/ess_per_sec_b:.2f}x -- "
              f"the per-move overhead outweighs any decorrelation benefit at this scale.")


if __name__ == "__main__":
    main()
