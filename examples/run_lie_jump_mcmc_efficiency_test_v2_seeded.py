"""Corrected efficiency test for the Lie-Jump composite move, fixing a
real methodological bug found in
`examples/run_lie_jump_mcmc_efficiency_test.py` (the script behind
`docs/lie_jump_mcmc_efficiency_test_result_2026-10-02.md`'s "falsified,
0.789x regression" conclusion) and confirmed independently via
`docs/neural_hmsc_consensus_method_and_fix_2026-10-02.md`'s consensus
workflow: that script's `seed=` parameter only controlled the Lie-Jump
move's own jitter (a local `numpy` RNG) -- every classical Gibbs
updater (`updateZ`, `updateBetaLambda`, `updateGammaV`, `updateRhoInd`,
`updateLambdaPriors`, `updateEta`, `updateAlpha`) draws from TF's
GLOBAL, UNSEEDED random state (`grep -rn "set_seed\\|seed=" hmsc/updaters/*.py`
returns no matches). That means the original single-run comparison
(branch A vs. branch B) was comparing two uncontrolled, irreproducible
random realizations -- confirmed directly: rerunning the original
script's own logic twice more (see `docs/neural_hmsc_consensus_method_and_fix_2026-10-02.md`
section 5) gave ESS/sec ratios of 4.708x and 2.093x (both GAINS) on the
same `trace(Lambda^T Lambda)` metric that the sealed run reported as a
0.789x regression. The original conclusion was not reproducible and
should not have been trusted as stated.

**The fix**: explicit `tf.random.set_seed(...)` per replicate, run
`N_REPLICATES` independent replicates (each with its own seed for the
shared burn-in and each branch), and report the mean and 95% CI of the
ESS/sec ratio across replicates -- not a single-run point estimate.
This does not attempt full common-random-numbers pairing between
branches A and B within one replicate (that would require threading a
consistent stateless RNG through every classical updater, a much larger
change to `hmsc`'s own code this project's discipline avoids); it
instead makes each replicate's own randomness fully reproducible and
averages over enough independent replicates to characterize the real
distribution of outcomes, not one arbitrary draw from it.

Same scalar summaries as the metric-retargeting fix identified in the
consensus working session: `trace(Lambda^T Lambda)` (retained for
continuity with the original falsified result, despite being exactly
rotation-invariant by construction) plus `tau[h]`, `Delta[h]`, and
`AlphaInd[h]` switch rate (the scalars the move family can actually
move). Same model scale (60 sites, 15 species, 3 factors) and move
definition (structurally-matched-pair rotation + closed-form-optimal
scaling, cycling factors) as the original test, for direct
comparability.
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
N_REPLICATES = 10
SEED_SIMULATE = 99600001
SEED_BASE = 99700001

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

# FIX: explicitly seed TF's global random state before the burn-in, so
# this replicate's own randomness is fully reproducible and distinct
# from every other replicate (previously: fully unseeded, giving
# irreproducible, uncontrolled results each run).
tf.random.set_seed(replicate_seed)
params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}
for n in range({SHARED_BURNIN}):
    params = classical_sweep(params)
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

def run_branch(use_moves, tf_seed, np_seed):
    # FIX: explicit, branch-specific, reproducible seeding of BOTH the
    # TF global state (consumed by the classical updaters) and the
    # move's own numpy RNG -- previously only the latter was seeded.
    tf.random.set_seed(tf_seed)
    local_rng = np.random.default_rng(np_seed)
    p = {{key: (list(value) if isinstance(value, list) else value) for key, value in shared_state.items()}}
    trace_series, tau_series, delta_series, alpha_series = [], [], [], []
    t0 = time.time()
    for sweep in range({RETAINED_SWEEPS}):
        p = classical_sweep(p)
        if use_moves:
            p = composite_move(p, local_rng, sweep)
        Lambda = np.asarray(p["Lambda"][0])
        Delta = np.asarray(p["Delta"][0]).reshape(-1)
        alpha_ind = np.asarray(p["AlphaInd"][0]).reshape(-1)
        trace_series.append(float(np.sum(Lambda ** 2)))
        tau_series.append(np.cumprod(Delta).copy())
        delta_series.append(Delta.copy())
        alpha_series.append(alpha_ind.copy())
    wall_clock = time.time() - t0
    return (np.array(trace_series), np.array(tau_series), np.array(delta_series),
            np.array(alpha_series), wall_clock)

trace_a, tau_a, delta_a, alpha_a, wall_a = run_branch(False, replicate_seed * 2, replicate_seed * 2)
trace_b, tau_b, delta_b, alpha_b, wall_b = run_branch(True, replicate_seed * 2 + 1, replicate_seed * 2 + 1)

result = {{
    "trace_a": trace_a.tolist(), "tau_a": tau_a.tolist(), "delta_a": delta_a.tolist(), "alpha_a": alpha_a.tolist(), "wall_a": wall_a,
    "trace_b": trace_b.tolist(), "tau_b": tau_b.tolist(), "delta_b": delta_b.tolist(), "alpha_b": alpha_b.tolist(), "wall_b": wall_b,
}}
(out_dir / f"replicate_{{replicate_index}}.json").write_text(json.dumps(result))
print(f"replicate {{replicate_index}} done: wall_a={{wall_a:.1f}}s wall_b={{wall_b:.1f}}s", flush=True)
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
            cwd=REPO_ROOT, check=True,
        )

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT)

        replicate_results = []
        for rep in range(N_REPLICATES):
            print(f"\nreplicate {rep+1}/{N_REPLICATES} ({SHARED_BURNIN} burn-in + "
                  f"{RETAINED_SWEEPS} sweeps x 2 branches, subprocess, seeded)...", flush=True)
            subprocess.run(
                [sys.executable, str(run_script_path), str(out_dir), str(rep)],
                cwd=REPO_ROOT, check=True,
            )
            replicate_results.append(json.loads((out_dir / f"replicate_{rep}.json").read_text()))

    def ess(series_1d):
        return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d)).numpy())

    def ratio_for(name, extract_fn):
        ratios = []
        for r in replicate_results:
            series_a = extract_fn(np.array(r["trace_a"]), np.array(r["tau_a"]), np.array(r["delta_a"]), np.array(r["alpha_a"]))
            series_b = extract_fn(np.array(r["trace_b"]), np.array(r["tau_b"]), np.array(r["delta_b"]), np.array(r["alpha_b"]))
            ea, eb = ess(series_a), ess(series_b)
            ratios.append((eb / r["wall_b"]) / (ea / r["wall_a"]))
        ratios = np.array(ratios)
        mean = ratios.mean()
        se = ratios.std(ddof=1) / np.sqrt(len(ratios))
        ci_lo, ci_hi = mean - 1.96 * se, mean + 1.96 * se
        print(f"{name:20s} ratios across {len(ratios)} reps: {np.round(ratios, 3).tolist()}")
        print(f"{'':20s} mean={mean:.3f}  95% CI=[{ci_lo:.3f}, {ci_hi:.3f}]")
        return mean, ci_lo, ci_hi

    print("\n=== PROPERLY SEEDED, REPLICATED RESULT ===")
    summary = {}
    summary["trace(Lambda^T Lambda)"] = ratio_for("trace", lambda t, tau, d, a: t)
    for h in range(N_FACTORS):
        summary[f"tau[{h}]"] = ratio_for(f"tau[{h}]", lambda t, tau, d, a, h=h: tau[:, h])
        summary[f"Delta[{h}]"] = ratio_for(f"Delta[{h}]", lambda t, tau, d, a, h=h: d[:, h])

    print("\n=== COMPARISON TO THE ORIGINAL (UNSEEDED, SINGLE-RUN) CONCLUSION ===")
    print("Original run_lie_jump_mcmc_efficiency_test.py (unseeded, N=1): trace ratio = 0.789x (regression)")
    print(f"This corrected, seeded, N={N_REPLICATES}-replicate result: "
          f"trace ratio mean={summary['trace(Lambda^T Lambda)'][0]:.3f}, "
          f"95% CI=[{summary['trace(Lambda^T Lambda)'][1]:.3f}, {summary['trace(Lambda^T Lambda)'][2]:.3f}]")
    ci_lo, ci_hi = summary["trace(Lambda^T Lambda)"][1], summary["trace(Lambda^T Lambda)"][2]
    if ci_lo <= 1.0 <= ci_hi:
        print("CI includes 1.0x: no statistically distinguishable effect on this metric at this replicate count.")
    elif ci_lo > 1.0:
        print("CI excludes 1.0x on the GAIN side.")
    else:
        print("CI excludes 1.0x on the REGRESSION side.")


if __name__ == "__main__":
    main()
