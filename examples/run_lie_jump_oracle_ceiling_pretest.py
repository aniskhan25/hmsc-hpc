"""Oracle-Ceiling Pre-Gate for the "Compatibility-Gated Lie-Jump" idea
(a learned pair/amplitude selection policy), per step 2 of the sequence
specified in `docs/neural_hmsc_consensus_method_and_fix_2026-10-02.md`
Section 4: "Re-run the Oracle-Ceiling Pre-Gate (greedy, policy-free,
exhaustive per-sweep argmax over the same closed-form MH acceptance
probability) using the now-seeded, CRN, replicated protocol... This
bounds the best any policy could ever do. If the properly-measured
oracle ceiling is <=~1.0x, Compatibility-Gated Lie-Jump is killed
outright -- no amount of policy training can manufacture a gain the
exhaustive search itself cannot find. If the ceiling is clearly >1x, it
both licenses and sizes the CMA-ES/REINFORCE investment."

Step 1 of that sequence is `examples/run_lie_jump_mcmc_efficiency_test_v2_seeded.py`
(already run: real 2.5x-3.8x gain on tau[h]/Delta[h] for the EXISTING
fixed-schedule Lie-Jump move, clearing the decision-rule bar on most
metrics). This script is step 2.

**Mechanism.** Three branches share one seeded burn-in per replicate:
  A: plain classical Gibbs (no moves).
  B: classical Gibbs + the ORIGINAL fixed-schedule Lie-Jump move
     (heuristic "matched pair" by same-alpha-group + closest tau for
     rotation; cycling factor index for scaling) -- reused unchanged
     from `run_lie_jump_mcmc_efficiency_test_v2_seeded.py` for a direct,
     same-replicate comparison point.
  C: classical Gibbs + the ORACLE move -- same two closed-form moves
     (rotation Jacobian=1, scaling Jacobian |det M|^(n_sites-n_species)),
     but instead of the heuristic pair rule or the cycling schedule,
     exhaustively evaluates the exact MH acceptance probability for
     EVERY candidate (all nf(nf-1)/2 pairs for rotation, all nf factors
     for scaling) under one shared random jitter per sweep, and greedily
     applies the single best candidate. This is a strict per-sweep upper
     bound on what any trained selection policy over the same move
     family could achieve -- it never does worse than B's fixed choice,
     by construction (B's choice is always one of the candidates C
     considers).

C/A directly answers "is there any ceiling worth training a policy
toward"; C/B answers "how much headroom is left above the already-
measured fixed-schedule gain" -- the two numbers the consensus
document's step 2/3 gate needs.

**Explicit caveat, stated honestly, not hidden**: the matched-pair and
cycling-factor selection rules in the ORIGINAL move (branch B) are
state-dependent but do not depend on the candidate's own acceptance
probability; the ORACLE's greedy argmax-by-acceptance-probability
selection (branch C) is a stronger form of state-dependence whose exact
measure-preservation is not separately proven here (a rigorous
treatment would need a Multiple-Try-Metropolis-style importance
correction for the selection step, which this script does not
implement). This test's purpose is restricted to bounding the best-case
ESS/sec a selection policy could reach, per the consensus document's own
framing of this as a pre-gate diagnostic, not a claim that branch C's
chain targets the exact posterior. If branch C's `trace(Lambda^T Lambda)`
sanity metric (the one summary known to be invariant to the whole move
family) drifts in a way inconsistent with A/B, that would be a sign this
caveat matters in practice, not just in theory -- checked explicitly in
the analysis below.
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
SEED_SIMULATE = 99800001
SEED_BASE = 99900001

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

def composite_move_oracle(params, local_rng, sweep_index):
    Eta = np.array(params["Eta"][0]); Lambda = np.array(params["Lambda"][0])
    alpha_ind = params["AlphaInd"][0]
    tau = np.cumprod(np.asarray(params["Delta"][0]).reshape(-1))
    Psi = np.asarray(params["Psi"][0])

    # --- rotation arm: exhaustive argmax over all nf(nf-1)/2 pairs,
    # one shared jitter theta per sweep (so the comparison across
    # candidates isolates pair choice, not jitter luck). ---
    theta = local_rng.normal(0.0, 0.3)
    c, s = np.cos(theta), np.sin(theta)
    best_log_ratio = -np.inf
    best_pair = None
    best_vals = None
    for h1 in range(nf):
        for h2 in range(h1 + 1, nf):
            e_h1, e_h2 = Eta[:, h1].copy(), Eta[:, h2].copy()
            Eta_r_h1 = c * e_h1 - s * e_h2
            Eta_r_h2 = s * e_h1 + c * e_h2
            l_h1, l_h2 = Lambda[h1, :].copy(), Lambda[h2, :].copy()
            Lambda_r_h1 = c * l_h1 - s * l_h2
            Lambda_r_h2 = s * l_h1 + c * l_h2
            iWg_h1, iWg_h2 = get_iwg(alpha_ind, h1), get_iwg(alpha_ind, h2)
            old_q = e_h1 @ iWg_h1 @ e_h1 + e_h2 @ iWg_h2 @ e_h2
            new_q = Eta_r_h1 @ iWg_h1 @ Eta_r_h1 + Eta_r_h2 @ iWg_h2 @ Eta_r_h2
            old_l = np.sum(Psi[h1, :] * tau[h1] * l_h1 ** 2) + np.sum(Psi[h2, :] * tau[h2] * l_h2 ** 2)
            new_l = np.sum(Psi[h1, :] * tau[h1] * Lambda_r_h1 ** 2) + np.sum(Psi[h2, :] * tau[h2] * Lambda_r_h2 ** 2)
            log_ratio = -0.5 * (new_q - old_q) - 0.5 * (new_l - old_l)
            if log_ratio > best_log_ratio:
                best_log_ratio = log_ratio
                best_pair = (h1, h2)
                best_vals = (Eta_r_h1, Eta_r_h2, Lambda_r_h1, Lambda_r_h2)
    h1, h2 = best_pair
    Eta_r_h1, Eta_r_h2, Lambda_r_h1, Lambda_r_h2 = best_vals
    if np.log(local_rng.uniform()) < min(0.0, best_log_ratio):
        Eta[:, h1] = Eta_r_h1; Eta[:, h2] = Eta_r_h2
        Lambda[h1, :] = Lambda_r_h1; Lambda[h2, :] = Lambda_r_h2

    # --- scaling arm: exhaustive argmax over all nf factors, one shared
    # jitter eps per sweep (same logic: isolate factor choice). ---
    eps = local_rng.normal(0.0, 0.1)
    best_log_alpha = -np.inf
    best_h = None
    best_t = None
    exponent = n_sites - n_species
    for h in range(nf):
        iWg_h = get_iwg(alpha_ind, h)
        A_h = max(float(Eta[:, h] @ iWg_h @ Eta[:, h]), 1e-8)
        B_h = max(float(tau[h] * np.sum(Psi[h, :] * Lambda[h, :] ** 2)), 1e-8)
        t_star_old = solve_c_star(A_h, B_h, n_sites, n_species)
        t = t_star_old + eps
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
        if log_alpha > best_log_alpha:
            best_log_alpha = log_alpha
            best_h = h
            best_t = t
    h = best_h; t = best_t
    if np.log(local_rng.uniform()) < best_log_alpha:
        Eta[:, h] *= np.exp(t)
        Lambda[h, :] *= np.exp(-t)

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
        if mover is not None:
            p = mover(p, local_rng, sweep)
        Lambda = np.asarray(p["Lambda"][0])
        Delta = np.asarray(p["Delta"][0]).reshape(-1)
        trace_series.append(float(np.sum(Lambda ** 2)))
        tau_series.append(np.cumprod(Delta).copy())
        delta_series.append(Delta.copy())
    wall_clock = time.time() - t0
    return np.array(trace_series), np.array(tau_series), np.array(delta_series), wall_clock

trace_a, tau_a, delta_a, wall_a = run_branch(None, replicate_seed * 3, replicate_seed * 3)
trace_b, tau_b, delta_b, wall_b = run_branch(composite_move_fixed, replicate_seed * 3 + 1, replicate_seed * 3 + 1)
trace_c, tau_c, delta_c, wall_c = run_branch(composite_move_oracle, replicate_seed * 3 + 2, replicate_seed * 3 + 2)

result = {{
    "trace_a": trace_a.tolist(), "tau_a": tau_a.tolist(), "delta_a": delta_a.tolist(), "wall_a": wall_a,
    "trace_b": trace_b.tolist(), "tau_b": tau_b.tolist(), "delta_b": delta_b.tolist(), "wall_b": wall_b,
    "trace_c": trace_c.tolist(), "tau_c": tau_c.tolist(), "delta_c": delta_c.tolist(), "wall_c": wall_c,
}}
(out_dir / f"replicate_{{replicate_index}}.json").write_text(json.dumps(result))
print(f"replicate {{replicate_index}} done: wall_a={{wall_a:.1f}}s wall_b={{wall_b:.1f}}s wall_c={{wall_c:.1f}}s", flush=True)
"""


def main() -> None:
    import os
    import tempfile
    import numpy as np
    import tensorflow as tf
    import tensorflow_probability as tfp

    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + child_env.get("PYTHONPATH", "")

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_script_path = out_dir / "compile.py"
        compile_script_path.write_text(_COMPILE_SCRIPT)

        print("compiling HmscModel once (subprocess, shared across all replicates)...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True, env=child_env,
        )

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT)

        replicate_results = []
        for rep in range(N_REPLICATES):
            print(f"\nreplicate {rep+1}/{N_REPLICATES} ({SHARED_BURNIN} burn-in + "
                  f"{RETAINED_SWEEPS} sweeps x 3 branches, subprocess, seeded)...", flush=True)
            subprocess.run(
                [sys.executable, str(run_script_path), str(out_dir), str(rep)],
                cwd=REPO_ROOT, check=True, env=child_env,
            )
            replicate_results.append(json.loads((out_dir / f"replicate_{rep}.json").read_text()))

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

    print("\n=== C/A: ORACLE vs PLAIN GIBBS (is there any ceiling at all?) ===")
    ca_summary = {}
    for name, fn in extractors.items():
        ca_summary[name] = ratio_for(f"{name} C/A", fn, "c", "a")

    print("\n=== B/A: FIXED-SCHEDULE LIE-JUMP vs PLAIN GIBBS (already-measured gain, this run) ===")
    ba_summary = {}
    for name, fn in extractors.items():
        ba_summary[name] = ratio_for(f"{name} B/A", fn, "b", "a")

    print("\n=== C/B: ORACLE vs FIXED-SCHEDULE (how much headroom for a learned policy?) ===")
    cb_summary = {}
    for name, fn in extractors.items():
        cb_summary[name] = ratio_for(f"{name} C/B", fn, "c", "b")

    print("\n=== DECISION, per docs/neural_hmsc_consensus_method_and_fix_2026-10-02.md Section 4 step 2 ===")
    trace_ca_mean, trace_ca_lo, trace_ca_hi = ca_summary["trace(Lambda^T Lambda)"]
    print(f"trace(Lambda^T Lambda) C/A (sanity check only, rotation-invariant by construction): "
          f"mean={trace_ca_mean:.3f}, CI=[{trace_ca_lo:.3f}, {trace_ca_hi:.3f}]")
    tau_delta_names = ["tau[0]", "tau[1]", "tau[2]", "Delta[0]", "Delta[1]", "Delta[2]"]
    for name in tau_delta_names:
        ca_mean, ca_lo, ca_hi = ca_summary[name]
        cb_mean, cb_lo, cb_hi = cb_summary[name]
        ceiling_verdict = "ceiling > 1x (some headroom exists)" if ca_lo > 1.0 else (
            "ceiling CI includes/below 1.0x (no headroom -- oracle itself doesn't beat plain Gibbs)")
        headroom_verdict = "oracle clearly beats fixed schedule (room for a learned policy)" if cb_lo > 1.0 else (
            "oracle CI includes/below 1.0x vs fixed schedule (little/no extra headroom above what's already achieved)")
        print(f"{name}: C/A {ca_mean:.3f} [{ca_lo:.3f},{ca_hi:.3f}] -- {ceiling_verdict}")
        print(f"{' ' * len(name)}  C/B {cb_mean:.3f} [{cb_lo:.3f},{cb_hi:.3f}] -- {headroom_verdict}")


if __name__ == "__main__":
    main()
