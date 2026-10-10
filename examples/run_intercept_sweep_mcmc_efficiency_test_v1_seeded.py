"""Full-scale, properly-seeded N=10-replicate efficiency confirmation for
the "Intercept-Sweep Gibbs Move" (Eta-Beta recentering), mirroring the
exact scale, replication discipline, and seeding pattern used for
Lie-Jump's own validated efficiency confirmation
(`examples/run_lie_jump_mcmc_efficiency_test_v2_seeded.py`,
`docs/lie_jump_mcmc_efficiency_test_CORRECTION_2026-10-02.md`).

Prior results this move has already cleared, at smaller/cheaper scale:
- `docs/neural_hmsc_prover_disprover_tournament_result_2026-10-06.md`
  Result A: 25 sites/8 species/2 factors, AlphaInd pinned to two grid
  extremes, N=5 replicates -- median ESS ratio 3.78x (smooth) / 2.02x
  (rough), no correctness violation. Falsified AS A MECHANISM CLAIM
  (gain should vanish in the rough regime per the proposal's own
  prediction; it didn't), but the move itself and its real gain were
  not in question.
- `docs/intercept_sweep_spatial_range_doseresponse_result_2026-10-07.md`:
  25 sites/8 species/2 factors, true spatial_range varied directly in
  the data-generating process, AlphaInd left to float naturally, N=4
  replicates per spatial_range point -- ESS gain >1.0x at EVERY point
  tested (1.06x-1.84x), no correctness violation in any configuration.
  Mechanism question (spatial-confounding-specific vs. generic two-block
  decorrelation) left unresolved, but exactness and a real gain were
  reconfirmed independently of the mechanism debate.

This script settles the only thing that still matters for a production
claim regardless of mechanism: does the gain hold up at REAL production
scale with proper replication, exactly as Lie-Jump was itself confirmed?
`AlphaInd` is NOT pinned (updateAlpha runs every sweep, matching real
deployment) and `spatial_range` is left at the simulator's own default
(not engineered toward either extreme) -- this measures the move under
ordinary, non-adversarial conditions.

Same properly-seeded-replicate discipline as the Lie-Jump correction:
explicit `tf.random.set_seed(...)` per replicate (both the shared
burn-in and each branch), N=10 independent replicates, mean + 95% CI
of the ESS/sec ratio -- not a single-run point estimate. Does not
attempt common-random-numbers pairing between branches, same documented
limitation as the Lie-Jump script.

Measured quantities: `Beta[0,:]` mean-over-species (the directly
recentered fixed-effect quantity, matching both prior cheap tests) plus
`Eta[:,h]` mean-over-sites per factor (the directly recentered
random-effect quantity) -- together these are the two sides of the
exact null direction the move draws from, so both should show the
efficiency benefit if the mechanism is real in either its claimed or
alternative form.
"""

from __future__ import annotations

import json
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
SEED_SIMULATE = 99500001
SEED_BASE = 99500501

_COMPILE_SCRIPT = f"""
import sys
_repo_root = {str(REPO_ROOT)!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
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
_repo_root = {str(REPO_ROOT)!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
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
iWg_full = np.asarray(rLHyperparams[0]["iWg"])
T = np.asarray(modelData["T"])  # [ns, nt]

Xeff0 = np.asarray(initParList[0]["Xeff"])[:, 0]
assert np.allclose(Xeff0, 1.0), f"Xeff column 0 is not all-ones: {{Xeff0}}"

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

def intercept_sweep_move(params, local_rng):
    \"\"\"Exact closed-form Gibbs draw of the shared Eta/Beta[0,:] null
    direction v, applied once per factor h. Unchanged from the two prior
    cheap tests (tournament result A, spatial-range dose-response).\"\"\"
    Eta = np.array(params["Eta"][0])       # [n_sites, nf]
    Lambda = np.array(params["Lambda"][0]) # [nf, n_species]
    Beta = np.array(params["Beta"])        # [nc, ns]
    iV = np.array(params["iV"])            # [nc, nc]
    Gamma = np.array(params["Gamma"])      # [nc, nt]
    Mu = Gamma @ T.T                       # [nc, ns]
    alpha_ind = np.array(params["AlphaInd"][0]).reshape(-1)
    ones = np.ones(n_sites)

    for h in range(nf):
        iWg_h = iWg_full[int(alpha_ind[h])]
        Eta_h = Eta[:, h]
        Lambda_h = Lambda[h, :]

        P_eta = float(ones @ iWg_h @ ones)
        Q_eta = float(ones @ iWg_h @ Eta_h)

        w = Beta[1:, :] - Mu[1:, :]
        u = Beta[0, :] - Mu[0, :]
        P_beta = float(iV[0, 0] * np.sum(Lambda_h ** 2))
        Q_beta = float(np.sum(Lambda_h * (iV[0, 0] * u + iV[0, 1:] @ w)))

        precision = P_eta + P_beta
        mean_v = (Q_eta - Q_beta) / precision
        v = local_rng.normal(mean_v, 1.0 / np.sqrt(precision))

        Eta[:, h] = Eta_h - v
        Beta[0, :] = Beta[0, :] + v * Lambda_h

    params["Eta"][0] = Eta
    params["Beta"] = Beta
    return params

def run_branch(use_move, tf_seed, np_seed):
    tf.random.set_seed(tf_seed)
    local_rng = np.random.default_rng(np_seed)
    p = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}
    beta0_series, eta_mean_series = [], []
    t0 = time.time()
    for sweep in range({RETAINED_SWEEPS}):
        p = classical_sweep(p)
        if use_move:
            p = intercept_sweep_move(p, local_rng)
        Beta = np.asarray(p["Beta"])
        Eta = np.asarray(p["Eta"][0])
        beta0_series.append(float(np.mean(Beta[0, :])))
        eta_mean_series.append(np.mean(Eta, axis=0).copy())
    wall_clock = time.time() - t0
    return np.array(beta0_series), np.array(eta_mean_series), wall_clock

trace_a_beta0, trace_a_eta, wall_a = run_branch(False, replicate_seed * 2, replicate_seed * 2)
trace_b_beta0, trace_b_eta, wall_b = run_branch(True, replicate_seed * 2 + 1, replicate_seed * 2 + 1)

result = {{
    "beta0_a": trace_a_beta0.tolist(), "eta_a": trace_a_eta.tolist(), "wall_a": wall_a,
    "beta0_b": trace_b_beta0.tolist(), "eta_b": trace_b_eta.tolist(), "wall_b": wall_b,
}}
(out_dir / f"replicate_{{replicate_index}}.json").write_text(json.dumps(result))
print(f"replicate {{replicate_index}} done: wall_a={{wall_a:.1f}}s wall_b={{wall_b:.1f}}s", flush=True)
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
                  f"{RETAINED_SWEEPS} sweeps x 2 branches, subprocess, seeded)...", flush=True)
            subprocess.run(
                [sys.executable, str(run_script_path), str(out_dir), str(rep)],
                cwd=REPO_ROOT, check=True, env=child_env,
            )
            replicate_results.append(json.loads((out_dir / f"replicate_{rep}.json").read_text()))

    def ess(series_1d):
        return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d)).numpy())

    def ratio_for(name, extract_fn):
        ratios = []
        for r in replicate_results:
            series_a = extract_fn(np.array(r["beta0_a"]), np.array(r["eta_a"]))
            series_b = extract_fn(np.array(r["beta0_b"]), np.array(r["eta_b"]))
            ea, eb = ess(series_a), ess(series_b)
            ratios.append((eb / r["wall_b"]) / (ea / r["wall_a"]))
        ratios = np.array(ratios)
        mean = ratios.mean()
        se = ratios.std(ddof=1) / np.sqrt(len(ratios))
        ci_lo, ci_hi = mean - 1.96 * se, mean + 1.96 * se
        print(f"{name:20s} ratios across {len(ratios)} reps: {np.round(ratios, 3).tolist()}")
        print(f"{'':20s} mean={mean:.3f}  95% CI=[{ci_lo:.3f}, {ci_hi:.3f}]")
        return mean, ci_lo, ci_hi

    def correctness_check(name, extract_fn):
        """Two-sample check: both branches are independent finite-replicate
        estimates of the SAME true posterior mean (if the move is exact),
        so the tolerance must combine BOTH branches' sampling uncertainty,
        not just the baseline's. The original formula here used only
        `pooled_base_mcse`, silently ignoring the move branch's own MCSE
        -- an underestimate of the true uncertainty in the difference,
        which biases the check toward OVER-flagging false violations, not
        missing real ones. Fixed to use the standard two-sample combined
        SE: sqrt(se_base^2 + se_move^2), at the same 1.96x (95%) multiplier
        used elsewhere in this script for the ratio CIs (was inconsistently
        2x/"2 MCSE" before)."""
        base_means, move_means = [], []
        for r in replicate_results:
            base = extract_fn(np.array(r["beta0_a"]), np.array(r["eta_a"]))
            move = extract_fn(np.array(r["beta0_b"]), np.array(r["eta_b"]))
            base_means.append(base.mean())
            move_means.append(move.mean())
        base_means = np.array(base_means)
        move_means = np.array(move_means)
        pooled_base_mean = base_means.mean()
        pooled_move_mean = move_means.mean()
        base_mcse = base_means.std(ddof=1) / np.sqrt(len(base_means))
        move_mcse = move_means.std(ddof=1) / np.sqrt(len(move_means))
        combined_se = np.sqrt(base_mcse ** 2 + move_mcse ** 2)
        diff = abs(pooled_move_mean - pooled_base_mean)
        tolerance = 1.96 * combined_se
        ok = diff <= tolerance
        print(f"{name}: pooled base mean={pooled_base_mean:.4f} (mcse={base_mcse:.4f}) "
              f"move mean={pooled_move_mean:.4f} (mcse={move_mcse:.4f}) "
              f"|diff|={diff:.4f} tolerance(1.96x combined SE)={tolerance:.4f} -> {'OK' if ok else 'VIOLATION'}")
        return ok, base_means.tolist(), move_means.tolist()

    print("\n=== CORRECTNESS CHECK (pooled posterior mean, move vs baseline) ===")
    raw_correctness_data = {}
    ok, base_raw, move_raw = correctness_check("Beta[0,:] mean", lambda b, e: b)
    correctness_ok = ok
    raw_correctness_data["Beta[0,:] mean"] = {"base_means": base_raw, "move_means": move_raw}
    for h in range(N_FACTORS):
        ok, base_raw, move_raw = correctness_check(f"Eta[:,{h}] mean", lambda b, e, h=h: e[:, h])
        correctness_ok &= ok
        raw_correctness_data[f"Eta[:,{h}] mean"] = {"base_means": base_raw, "move_means": move_raw}

    print("\n=== PRODUCTION-SCALE B/A ESS/sec RESULT (N=10 replicates, properly seeded) ===")
    summary = {}
    summary["Beta[0,:] mean"] = ratio_for("Beta[0,:] mean", lambda b, e: b)
    for h in range(N_FACTORS):
        summary[f"Eta[:,{h}] mean"] = ratio_for(f"Eta[:,{h}] mean", lambda b, e, h=h: e[:, h])

    print("\n=== COMPARISON TO PRIOR CHEAP-TEST RESULTS ===")
    print("Tournament result A (25/8/2, AlphaInd pinned, N=5): median ESS ratio 3.78x (smooth) / 2.02x (rough)")
    print("Spatial-range dose-response (25/8/2, AlphaInd free, N=4/point): ESS ratio 1.06x-1.84x across 5 spatial_range values")
    beta0_mean, beta0_lo, beta0_hi = summary["Beta[0,:] mean"]
    print(f"This production-scale result (60/15/3, AlphaInd free, N=10): "
          f"Beta[0,:] ESS ratio mean={beta0_mean:.3f}, 95% CI=[{beta0_lo:.3f}, {beta0_hi:.3f}]")

    print("\n=== DECISION ===")
    print(f"Correctness: {'OK -- no bias detected' if correctness_ok else 'VIOLATION -- investigate before trusting efficiency numbers'}")
    if not correctness_ok:
        print("Do not trust the efficiency numbers above until the correctness violation is resolved.")
    elif beta0_lo > 1.0:
        print("CI excludes 1.0x on the GAIN side for Beta[0,:] -- production-scale gain confirmed.")
    elif beta0_hi < 1.0:
        print("CI excludes 1.0x on the REGRESSION side -- does NOT hold up at production scale, investigate.")
    else:
        print("CI includes 1.0x for Beta[0,:] -- inconclusive at this replicate count.")

    out_raw_path = REPO_ROOT / "examples" / "intercept_sweep_fullscale_raw_correctness_data.json"
    out_raw_path.write_text(json.dumps(raw_correctness_data, indent=2))
    print(f"\nRaw per-replicate correctness data written to {out_raw_path}")


if __name__ == "__main__":
    main()
