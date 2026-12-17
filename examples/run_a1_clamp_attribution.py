"""Catalog entry A1 (docs/neural_hmsc_alternatives_exploration_2026-12-06.md):
clamp-at-truth attribution of the spatial block's slow mixing -- which
candidate mechanism actually drives Omega_trace's poor ESS/sec (measured in
A3, examples/run_block_profile_a3.py: ~0.2-0.4 vs 5-15 for non-spatial
globals, at both tested scales).

Five candidate causes, one arm each, all compared against the same
unmodified baseline sweep, matched by common random numbers (same
tf.random.set_seed per replicate across arms) so arm-vs-baseline
differences are not confounded by independent randomness:

  (i)   residual GL(nf) orbit beyond Lie-Jump's reach
        -> arm "orbit_liejump": call the real, validated updateLieJump
           every sweep (this project's own mechanism for navigating this
           orbit); if Omega's ESS/sec jumps a lot, the orbit is (part of)
           the cause.
  (ii)  alpha-Eta coupling
        -> arm "alpha_clamped": AlphaInd held at the grid index nearest the
           dataset's true simulated spatial_range every sweep (updateAlpha
           is skipped), removing the discrete range jump from the chain.
  (iii) tau/Delta shrinkage funnel
        -> arm "delta_clamped": Delta forced to all-ones (tau=1 for every
           factor) every sweep after updateLambdaPriors -- this matches the
           external simulator's own true generative process, which has no
           shrinkage ladder (flat lambda_scale across factors, see
           pyhmsc/neural/simulator.py's simulate_spatial_latent_effect_dataset).
  (iv)  nf over-specification producing near-null random-walking factors
        -> arm "nf_overspecified": SAME underlying dataset (true n_factors=3)
           but the model compiled with nfMin=1/nfMax=6/nf=6 and updateNf left
           active during a longer burn-in, vs. the correctly-specified
           nfMin=nfMax=3 baseline.
  (v)   weak information from rare species
        -> arm "rare_species": a second dataset, same seed/scale/spatial_range
           as the baseline, but beta_scale raised from 0.25 to 1.2 (larger
           per-species intercept heterogeneity -> some species pushed toward
           extreme/rare prevalence), run through the identical unmodified
           sweep as the baseline.

All real production updaters (hmsc/updaters/*.py), eager mode, no
production file modified. Single representative scale (60/15/3, matching
A3's scale1), N=3 common-random-number replicates per arm -- diagnostic
triage, not a publication-grade statistical test (consistent with A1's own
scope in the catalog).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
_repo_root_str = str(REPO_ROOT)
sys.path = [p for p in sys.path if p != _repo_root_str]
sys.path.insert(0, _repo_root_str)

N_SITES, N_SPECIES, N_FACTORS = 60, 15, 3
SEED_SIMULATE = 92200001
N_BURNIN, N_RETAINED = 200, 1000
N_BURNIN_OVERSPEC = 400
N_REPLICATES = 3
BASE_RNG_SEED = 7000

_COMPILE_SCRIPT = """
import sys
_repo_root = {repo_root!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
import json
from pathlib import Path
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])
dataset = simulate_spatial_latent_effect_dataset(
    n_sites={n_sites}, n_species={n_species}, n_factors={n_factors_data},
    distribution="probit", seed={seed}, beta_scale={beta_scale},
)
model = HmscModel(
    Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
    study_design=dataset.study_design,
    random_levels={{
        "plot": {{
            "column": "plot", "type": "spatial_full",
            "coords": ["xcoord", "ycoord"], "nf": {nf_init},
            "nfMin": {nf_min}, "nfMax": {nf_max},
        }}
    }},
)
compiled = model.compile(out_dir / "compiled", chains=1)
(out_dir / "init_json_path.txt").write_text(str(compiled.init_json))
(out_dir / "spatial_range.txt").write_text(repr({spatial_range!r}))
"""

_RUN_SCRIPT = """
import sys, json, time
_repo_root = {repo_root!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from hmsc.run_gibbs_sampler import load_params
from hmsc.updaters.updateZ import updateZ
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateBetaEta import updateBetaEta
from hmsc.updaters.updateGammaV import updateGammaV
from hmsc.updaters.updateRhoInd import updateRhoInd
from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
from hmsc.updaters.updateEta import updateEta
from hmsc.updaters.updateAlpha import updateAlpha
from hmsc.updaters.updateSigma import updateSigma
from hmsc.updaters.updateNf import updateNf
from hmsc.updaters.updateLieJump import updateLieJump

init_json_path = sys.argv[1]
out_json_path = sys.argv[2]
n_burnin = int(sys.argv[3])
n_retained = int(sys.argv[4])
arm = sys.argv[5]
rng_seed = int(sys.argv[6])
true_spatial_range = float(sys.argv[7]) if len(sys.argv) > 7 else None
dtype = np.float64

tf.random.set_seed(rng_seed)

(modelDims, modelData, priorHyperparams, modelHyperparams,
 rLHyperparams, initParList, nChainsTotal) = load_params(init_json_path, dtype)
params = dict(initParList[0])

true_alpha_index = None
if arm == "alpha_clamped":
    alphapw = np.asarray(rLHyperparams[0]["alphapw"])
    true_alpha_index = int(np.argmin(np.abs(alphapw[:, 0] - true_spatial_range)))

params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)

omega_series = []
total_sweeps = n_burnin + n_retained
nf_trace = []
t0 = time.perf_counter()
for n in range(total_sweeps):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Beta"], params["Eta"] = updateBetaEta(params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)

    if arm == "delta_clamped":
        params["Delta"] = [tf.ones_like(d) for d in params["Delta"]]

    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)

    if arm == "alpha_clamped":
        params["AlphaInd"] = [tf.fill(tf.shape(a), tf.constant(true_alpha_index, a.dtype)) for a in params["AlphaInd"]]

    if arm == "orbit_liejump":
        params["Eta"], params["Lambda"] = updateLieJump(params, modelDims, rLHyperparams, n, dtype=dtype)

    params["sigma"] = updateSigma(params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)

    if n < n_burnin:
        params["Lambda"], params["Psi"], params["Delta"], params["Eta"], params["AlphaInd"] = updateNf(
            params, rLHyperparams, n, dtype)
    else:
        Lambda0 = np.asarray(params["Lambda"][0])
        omega_series.append(float(np.sum(Lambda0 ** 2)))
        nf_trace.append(int(Lambda0.shape[0]))

wall = time.perf_counter() - t0

def ess(x):
    x = np.asarray(x)
    if len(x) < 10 or np.std(x) == 0:
        return float("nan")
    return float(tfp.mcmc.effective_sample_size(tf.constant(x)).numpy())

out = {{
    "arm": arm, "rng_seed": rng_seed, "wall": wall,
    "omega_ess": ess(omega_series), "n_retained": len(omega_series),
    "nf_final": nf_trace[-1] if nf_trace else None,
    "nf_min_seen": min(nf_trace) if nf_trace else None,
    "nf_max_seen": max(nf_trace) if nf_trace else None,
    "true_alpha_index": true_alpha_index,
}}
with open(out_json_path, "w") as f:
    json.dump(out, f, indent=2)
"""


def _run(cmd, cwd):
    result = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout, end="")
    return result


def compile_dataset(out_dir, n_factors_data, nf_init, nf_min, nf_max, beta_scale, spatial_range, tag):
    compile_script_path = out_dir / f"compile_{tag}.py"
    compile_script_path.write_text(_COMPILE_SCRIPT.format(
        repo_root=str(REPO_ROOT), n_sites=N_SITES, n_species=N_SPECIES,
        n_factors_data=n_factors_data, seed=SEED_SIMULATE, beta_scale=beta_scale,
        nf_init=nf_init, nf_min=nf_min, nf_max=nf_max, spatial_range=spatial_range,
    ))
    sub_dir = out_dir / tag
    sub_dir.mkdir(exist_ok=True)
    print(f"[compile:{tag}] beta_scale={beta_scale} nf=({nf_init},{nf_min},{nf_max})...", flush=True)
    _run([sys.executable, str(compile_script_path), str(sub_dir)], REPO_ROOT)
    init_json_path = (sub_dir / "init_json_path.txt").read_text().strip()
    return init_json_path


def run_arm(out_dir, init_json_path, arm, n_burnin, n_retained, rep, true_spatial_range=None):
    run_script_path = out_dir / f"run_{arm}_{rep}.py"
    run_script_path.write_text(_RUN_SCRIPT.format(repo_root=str(REPO_ROOT)))
    out_json_path = out_dir / f"result_{arm}_{rep}.json"
    rng_seed = BASE_RNG_SEED + rep
    cmd = [sys.executable, str(run_script_path), init_json_path, str(out_json_path),
           str(n_burnin), str(n_retained), arm, str(rng_seed)]
    if true_spatial_range is not None:
        cmd.append(str(true_spatial_range))
    t0 = time.time()
    _run(cmd, REPO_ROOT)
    with open(out_json_path) as f:
        result = json.load(f)
    print(f"  [{arm} rep{rep}] omega_ess={result['omega_ess']:.2f} wall={result['wall']:.1f}s "
          f"(subprocess total {time.time()-t0:.1f}s)", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    n_burnin = 10 if args.smoke else N_BURNIN
    n_retained = 15 if args.smoke else N_RETAINED
    n_burnin_overspec = 15 if args.smoke else N_BURNIN_OVERSPEC
    n_reps = 1 if args.smoke else N_REPLICATES

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)

        init_json_D = compile_dataset(out_dir, N_FACTORS, N_FACTORS, N_FACTORS, N_FACTORS,
                                       beta_scale=0.25, spatial_range=0.25, tag="D_nf3")
        init_json_D_overspec = compile_dataset(out_dir, N_FACTORS, 6, 1, 6,
                                                beta_scale=0.25, spatial_range=0.25, tag="D_overspec")
        init_json_Dp = compile_dataset(out_dir, N_FACTORS, N_FACTORS, N_FACTORS, N_FACTORS,
                                        beta_scale=1.2, spatial_range=0.25, tag="Dp_rare")

        all_results = {}
        for arm in ["baseline", "orbit_liejump", "alpha_clamped", "delta_clamped"]:
            all_results[arm] = []
            for rep in range(n_reps):
                r = run_arm(out_dir, init_json_D, arm, n_burnin, n_retained, rep, true_spatial_range=0.25)
                all_results[arm].append(r)

        all_results["nf_overspecified"] = []
        for rep in range(n_reps):
            r = run_arm(out_dir, init_json_D_overspec, "baseline", n_burnin_overspec, n_retained, rep)
            all_results["nf_overspecified"].append(r)

        all_results["rare_species"] = []
        for rep in range(n_reps):
            r = run_arm(out_dir, init_json_Dp, "baseline", n_burnin, n_retained, rep)
            all_results["rare_species"].append(r)

    print("\n=== A1 clamp-attribution summary (Omega ESS, mean +/- across reps) ===")
    baseline_ess = np.array([r["omega_ess"] for r in all_results["baseline"]])
    print(f"  baseline            {baseline_ess.round(2).tolist()}  mean={baseline_ess.mean():.2f}")
    for arm in ["orbit_liejump", "alpha_clamped", "delta_clamped", "nf_overspecified", "rare_species"]:
        ess_vals = np.array([r["omega_ess"] for r in all_results[arm]])
        ratio = ess_vals.mean() / baseline_ess.mean() if baseline_ess.mean() > 0 else float("nan")
        extra = ""
        if arm == "nf_overspecified":
            nf_finals = [r["nf_final"] for r in all_results[arm]]
            extra = f"  nf_final={nf_finals}"
        print(f"  {arm:18s}{ess_vals.round(2).tolist()}  mean={ess_vals.mean():.2f}  "
              f"ratio_vs_baseline={ratio:.2f}{extra}")

    with open(REPO_ROOT / "examples" / "a1_clamp_attribution_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nwrote examples/a1_clamp_attribution_results.json")


if __name__ == "__main__":
    main()
