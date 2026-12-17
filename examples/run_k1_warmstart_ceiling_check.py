"""Catalog entry K1 (docs/neural_hmsc_alternatives_exploration_2026-12-06.md):
cheap pre-registered test before building any PFN/transformer warm-start
meta-learner -- does even a PERFECT warm start (seeding at the true
converged state) measurably shorten burn-in for the exchangeable globals
(Beta)? If not, a learned APPROXIMATE warm start cannot help either,
since it can only ever do worse than perfect.

Method: one reference chain establishes the converged state (post
burn-in) and the converged distribution's own mean/SD band for
Beta[0,:]'s mean-over-species. Then run matched-seed (common random
numbers) COLD (fresh prior-based init, as production does today) vs WARM
(seeded at the converged state) chains of the same modest length, and
find the first sweep at which each chain enters and stays within the
converged band. The gap between those two sweep counts is the ceiling on
what ANY warm start (perfect or learned) could save.

Real production updaters (hmsc/updaters/*.py), eager mode, Lie-Jump and
Intercept-Sweep active every sweep (matching K1's own framing: warm-start
is layered on the unmodified, fully-accelerated sampler, not a bare
classical sweep). No production file modified.
"""

from __future__ import annotations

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

SMOKE = "--smoke" in sys.argv

N_SITES, N_SPECIES, N_FACTORS = 60, 15, 3
SEED_SIMULATE = 83300001
REFERENCE_BURNIN = 20 if SMOKE else 1000      # matches this project's standard production burn-in convention
REFERENCE_EXTRA = 10 if SMOKE else 500        # retained sweeps to characterize the converged band
N_TEST_SWEEPS = 15 if SMOKE else 400          # length of each cold/warm comparison chain
N_REPLICATES = 1 if SMOKE else 3
BASE_RNG_SEED = 8300000

_COMPILE_SCRIPT = f"""
import sys
_repo_root = {str(REPO_ROOT)!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
from pathlib import Path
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

_RUN_SCRIPT = """
import sys, json, pickle
_repo_root = {repo_root!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
import numpy as np
import tensorflow as tf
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
from hmsc.updaters.updateLieJump import updateLieJump
from hmsc.updaters.updateInterceptSweep import updateInterceptSweep

init_json_path = sys.argv[1]
mode = sys.argv[2]              # "reference", "cold", or "warm"
n_sweeps = int(sys.argv[3])
rng_seed = int(sys.argv[4])
out_path = sys.argv[5]
warm_state_path = sys.argv[6] if len(sys.argv) > 6 else None
dtype = np.float64

tf.random.set_seed(rng_seed)

(modelDims, modelData, priorHyperparams, modelHyperparams,
 rLHyperparams, initParList, nChainsTotal) = load_params(init_json_path, dtype)

if mode == "warm":
    with open(warm_state_path, "rb") as f:
        params = pickle.load(f)
else:
    params = dict(initParList[0])

params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)

beta0_series = []
for n in range(n_sweeps):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Beta"], params["Eta"] = updateBetaEta(params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    params["Eta"], params["Lambda"] = updateLieJump(params, modelDims, rLHyperparams, n, dtype=dtype)
    params["Eta"], params["Beta"] = updateInterceptSweep(params, modelData, rLHyperparams, dtype=dtype)
    params["sigma"] = updateSigma(params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)

    Beta = np.asarray(params["Beta"])
    beta0_series.append(float(np.mean(Beta[0, :])))

result = {{"beta0_series": beta0_series}}
with open(out_path, "w") as f:
    json.dump(result, f)

if mode == "reference":
    with open(warm_state_path, "wb") as f:
        pickle.dump(params, f)
"""


def _run(cmd, cwd):
    result = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    return result


def main():
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_script_path = out_dir / "compile.py"
        compile_script_path.write_text(_COMPILE_SCRIPT)
        print("compiling model...", flush=True)
        _run([sys.executable, str(compile_script_path), str(out_dir)], REPO_ROOT)
        init_json_path = (out_dir / "init_json_path.txt").read_text().strip()

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT.format(repo_root=str(REPO_ROOT)))

        print(f"generating reference chain ({REFERENCE_BURNIN}+{REFERENCE_EXTRA} sweeps) to "
              f"establish the converged state and band...", flush=True)
        ref_out = out_dir / "reference_result.json"
        converged_state_path = out_dir / "converged_state.pkl"
        t0 = time.time()
        _run([sys.executable, str(run_script_path), init_json_path, "reference",
              str(REFERENCE_BURNIN + REFERENCE_EXTRA), str(BASE_RNG_SEED),
              str(ref_out), str(converged_state_path)], REPO_ROOT)
        print(f"  reference chain done in {time.time()-t0:.1f}s", flush=True)

        import json
        with open(ref_out) as f:
            ref_series = json.load(f)["beta0_series"]
        # the converged state saved is AFTER all REFERENCE_BURNIN+REFERENCE_EXTRA sweeps;
        # characterize the band from the tail (post-burn-in) portion of the reference series.
        tail = np.array(ref_series[REFERENCE_BURNIN:])
        band_mean, band_sd = float(tail.mean()), float(tail.std(ddof=1))
        print(f"  converged band: mean={band_mean:.4f} sd={band_sd:.4f}", flush=True)

        cold_series_all, warm_series_all = [], []
        for rep in range(N_REPLICATES):
            seed = BASE_RNG_SEED + 1000 * (rep + 1)
            cold_out = out_dir / f"cold_{rep}.json"
            warm_out = out_dir / f"warm_{rep}.json"
            print(f"replicate {rep}: running cold-start chain...", flush=True)
            _run([sys.executable, str(run_script_path), init_json_path, "cold",
                  str(N_TEST_SWEEPS), str(seed), str(cold_out)], REPO_ROOT)
            print(f"replicate {rep}: running warm-start chain...", flush=True)
            _run([sys.executable, str(run_script_path), init_json_path, "warm",
                  str(N_TEST_SWEEPS), str(seed), str(warm_out), str(converged_state_path)], REPO_ROOT)
            with open(cold_out) as f:
                cold_series_all.append(json.load(f)["beta0_series"])
            with open(warm_out) as f:
                warm_series_all.append(json.load(f)["beta0_series"])

    def first_sweep_in_band(series, band_mean, band_sd, k=2.0, hold=20):
        series = np.asarray(series)
        in_band = np.abs(series - band_mean) < k * band_sd
        for i in range(len(series) - hold):
            if in_band[i:i + hold].all():
                return i
        return None

    print("\n=== first sweep entering and staying within the converged band (2 SD, hold 20) ===")
    cold_entries, warm_entries = [], []
    for rep in range(N_REPLICATES):
        c = first_sweep_in_band(cold_series_all[rep], band_mean, band_sd)
        w = first_sweep_in_band(warm_series_all[rep], band_mean, band_sd)
        cold_entries.append(c)
        warm_entries.append(w)
        print(f"  rep {rep}: cold={c}  warm={w}")

    cold_vals = [c for c in cold_entries if c is not None]
    warm_vals = [w for w in warm_entries if w is not None]
    print(f"\ncold-start: {cold_entries}  (mean of resolved: "
          f"{np.mean(cold_vals) if cold_vals else float('nan'):.1f})")
    print(f"warm-start: {warm_entries}  (mean of resolved: "
          f"{np.mean(warm_vals) if warm_vals else float('nan'):.1f})")

    if warm_vals and cold_vals:
        saved = np.mean(cold_vals) - np.mean(warm_vals)
        print(f"\nceiling: a PERFECT warm start saves ~{saved:.0f} sweeps on average "
              f"out of this project's standard {REFERENCE_BURNIN}-sweep burn-in "
              f"({100*saved/REFERENCE_BURNIN:.1f}% of it).")


if __name__ == "__main__":
    main()
