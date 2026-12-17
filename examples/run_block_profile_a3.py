"""Catalog entry A3 (docs/neural_hmsc_alternatives_exploration_2026-12-06.md):
per-block wall-clock share and per-block ESS of a representative sweep,
run locally (LUMI is down for maintenance -- this entry explicitly does not
need it, see the chat discussion: it asks for relative block shares, not
production-scale absolute throughput).

Pure diagnostic / measurement, not an efficiency comparison: there is no
"move" being tested here, just the unmodified classical sweep, called
block-by-block in eager mode via the real production updater functions
(hmsc/updaters/*.py), in the same order hmsc/gibbs_sampler.py's
sampling_routine calls them. No production file is modified.

Two-subprocess discipline (compile, then sample) per this project's
standing macOS/ARM64 hang-risk lesson. Two local scales are run so block
shares can be checked for a trend rather than trusted from one scale alone
(docs/neural_hmsc_alternatives_exploration_2026-12-06.md section 6, item 0).

AC power + caffeinate -s should be active for the real (non-smoke) runs.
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

SEED_SIMULATE = 92200001

_COMPILE_SCRIPT = """
import sys
_repo_root = {repo_root!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
from pathlib import Path
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])
dataset = simulate_spatial_latent_effect_dataset(
    n_sites={n_sites}, n_species={n_species}, n_factors={n_factors},
    distribution="probit", seed={seed},
)
model = HmscModel(
    Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
    study_design=dataset.study_design,
    random_levels={{
        "plot": {{
            "column": "plot", "type": "spatial_full",
            "coords": ["xcoord", "ycoord"], "nf": {n_factors},
            "nfMin": {n_factors}, "nfMax": {n_factors},
        }}
    }},
)
compiled = model.compile(out_dir / "compiled", chains=1)
(out_dir / "init_json_path.txt").write_text(str(compiled.init_json))
"""

_PROFILE_SCRIPT = """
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

init_json_path = sys.argv[1]
out_json_path = sys.argv[2]
n_burnin = int(sys.argv[3])
n_retained = int(sys.argv[4])
dtype = np.float64

(modelDims, modelData, priorHyperparams, modelHyperparams,
 rLHyperparams, initParList, nChainsTotal) = load_params(init_json_path, dtype)
params = dict(initParList[0])

ncRRR = int(modelDims["ncRRR"])
ncsel = int(modelDims["ncsel"])
assert ncRRR == 0 and ncsel == 0, "profiling harness assumes the plain block set (no RRR/BetaSel)"

block_names = ["z", "betaLambda", "betaEta", "gammaV", "rhoInd",
               "lambdaPriors", "eta", "alpha", "sigma", "nf"]
burnin_time = {{k: 0.0 for k in block_names}}
retained_time = {{k: 0.0 for k in block_names}}

series = {{"beta0_mean": [], "gamma00": [], "iv00": [], "omega_trace": [], "tau_last": []}}
nf = modelDims["nr"] and len(np.asarray(params["Delta"][0]))
eta_series = [[] for _ in range(int(np.asarray(params["Delta"][0]).shape[0]))]

def timed(name, store, fn, *a, **kw):
    t0 = time.perf_counter()
    result = fn(*a, **kw)
    store[name] += time.perf_counter() - t0
    return result

wall0 = time.perf_counter()
params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)

total_sweeps = n_burnin + n_retained
for n in range(total_sweeps):
    store = burnin_time if n < n_burnin else retained_time

    params["Z"], params["iD"], params["poisson_omega"] = timed(
        "z", store, updateZ, params, modelData, rLHyperparams, dtype=dtype)

    params["Beta"], params["Lambda"] = timed(
        "betaLambda", store, updateBetaLambda, params, modelData, priorHyperparams, rLHyperparams, dtype)

    params["Beta"], params["Eta"] = timed(
        "betaEta", store, updateBetaEta, params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)

    params["Gamma"], params["iV"] = timed(
        "gammaV", store, updateGammaV, params, modelData, priorHyperparams, dtype)

    params["rhoInd"] = timed(
        "rhoInd", store, updateRhoInd, params, modelData, priorHyperparams, dtype)

    params["Psi"], params["Delta"] = timed(
        "lambdaPriors", store, updateLambdaPriors, params, rLHyperparams, dtype)

    params["Eta"] = timed(
        "eta", store, updateEta, params, modelDims, modelData, rLHyperparams, dtype)

    params["AlphaInd"] = timed(
        "alpha", store, updateAlpha, params, rLHyperparams, dtype)

    params["sigma"] = timed(
        "sigma", store, updateSigma, params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)

    if n < n_burnin:
        params["Lambda"], params["Psi"], params["Delta"], params["Eta"], params["AlphaInd"] = timed(
            "nf", store, updateNf, params, rLHyperparams, n, dtype)
    else:
        Beta = np.asarray(params["Beta"])
        Gamma = np.asarray(params["Gamma"])
        iV = np.asarray(params["iV"])
        Lambda0 = np.asarray(params["Lambda"][0])
        Delta0 = np.asarray(params["Delta"][0])
        Eta0 = np.asarray(params["Eta"][0])
        series["beta0_mean"].append(float(np.mean(Beta[0, :])))
        series["gamma00"].append(float(Gamma[0, 0]))
        series["iv00"].append(float(iV[0, 0]))
        series["omega_trace"].append(float(np.sum(Lambda0 ** 2)))
        tau = np.cumprod(Delta0, axis=0)
        series["tau_last"].append(float(tau[-1, 0]))
        for h in range(Eta0.shape[1]):
            eta_series[h].append(float(np.mean(Eta0[:, h])))

total_wall = time.perf_counter() - wall0

def ess(x):
    x = np.asarray(x)
    if len(x) < 10 or np.std(x) == 0:
        return float("nan")
    return float(tfp.mcmc.effective_sample_size(tf.constant(x)).numpy())

retained_wall = sum(retained_time.values())
ess_results = {{k: ess(v) for k, v in series.items()}}
for h, s in enumerate(eta_series):
    ess_results[f"eta_mean_h{{h}}"] = ess(s)

out = {{
    "n_burnin": n_burnin, "n_retained": n_retained,
    "burnin_block_time": burnin_time, "retained_block_time": retained_time,
    "total_wall": total_wall, "retained_wall": retained_wall,
    "ess": ess_results,
    "ess_per_sec": {{k: (v / retained_wall if retained_wall > 0 else float("nan")) for k, v in ess_results.items()}},
}}
with open(out_json_path, "w") as f:
    json.dump(out, f, indent=2)
print("wrote", out_json_path)
"""


def _run(cmd, cwd):
    result = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    return result


def profile_one_scale(n_sites, n_species, n_factors, n_burnin, n_retained, tag):
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_script_path = out_dir / "compile.py"
        compile_script_path.write_text(_COMPILE_SCRIPT.format(
            repo_root=str(REPO_ROOT), n_sites=n_sites, n_species=n_species,
            n_factors=n_factors, seed=SEED_SIMULATE,
        ))
        print(f"[{tag}] compiling (n_sites={n_sites}, n_species={n_species}, n_factors={n_factors})...", flush=True)
        _run([sys.executable, str(compile_script_path), str(out_dir)], REPO_ROOT)
        init_json_path = (out_dir / "init_json_path.txt").read_text().strip()

        profile_script_path = out_dir / "profile.py"
        profile_script_path.write_text(_PROFILE_SCRIPT.format(repo_root=str(REPO_ROOT)))
        out_json_path = out_dir / "profile_result.json"
        print(f"[{tag}] profiling {n_burnin}+{n_retained} sweeps (eager, real updaters)...", flush=True)
        t0 = time.time()
        _run([sys.executable, str(profile_script_path), init_json_path,
              str(out_json_path), str(n_burnin), str(n_retained)], REPO_ROOT)
        print(f"[{tag}] done in {time.time() - t0:.1f}s wall (subprocess overhead included)", flush=True)
        with open(out_json_path) as f:
            return json.load(f)


def summarize(tag, result):
    print(f"\n=== {tag}: block wall-clock share (retained phase, {result['n_retained']} sweeps, "
          f"{result['retained_wall']:.1f}s total) ===")
    items = sorted(result["retained_block_time"].items(), key=lambda kv: -kv[1])
    for name, t in items:
        pct = 100.0 * t / result["retained_wall"] if result["retained_wall"] > 0 else float("nan")
        print(f"  {name:14s} {t:8.3f}s  {pct:5.1f}%")

    print(f"\n=== {tag}: block wall-clock share (burn-in phase, {result['n_burnin']} sweeps) ===")
    burnin_total = sum(result["burnin_block_time"].values())
    items = sorted(result["burnin_block_time"].items(), key=lambda kv: -kv[1])
    for name, t in items:
        pct = 100.0 * t / burnin_total if burnin_total > 0 else float("nan")
        print(f"  {name:14s} {t:8.3f}s  {pct:5.1f}%")

    print(f"\n=== {tag}: per-quantity ESS and ESS/sec (retained phase) ===")
    for name, e in result["ess"].items():
        eps = result["ess_per_sec"][name]
        print(f"  {name:14s} ESS={e:8.1f}  ESS/sec={eps:8.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="tiny config to validate the pipeline runs end to end")
    args = parser.parse_args()

    if args.smoke:
        scales = [dict(n_sites=20, n_species=6, n_factors=2, n_burnin=5, n_retained=10, tag="smoke")]
    else:
        scales = [
            dict(n_sites=60, n_species=15, n_factors=3, n_burnin=200, n_retained=1000, tag="scale1 (60/15/3)"),
            dict(n_sites=150, n_species=30, n_factors=4, n_burnin=150, n_retained=500, tag="scale2 (150/30/4)"),
        ]

    results = {}
    for cfg in scales:
        tag = cfg.pop("tag")
        results[tag] = profile_one_scale(**cfg, tag=tag)

    for tag, result in results.items():
        summarize(tag, result)

    with open(REPO_ROOT / "examples" / "block_profile_a3_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote examples/block_profile_a3_results.json")


if __name__ == "__main__":
    main()
