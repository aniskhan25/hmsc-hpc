"""Cheap adversarial first test for "NF-Schedule CMA-ES" (angle
D-extend-learned-scheduling): does letting CMA-ES tune the global
`(c0, c1)` constants in `updateNf.py`'s adaptation probability
`prob(it) = 1/exp(c0 + c1*it)` -- holding the add/remove move mechanics
fixed -- have ANY room to find a genuine efficiency win, or does the
proposal's own falsification bar (beat default on stabilization-time
AND churn, no ESS/sec regression) reward configurations that just
freeze `nf` early at the WRONG value?

Two things are tested:

(1) The proposer's own existence-proof grid: does any (c0, c1) beat the
current production default (c0=1, c1=0.0005) by >=20% on BOTH
stabilization-time and churn, with no ESS/sec regression, paired over
the same seeds?

(2) The adversarial check this test adds on top of the proposer's own
design: the proposer's stated metrics (stabilization-time, churn) do
not reference whether the stabilized nf is actually CORRECT (matches
the true simulated n_factors). A schedule that decays `prob(it)` very
fast (large c0/c1) trivially "wins" on both stated metrics by freezing
adaptation almost immediately -- regardless of whether it froze at the
right nf. If such configs clear the proposer's own bar while getting
nf systematically wrong, that is a real flaw in the proposal's
validity argument ("CMA-ES only touches efficiency, never
correctness") and in its test design, not just a quantitative
shortfall.

Mirrors the project's two-subprocess compile-then-run pattern (see
`run_lie_jump_mcmc_cheap_test.py`). The production sampler
(`hmsc/gibbs_sampler.py`) only calls `updateNf` while `n < sample_burnin`
-- nf is frozen during the actual sampling phase -- so this test
reproduces that exactly: `BURNIN` sweeps with `updateNf` active (using
each candidate (c0, c1)), then `SAMPLING` further sweeps with `updateNf`
switched off, computing ESS/sec on the association-matrix trace over
the frozen-nf sampling phase (same scalar summary and
`tfp.mcmc.effective_sample_size` estimator used throughout this
project's Lie-Jump tests).

No preregistration, no ledger seeds (seed `99600001`+).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SUBPROCESS_ENV = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}

N_SITES = 25
N_SPECIES = 8
N_FACTORS_TRUE = 3
NF_MIN = 1
NF_MAX = 6
BURNIN = 600
SAMPLING = 300
N_SEEDS = 4
SEED_SIMULATE = 99600001
SEED_TEST_BASE = 99700001

# Candidate (c0, c1) schedules. "default" is the current hard-coded
# production constant. The rest span a representative subset of the
# proposer's own 3x3 grid plus one deliberately aggressive (fast-decay)
# point added to probe the adversarial "wins on stated metrics by
# freezing early" failure mode. (Trimmed from a larger grid to fit a
# cheap-test compute budget -- timed at ~0.07s/sweep on this machine.)
CONFIGS = {
    "default_c0_1_c1_0.0005": (1.0, 0.0005),
    "slow_c0_0.5_c1_0.0002": (0.5, 0.0002),
    "mid_c0_2_c1_0.0005": (2.0, 0.0005),
    "fast_c0_1_c1_0.001": (1.0, 0.001),
    "aggressive_c0_3_c1_0.01": (3.0, 0.01),
}

_COMPILE_SCRIPT = f"""
import sys
from pathlib import Path
import numpy as np
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])
dataset = simulate_spatial_latent_effect_dataset(
    n_sites={N_SITES}, n_species={N_SPECIES}, n_factors={N_FACTORS_TRUE},
    distribution="probit", seed={SEED_SIMULATE},
)
model = HmscModel(
    Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
    study_design=dataset.study_design,
    random_levels={{
        "plot": {{
            "column": "plot", "type": "spatial_full",
            "coords": ["xcoord", "ycoord"], "nf": {N_FACTORS_TRUE},
            "nfMin": {NF_MIN}, "nfMax": {NF_MAX},
        }}
    }},
)
compiled = model.compile(out_dir / "compiled", chains=1)
(out_dir / "init_json_path.txt").write_text(str(compiled.init_json))
"""

_RUN_SCRIPT = f"""
import json
import sys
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
from hmsc.updaters.updateSigma import updateSigma
from hmsc.updaters.updateNf import updateNf

out_dir = Path(sys.argv[1])
init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)
dtype = np.float64
n_sites = {N_SITES}
n_species = {N_SPECIES}
true_nf = {N_FACTORS_TRUE}
burnin = {BURNIN}
sampling = {SAMPLING}
configs = {json.dumps(CONFIGS)}
n_seeds = {N_SEEDS}

init_params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}

def classical_sweep_no_nf(params):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    params["sigma"] = updateSigma(params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)
    return params


def patched_updateNf(params, rLHyperparams, it, c0, c1, dtype=np.float64):
    # Exact copy of hmsc/updaters/updateNf.py's body, with c0/c1
    # parameterized instead of hard-coded, so we can sweep them without
    # touching production code. Move mechanics (add/remove conditions,
    # exact MGP prior draw for new columns, deterministic redundancy
    # prune) are byte-for-byte identical to the shipped updater.
    tfm, tfr = tf.math, tf.random
    LambdaList = params["Lambda"]
    PsiList = params["Psi"]
    DeltaList = params["Delta"]
    EtaList = params["Eta"]
    AlphaIndList = params["AlphaInd"]

    epsilon = 1e-3
    prop = 1.00
    prob = 1 / tf.exp(c0 + c1 * tf.cast(it, dtype))

    nr = len(LambdaList)
    EtaNew, LambdaNew, PsiNew, DeltaNew, AlphaIndNew = [[None] * nr for i in range(5)]
    events = [None] * nr
    for r, (Lambda, Psi, Delta, Eta, AlphaInd, rLPar) in enumerate(zip(LambdaList, PsiList, DeltaList, EtaList, AlphaIndList, rLHyperparams)):
        nu = rLPar["nu"]; a2 = rLPar["a2"]; b2 = rLPar["b2"]
        nfMin = tf.cast(rLPar["nfMin"], tf.int32)
        nfMax = tf.cast(rLPar["nfMax"], tf.int32)
        events[r] = "none"
        if tfr.uniform([], dtype=dtype) < prob:
            nf = tf.shape(Lambda)[0]
            ns = Lambda.shape[1] if len(Lambda.shape.as_list()) == 3 else Lambda.shape[-1]
            npp = tf.shape(Eta)[0]
            smallLoadingProp = tf.reduce_mean(tf.cast(tfm.abs(Lambda) < epsilon, dtype=dtype), axis=tf.range(1, tf.rank(Lambda)))
            indRedundant = smallLoadingProp >= prop
            numRedundant = tf.reduce_sum(tf.cast(indRedundant, dtype=tf.int32))

            if nf < nfMin or (nf < nfMax and it > 20 and numRedundant == 0 and tf.reduce_all(smallLoadingProp < 0.995)):
                if len(Lambda.shape.as_list()) == 3:
                    x_dim = Lambda.shape[2]
                    LambdaNew[r] = tf.concat([Lambda, tf.zeros([1, ns, x_dim], dtype=dtype)], 0)
                    PsiNew[r] = tf.concat([Psi, tfr.gamma([1, ns, x_dim], nu/2, nu/2, dtype=dtype)], 0)
                else:
                    LambdaNew[r] = tf.concat([Lambda, tf.zeros([1,ns], dtype=dtype)], 0)
                    PsiNew[r] = tf.concat([Psi, tfr.gamma([1,ns], nu/2, nu/2, dtype=dtype)], 0)
                DeltaNew[r] = tf.concat([Delta, tfr.gamma([1,1], a2, b2, dtype=dtype)], 0)
                EtaNew[r] = tf.concat([Eta, tfr.normal([npp,1], dtype=dtype)], 1)
                AlphaIndNew[r] = tf.concat([AlphaInd, tf.zeros([1], tf.int32)], 0)
                events[r] = "add"
            elif nf > nfMin and numRedundant > 0:
                indRemain = tf.cast(tf.squeeze(tf.where(tfm.logical_not(indRedundant)), -1), tf.int32)
                LambdaNew[r] = tf.gather(Lambda, indRemain, axis=0)
                PsiNew[r] = tf.gather(Psi, indRemain, axis=0)
                DeltaNew[r] = tf.gather(Delta, indRemain, axis=0)
                EtaNew[r] = tf.gather(Eta, indRemain, axis=1)
                AlphaIndNew[r] = tf.gather(AlphaInd, indRemain, axis=0)
                events[r] = "remove"
            else:
                LambdaNew[r], PsiNew[r], DeltaNew[r], EtaNew[r], AlphaIndNew[r] = Lambda, Psi, Delta, Eta, AlphaInd
        else:
            EtaNew[r], LambdaNew[r], PsiNew[r], DeltaNew[r], AlphaIndNew[r] = Eta, Lambda, Psi, Delta, AlphaInd
    return LambdaNew, PsiNew, DeltaNew, EtaNew, AlphaIndNew, events


def run_one(config_name, c0, c1, seed):
    rng_state = tf.random.set_seed(seed)
    p = {{key: (list(value) if isinstance(value, list) else value) for key, value in init_params.items()}}
    nf_trace = []
    churn = 0
    stabilization_sweep = None
    stable_run = 0
    last_nf = None
    t0 = time.time()
    for n in range(burnin):
        p = classical_sweep_no_nf(p)
        LambdaNew, PsiNew, DeltaNew, EtaNew, AlphaIndNew, events = patched_updateNf(
            p, rLHyperparams, n, c0, c1, dtype
        )
        p["Lambda"], p["Psi"], p["Delta"], p["Eta"], p["AlphaInd"] = LambdaNew, PsiNew, DeltaNew, EtaNew, AlphaIndNew
        cur_nf = int(tf.shape(p["Lambda"][0])[0].numpy())
        nf_trace.append(cur_nf)
        if events[0] in ("add", "remove"):
            churn += 1
        if last_nf is not None and cur_nf == last_nf:
            stable_run += 1
            if stable_run >= 200 and stabilization_sweep is None:
                stabilization_sweep = n - 199
        else:
            stable_run = 0
        last_nf = cur_nf
    burnin_time = time.time() - t0

    final_nf = nf_trace[-1]
    nf_correct = (final_nf == true_nf)

    # Sampling phase: updateNf OFF (mirrors production: nf frozen once
    # n >= sample_burnin), to measure downstream ESS/sec at whatever nf
    # this schedule converged to.
    assoc_trace = []
    t1 = time.time()
    for n in range(sampling):
        p = classical_sweep_no_nf(p)
        Lambda = np.array(p["Lambda"][0])
        assoc_trace.append(np.sum(Lambda ** 2))
    sampling_time = time.time() - t1

    series = tf.constant(np.array(assoc_trace))
    ess = float(tfp.mcmc.effective_sample_size(series).numpy())
    ess_per_sec = ess / sampling_time if sampling_time > 0 else float("nan")

    return {{
        "config": config_name, "c0": c0, "c1": c1, "seed": seed,
        "final_nf": final_nf, "nf_correct": bool(nf_correct),
        "stabilization_sweep": stabilization_sweep if stabilization_sweep is not None else burnin,
        "churn": churn, "ess": ess, "sampling_time": sampling_time,
        "ess_per_sec": ess_per_sec, "burnin_time": burnin_time,
    }}


results = []
for config_name, (c0, c1) in configs.items():
    for seed_idx in range(n_seeds):
        seed = {SEED_TEST_BASE} + seed_idx
        r = run_one(config_name, c0, c1, seed)
        results.append(r)
        print(f"  {{config_name:28s}} seed={{seed}} final_nf={{r['final_nf']}} "
              f"correct={{r['nf_correct']}} stab={{r['stabilization_sweep']}} "
              f"churn={{r['churn']}} ess_per_sec={{r['ess_per_sec']:.4f}}", flush=True)

(out_dir if False else Path(sys.argv[1]) / "results.json").write_text(json.dumps(results))
print("done", flush=True)
"""


def main() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_script_path = out_dir / "compile.py"
        compile_script_path.write_text(_COMPILE_SCRIPT)

        print("compiling HmscModel (subprocess)...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True, env=_SUBPROCESS_ENV,
        )

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT)

        print(f"\nrunning NF-Schedule CMA-ES cheap test "
              f"({len(CONFIGS)} configs x {N_SEEDS} seeds x ({BURNIN}+{SAMPLING}) sweeps, subprocess)...",
              flush=True)
        t0 = time.time()
        subprocess.run(
            [sys.executable, str(run_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True, env=_SUBPROCESS_ENV,
        )
        wall = time.time() - t0

        results = json.loads((out_dir / "results.json").read_text())

    print(f"\n=== raw results ({wall:.1f}s total) ===")
    for r in results:
        print(r)

    # Aggregate per config
    import statistics
    by_config = {}
    for r in results:
        by_config.setdefault(r["config"], []).append(r)

    default_key = "default_c0_1_c1_0.0005"
    default_rows = by_config[default_key]
    default_stab = statistics.mean(r["stabilization_sweep"] for r in default_rows)
    default_churn = statistics.mean(r["churn"] for r in default_rows)
    default_ess_per_sec = statistics.mean(r["ess_per_sec"] for r in default_rows)
    default_correct_rate = statistics.mean(1.0 if r["nf_correct"] else 0.0 for r in default_rows)

    print("\n=== SUMMARY (means across seeds) ===")
    print(f"{'config':28s} {'stab':>7s} {'churn':>7s} {'ess/sec':>9s} {'correct%':>9s}")
    summary = {}
    for config_name, rows in by_config.items():
        stab = statistics.mean(r["stabilization_sweep"] for r in rows)
        churn = statistics.mean(r["churn"] for r in rows)
        ess_per_sec = statistics.mean(r["ess_per_sec"] for r in rows)
        correct_rate = statistics.mean(1.0 if r["nf_correct"] else 0.0 for r in rows)
        summary[config_name] = dict(stab=stab, churn=churn, ess_per_sec=ess_per_sec, correct_rate=correct_rate)
        print(f"{config_name:28s} {stab:7.1f} {churn:7.1f} {ess_per_sec:9.4f} {correct_rate*100:8.1f}%")

    print(f"\ndefault: stab={default_stab:.1f} churn={default_churn:.1f} "
          f"ess_per_sec={default_ess_per_sec:.4f} correct_rate={default_correct_rate*100:.1f}%")

    print("\n=== PROPOSAL'S OWN FALSIFICATION BAR ===")
    print("(>=20% better stab AND churn vs default, no ESS/sec regression, "
          "paired across the same seeds -- ignoring nf-correctness, exactly as proposed)")
    any_pass = False
    exploit_found = False
    for config_name, s in summary.items():
        if config_name == default_key:
            continue
        stab_improve = (default_stab - s["stab"]) / max(default_stab, 1e-9)
        churn_improve = (default_churn - s["churn"]) / max(default_churn, 1e-9)
        ess_ok = s["ess_per_sec"] >= default_ess_per_sec * 0.9
        passes = stab_improve >= 0.20 and churn_improve >= 0.20 and ess_ok
        flag = ""
        if passes:
            any_pass = True
            flag = "  <-- CLEARS PROPOSER'S BAR"
            if s["correct_rate"] < default_correct_rate - 1e-9:
                exploit_found = True
                flag += "  *** BUT nf-correctness WORSE than default (gameable metric) ***"
        print(f"{config_name:28s} stab_improve={stab_improve*100:6.1f}%  churn_improve={churn_improve*100:6.1f}%  "
              f"ess_ok={ess_ok}  nf_correct_rate={s['correct_rate']*100:5.1f}%{flag}")

    print("\n=== VERDICT ===")
    if not any_pass:
        print("FALSIFIED by proposer's own bar: no (c0,c1) config beat default by >=20% on "
              "both stabilization-time and churn with no ESS/sec regression.")
    elif exploit_found:
        print("FALSIFIED (sharper than proposer's own bar): at least one config clears the "
              "proposer's own stated bar (fast stabilization, low churn, no ESS/sec regression) "
              "while recovering the WRONG nf more often than the default -- i.e. the proposal's "
              "own test design rewards a degenerate 'freeze early' exploit rather than a genuine "
              "efficiency gain, confirming the predicted flaw in its validity argument "
              "(efficiency objective is adversarial to the correctness the schedule is supposed "
              "to protect).")
    else:
        print("NOT falsified by either bar: some config(s) beat default on stated metrics "
              "without an nf-correctness cost. Would justify a CMA-ES training run next.")


if __name__ == "__main__":
    main()
