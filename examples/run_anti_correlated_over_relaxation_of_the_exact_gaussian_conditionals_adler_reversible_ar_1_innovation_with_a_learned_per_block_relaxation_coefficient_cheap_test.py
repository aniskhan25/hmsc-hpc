"""Cheap first test for "Anti-Correlated Over-Relaxation of the exact Gaussian
conditionals (Adler-reversible AR(1) innovation) with a learned per-block
relaxation coefficient".

Mechanism: wherever the code draws x' ~ N(mu, Cov) via a Cholesky factor of
the precision (updateEta's modelSpatialFull, updateBetaLambda's C-is-None
branch), replace the independent draw with

    x' = mu + orAlpha*(x - mu) + sqrt(1-orAlpha^2) * L^{-T} z

which is exactly reversible w.r.t. N(mu, Cov) for any fixed orAlpha in
(-1, 1) -- classical Adler/SOR over-relaxation (Adler 1981; Barone & Frigessi
1990; Neal 1998). orAlpha = 0 recovers today's code bit-for-bit.

INSPECTION VERDICT (recorded before any code was run): this does NOT reduce
to a closed ledger entry and has no inspectable flaw in its exactness claim.
It is mechanically distinct from the three "local/smooth correction"
entries (exact-gradient HMC, closed-form mass-matrix preconditioning,
Stein/ZV control functionals) because it leaves every one-step conditional
law unchanged and instead modifies the chain's autocovariance operator --
a different mathematical object. It needs no MH ratio (acceptance is
identically 1), no Jacobian, no new parameterization/augmentation/group
action, so it does not match Lie-Jump, Intercept-Sweep, Haar PX-DA,
Whitened Spatial-Range Jump, Gamma-Beta ASIS, or MGP Factor-Slot
Transposition either. The reversibility claim was independently re-derived
here (see the two-line detailed-balance argument in the proposal) and
confirmed correct: for y = x-mu, y' = x'-mu, S = Cov,
pi(x)K_alpha(x,x') is proportional to
exp{-1/2[y'S^{-1}y + y''S^{-1}y' - 2*alpha*y''S^{-1}y]/(1-alpha^2)}, which
is manifestly symmetric under (y,y') swap -- so it IS exactly reversible,
for any fixed alpha. No flaw found by inspection; proceeding to the
empirical test.

PRODUCTION-CODE EDIT (default-inert, minimal): added an `orAlpha=0.0` kwarg
to `modelSpatialFull` (and threaded through `updateEta`) in
hmsc/updaters/updateEta.py, and to `updateBetaLambda` (C is None branch
only) in hmsc/updaters/updateBetaLambda.py. At orAlpha=0.0 the code takes
the exact original branch (`if orAlpha == 0.0: <original line>`), so Gate
0a (bit-identity) is syntactically guaranteed, not just numerically
expected -- verified explicitly below anyway.

**Deviations from the proposer's own pre-registered design, for cheap-test
effort/time budget** (explicitly noted, per this project's convention):
  - N_REPLICATES: 8 -> 4.
  - BURNIN/RECORDED_SWEEPS: 200+1500 -> 100+400 (same cut ratio Intercept-
    Sweep's own cheap test used relative to its full design).
  - Gate 0b ensemble size: 20,000 -> 2,000 independent production
    updateEta draws (the ensemble is still generated entirely by the
    UNMODIFIED updateEta, i.e. an independent code path from the kernel
    under test, matching the proposal's own anti-"shared-bug" design;
    only the sample size is cut for wall-clock budget).
  - k (over-relaxed pushes in Gate 0b): 5, as specified.
  - Gate 5 (cost sanity) is reported but, per the proposal's own design,
    never gates the verdict.
  - Everything else (4 arms, sign-control, inert-arm noise floor, primary/
    secondary metric split, thresholds) follows the proposal's own
    pre-registration exactly, at reduced N/sweep count. This is a reduced-
    scale FIRST PASS, not a publication-grade measurement; a borderline
    result should be read as "needs the full N=8/1500-sweep design", not as
    a final answer either way.

Mandatory two-subprocess compile-then-sample pattern (macOS/ARM64
constraint), following run_intercept_sweep_gibbs_cheap_test.py directly as
a template.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SUB_ENV = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}

N_SITES = 25
N_SPECIES = 8
N_FACTORS = 3
BURNIN = 100
RECORDED_SWEEPS = 400
N_REPLICATES = 4
GATE0B_ENSEMBLE = 2000
GATE0B_K = 5
SEED_SIMULATE = 97700001
SEED_BASE = 97800001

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
import sys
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
from hmsc.updaters.updateSigma import updateSigma

out_dir = Path(sys.argv[1])
mode = sys.argv[2]  # "gate0a" | "gate0b" | "arm"
dtype = np.float64

init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)

def fresh_params():
    return {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}

def full_sweep(params, orAlpha):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype, orAlpha=orAlpha)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype, orAlpha=orAlpha)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    params["sigma"] = updateSigma(params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)
    return params

if mode == "gate0a":
    # Bit-identity: orAlpha=0.0 output must be identical to the
    # orAlpha-naive call path (same code, same seed).
    tf.random.set_seed(424242)
    p1 = fresh_params()
    p1["Z"], p1["iD"], p1["poisson_omega"] = updateZ(p1, modelData, rLHyperparams, dtype=dtype)
    p1["Beta"], p1["Lambda"] = updateBetaLambda(p1, modelData, priorHyperparams, rLHyperparams, dtype, orAlpha=0.0)
    p1["Eta"] = updateEta(p1, modelDims, modelData, rLHyperparams, dtype, orAlpha=0.0)

    tf.random.set_seed(424242)
    p2 = fresh_params()
    p2["Z"], p2["iD"], p2["poisson_omega"] = updateZ(p2, modelData, rLHyperparams, dtype=dtype)
    p2["Beta"], p2["Lambda"] = updateBetaLambda(p2, modelData, priorHyperparams, rLHyperparams, dtype)
    p2["Eta"] = updateEta(p2, modelDims, modelData, rLHyperparams, dtype)

    beta_identical = bool(np.array_equal(np.asarray(p1["Beta"]), np.asarray(p2["Beta"])))
    lambda_identical = all(
        bool(np.array_equal(np.asarray(a), np.asarray(b))) for a, b in zip(p1["Lambda"], p2["Lambda"])
    )
    eta_identical = all(
        bool(np.array_equal(np.asarray(a), np.asarray(b))) for a, b in zip(p1["Eta"], p2["Eta"])
    )
    result = {{"beta_identical": beta_identical, "lambda_identical": lambda_identical, "eta_identical": eta_identical}}
    (out_dir / "gate0a.json").write_text(json.dumps(result))
    print("gate0a:", result, flush=True)

elif mode == "gate0b":
    # Stationarity preservation. Freeze state after a short burn-in using
    # the UNMODIFIED production sweep, then:
    #   (a) draw an ensemble of M independent updateEta calls on that
    #       frozen state (production code, alpha=0) -- exact ensemble by
    #       construction, independent code path from the kernel under test.
    #   (b) push that ensemble through k over-relaxed updateEta steps built
    #       from the SAME frozen state/orAlpha, for orAlpha in {{-0.8, 0.8}}.
    #   (c) compare mean/cov of (a) vs (b); also compute (a) vs a second
    #       independent alpha=0 ensemble as the self-comparison baseline.
    tf.random.set_seed(1000003)
    params = fresh_params()
    for _ in range(30):
        params = full_sweep(params, orAlpha=0.0)
    frozen = {{k: (list(v) if isinstance(v, list) else v) for k, v in params.items()}}

    def draw_ensemble(n, seed0, orAlpha, eta_prev=None):
        out = []
        for i in range(n):
            tf.random.set_seed(seed0 + i)
            p = {{k: (list(v) if isinstance(v, list) else v) for k, v in frozen.items()}}
            if eta_prev is not None:
                p["Eta"] = [np.array(eta_prev[i])]
            newEta = updateEta(p, modelDims, modelData, rLHyperparams, dtype, orAlpha=orAlpha)
            out.append(np.asarray(newEta[0]))
        return np.stack(out, axis=0)  # [n, np, nf]

    M = {GATE0B_ENSEMBLE}
    ens_a = draw_ensemble(M, 2_000_000, 0.0)             # reference ensemble A
    ens_a2 = draw_ensemble(M, 3_000_000, 0.0)            # self-comparison ensemble (alpha=0 vs alpha=0)

    def push_k_steps(ens0, orAlpha, seed0, k):
        cur = ens0.copy()
        for step in range(k):
            nxt = draw_ensemble(cur.shape[0], seed0 + step * 10_000_000, orAlpha, eta_prev=cur)
            cur = nxt
        return cur

    results = {{}}
    base_flat = ens_a.reshape(M, -1)
    base_mean = base_flat.mean(axis=0)
    base_cov = np.cov(base_flat, rowvar=False)
    self_flat = ens_a2.reshape(M, -1)
    self_mean = self_flat.mean(axis=0)
    self_cov = np.cov(self_flat, rowvar=False)
    self_mean_se = base_flat.std(axis=0, ddof=1) / np.sqrt(M)
    self_z = np.abs(self_mean - base_mean) / np.maximum(self_mean_se, 1e-12)
    self_cov_rel = np.linalg.norm(self_cov - base_cov) / max(np.linalg.norm(base_cov), 1e-12)
    results["self_alpha0_max_z"] = float(np.max(self_z))
    results["self_alpha0_cov_rel"] = float(self_cov_rel)

    for orAlpha in [-0.8, 0.8]:
        pushed = push_k_steps(ens_a, orAlpha, 5_000_000 + int(orAlpha * 1000), {GATE0B_K})
        pushed_flat = pushed.reshape(M, -1)
        pushed_mean = pushed_flat.mean(axis=0)
        pushed_cov = np.cov(pushed_flat, rowvar=False)
        z = np.abs(pushed_mean - base_mean) / np.maximum(self_mean_se, 1e-12)
        cov_rel = np.linalg.norm(pushed_cov - base_cov) / max(np.linalg.norm(base_cov), 1e-12)
        results[f"alpha_{{orAlpha}}_max_z"] = float(np.max(z))
        results[f"alpha_{{orAlpha}}_cov_rel"] = float(cov_rel)
        results[f"alpha_{{orAlpha}}_cov_rel_ratio_to_self"] = float(cov_rel / max(self_cov_rel, 1e-12))

    (out_dir / "gate0b.json").write_text(json.dumps(results))
    print("gate0b:", results, flush=True)

elif mode == "arm":
    replicate_index = int(sys.argv[3])
    arm_name = sys.argv[4]        # "A" | "Aprime" | "B" | "C"
    or_alpha = {{"A": 0.0, "Aprime": 0.0, "B": -0.8, "C": 0.8}}[arm_name]
    seed_suffix = {{"A": 0, "Aprime": 1, "B": 2, "C": 3}}[arm_name]
    seed = {SEED_BASE} + replicate_index * 100 + seed_suffix
    tf.random.set_seed(seed)
    np.random.seed(seed)

    params = fresh_params()
    series = {{"tau0": [], "tau1": [], "gamma00": [], "iv00": [], "beta0_mean": [], "eta0_mean": [], "lambda_fro2": []}}
    t_start = __import__("time").perf_counter()
    for sweep in range({BURNIN} + {RECORDED_SWEEPS}):
        params = full_sweep(params, orAlpha=or_alpha)
        if sweep >= {BURNIN}:
            Delta = np.asarray(params["Delta"][0])  # [nf, 1] typically
            series["tau0"].append(float(Delta[0].reshape(-1)[0]))
            series["tau1"].append(float(Delta[0].reshape(-1)[0] * Delta[1].reshape(-1)[0]) if Delta.shape[0] > 1 else float("nan"))
            series["gamma00"].append(float(np.asarray(params["Gamma"])[0, 0]))
            series["iv00"].append(float(np.asarray(params["iV"])[0, 0]))
            series["beta0_mean"].append(float(np.mean(np.asarray(params["Beta"])[0, :])))
            series["eta0_mean"].append(float(np.mean(np.asarray(params["Eta"][0])[:, 0])))
            lam = np.asarray(params["Lambda"][0])
            series["lambda_fro2"].append(float(np.sum(lam * lam)))
    wall = __import__("time").perf_counter() - t_start

    (out_dir / f"rep{{replicate_index}}_{{arm_name}}.json").write_text(json.dumps({{"series": series, "wall": wall}}))
    print(f"replicate {{replicate_index}} arm {{arm_name}} done (wall={{wall:.2f}}s)", flush=True)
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

        print("compiling HmscModel once (subprocess, shared across all replicates/arms)...", flush=True)
        subprocess.run([sys.executable, str(compile_script_path), str(out_dir)], cwd=REPO_ROOT, env=SUB_ENV, check=True)

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT)

        print("\n=== GATE 0a: bit-identity (orAlpha=0.0 vs unmodified call) ===", flush=True)
        subprocess.run([sys.executable, str(run_script_path), str(out_dir), "gate0a"], cwd=REPO_ROOT, env=SUB_ENV, check=True)
        gate0a = json.loads((out_dir / "gate0a.json").read_text())
        gate0a_pass = all(gate0a.values())
        print(f"Gate 0a result: {gate0a} -> {'PASS' if gate0a_pass else 'FAIL'}")
        if not gate0a_pass:
            print("GATE 0a FAILED: orAlpha=0.0 is not bit-identical to production. Stopping (falsified by inspection "
                  "of the implementation, not the mechanism). Mechanism not further tested.")
            out_summary_path = REPO_ROOT / "examples" / "anti_correlated_overrelaxation_cheap_test_results.json"
            out_summary_path.write_text(json.dumps({"gate0a": gate0a, "verdict": "FAILED_GATE0A"}, indent=2))
            return

        print("\n=== GATE 0b: stationarity preservation ===", flush=True)
        subprocess.run([sys.executable, str(run_script_path), str(out_dir), "gate0b"], cwd=REPO_ROOT, env=SUB_ENV, check=True)
        gate0b = json.loads((out_dir / "gate0b.json").read_text())
        print(f"Gate 0b raw: {gate0b}")
        self_cov_rel = gate0b["self_alpha0_cov_rel"]
        gate0b_pass = True
        for a in ["-0.8", "0.8"]:
            max_z = gate0b[f"alpha_{a}_max_z"]
            cov_rel = gate0b[f"alpha_{a}_cov_rel"]
            ratio = gate0b[f"alpha_{a}_cov_rel_ratio_to_self"]
            ok = (max_z <= 4.0) and (ratio <= 3.0)
            gate0b_pass &= ok
            print(f"  alpha={a}: max|z|={max_z:.3f} (bar <=4.0), cov_rel={cov_rel:.5f} vs self={self_cov_rel:.5f} "
                  f"ratio={ratio:.3f} (bar <=3.0) -> {'OK' if ok else 'VIOLATION'}")
        print(f"Gate 0b: {'PASS' if gate0b_pass else 'FAIL'}")
        if not gate0b_pass:
            print("GATE 0b FAILED: stationarity violated -- FALSIFIED BY INSPECTION (transcription bug in the "
                  "exactness claim's implementation). Stopping before efficiency arms.")
            out_summary_path = REPO_ROOT / "examples" / "anti_correlated_overrelaxation_cheap_test_results.json"
            out_summary_path.write_text(json.dumps({"gate0a": gate0a, "gate0b": gate0b, "verdict": "FAILED_GATE0B"}, indent=2))
            return

        print("\n=== EFFICIENCY ARMS (A, A', B, C) x N replicates ===", flush=True)
        arms = ["A", "Aprime", "B", "C"]
        all_results = {}
        for rep in range(N_REPLICATES):
            for arm in arms:
                print(f"replicate {rep+1}/{N_REPLICATES} arm {arm} "
                      f"({BURNIN}+{RECORDED_SWEEPS} sweeps, subprocess, seeded)...", flush=True)
                subprocess.run(
                    [sys.executable, str(run_script_path), str(out_dir), "arm", str(rep), arm],
                    cwd=REPO_ROOT, check=True,
                )
                all_results[(rep, arm)] = json.loads((out_dir / f"rep{rep}_{arm}.json").read_text())

    def ess(series_1d):
        arr = np.asarray(series_1d)
        if np.std(arr) == 0:
            return float("nan")
        return float(tfp.mcmc.effective_sample_size(tf.constant(arr)).numpy())

    primary_metrics = ["tau0", "tau1", "gamma00", "iv00"]
    secondary_metrics = ["beta0_mean", "eta0_mean", "lambda_fro2"]
    all_metrics = primary_metrics + secondary_metrics

    per_metric = {m: {"A": [], "Aprime": [], "B": [], "C": []} for m in all_metrics}
    per_metric_ess = {m: {"A": [], "Aprime": [], "B": [], "C": []} for m in all_metrics}
    walls = {"A": [], "B": []}

    for rep in range(N_REPLICATES):
        for arm in arms:
            r = all_results[(rep, arm)]
            for m in all_metrics:
                series = r["series"][m]
                per_metric[m][arm].append(series)
                per_metric_ess[m][arm].append(ess(series))
        walls["A"].append(all_results[(rep, "A")]["wall"])
        walls["B"].append(all_results[(rep, "B")]["wall"])

    print("\n=== GATE 1: measured noise floor (A'/A ESS ratio) ===")
    nf_ratios = []
    for m in primary_metrics:
        for rep in range(N_REPLICATES):
            ea = per_metric_ess[m]["A"][rep]
            eap = per_metric_ess[m]["Aprime"][rep]
            if ea and ea > 0 and not np.isnan(ea) and not np.isnan(eap):
                nf_ratios.append(eap / ea)
    nf_ratios = np.array(nf_ratios)
    NF_hi = float(np.percentile(nf_ratios, 90)) if len(nf_ratios) else float("nan")
    print(f"A'/A ESS ratios (noise floor), n={len(nf_ratios)}: {np.round(nf_ratios, 3).tolist()}")
    print(f"NF_hi (90th pct) = {NF_hi:.3f}")

    print("\n=== GATE 2/3: efficiency + sign control (per primary metric) ===")
    gate2_metrics_passing = []
    gate3a_results = {}
    gate3b_results = {}
    for m in primary_metrics:
        ratios_B = []
        ratios_C = []
        for rep in range(N_REPLICATES):
            ea = per_metric_ess[m]["A"][rep]
            eb = per_metric_ess[m]["B"][rep]
            ec = per_metric_ess[m]["C"][rep]
            if ea and ea > 0 and not np.isnan(ea):
                if eb is not None and not np.isnan(eb):
                    ratios_B.append(eb / ea)
                if ec is not None and not np.isnan(ec):
                    ratios_C.append(ec / ea)
        med_B = float(np.median(ratios_B)) if ratios_B else float("nan")
        med_C = float(np.median(ratios_C)) if ratios_C else float("nan")
        ci_B = (float(np.percentile(ratios_B, 5)), float(np.percentile(ratios_B, 95))) if len(ratios_B) >= 2 else (float("nan"),) * 2
        bar = max(1.5, NF_hi if not np.isnan(NF_hi) else 1.5)
        gate2_ok = med_B >= bar and not (ci_B[0] <= 1.0 <= ci_B[1]) and not (ci_B[0] <= bar <= ci_B[1])
        gate3a_ok = med_C <= 1.1
        sep = med_B / med_C if med_C and med_C > 0 else float("inf")
        gate3b_ok = sep >= 3.0
        print(f"  [{m}] B/A ratios={np.round(ratios_B,3).tolist()} median={med_B:.3f} CI90={ci_B} bar={bar:.3f} -> Gate2 {'OK' if gate2_ok else 'NO'}")
        print(f"  [{m}] C/A ratios={np.round(ratios_C,3).tolist()} median={med_C:.3f} -> Gate3a(<=1.1) {'OK' if gate3a_ok else 'NO'}; "
              f"B/C separation={sep:.3f} -> Gate3b(>=3.0) {'OK' if gate3b_ok else 'NO'}")
        gate3a_results[m] = gate3a_ok
        gate3b_results[m] = gate3b_ok
        if gate2_ok:
            gate2_metrics_passing.append(m)

    gate2_pass = len(gate2_metrics_passing) >= 2
    print(f"\nGate 2 overall: {len(gate2_metrics_passing)}/4 primary metrics clear -> {'PASS' if gate2_pass else 'FAIL'} "
          f"(need >=2): {gate2_metrics_passing}")

    hard_falsifier = False
    for m in primary_metrics:
        ratios_B = [per_metric_ess[m]["B"][rep] / per_metric_ess[m]["A"][rep]
                    for rep in range(N_REPLICATES)
                    if per_metric_ess[m]["A"][rep] and per_metric_ess[m]["A"][rep] > 0]
        ratios_C = [per_metric_ess[m]["C"][rep] / per_metric_ess[m]["A"][rep]
                    for rep in range(N_REPLICATES)
                    if per_metric_ess[m]["A"][rep] and per_metric_ess[m]["A"][rep] > 0]
        if ratios_B and ratios_C and np.median(ratios_B) >= 1.5 and np.median(ratios_C) >= 1.2:
            hard_falsifier = True

    print("\n=== GATE 4: measurement validity (secondary metrics, reported only) ===")
    for m in secondary_metrics:
        ratios_B = [per_metric_ess[m]["B"][rep] / per_metric_ess[m]["A"][rep]
                    for rep in range(N_REPLICATES) if per_metric_ess[m]["A"][rep] and per_metric_ess[m]["A"][rep] > 0]
        print(f"  [{m}] B/A median ESS ratio = {np.median(ratios_B) if ratios_B else float('nan'):.3f} (secondary; never decisive)")

    print("\n=== GATE 5: cost sanity (reported only, never gates the verdict) ===")
    wall_ratio = float(np.median(walls["B"])) / float(np.median(walls["A"])) if walls["A"] else float("nan")
    print(f"median wall(B)/wall(A) = {wall_ratio:.3f} (expect ~[0.95,1.05])")

    print("\n=== CORRECTNESS CHECK (pooled two-sample MCSE, A vs B) ===")
    correctness_violations = []
    for m in all_metrics:
        a_means = [np.mean(per_metric[m]["A"][rep]) for rep in range(N_REPLICATES)]
        b_means = [np.mean(per_metric[m]["B"][rep]) for rep in range(N_REPLICATES)]
        se_a = np.std(a_means, ddof=1) / np.sqrt(N_REPLICATES) if N_REPLICATES > 1 else float("nan")
        se_b = np.std(b_means, ddof=1) / np.sqrt(N_REPLICATES) if N_REPLICATES > 1 else float("nan")
        diff = abs(np.mean(a_means) - np.mean(b_means))
        tol = 2 * np.sqrt(se_a ** 2 + se_b ** 2)
        ok = diff <= tol
        if not ok:
            correctness_violations.append(m)
        print(f"  [{m}] |mean_A-mean_B|={diff:.5f} tol(2*combinedMCSE)={tol:.5f} -> {'OK' if ok else 'VIOLATION'}")
    correctness_ok = len(correctness_violations) == 0

    print("\n=== OVERALL VERDICT (proposal's own pre-registered rule) ===")
    if hard_falsifier:
        verdict = "MECHANISM_FALSIFIED_REAL_GAIN_IF_ANY"
        print("Gate 3c HARD MECHANISM FALSIFIER triggered on >=1 primary metric (both signs show gain): "
              "any measured gain is NOT the AR(1) anti-correlation mechanism.")
    elif not correctness_ok:
        verdict = "CORRECTNESS_VIOLATION_INVESTIGATE"
        print(f"Correctness check violated on {correctness_violations}: investigate harness before accepting/dismissing.")
    elif gate2_pass and all(gate3a_results[m] for m in gate2_metrics_passing) and any(
            gate3b_results[m] for m in gate2_metrics_passing):
        verdict = "SURVIVES_CHEAP_TEST"
        print("SURVIVES this cheap pass: Gate 2 (efficiency) and Gate 3 (sign control) both clear on "
              "primary, non-over-relaxed metrics. Recommend the proposer's full N=8/1500-sweep design "
              "before any production claim.")
    else:
        med_B_any = any(True for _ in [0])
        if not gate2_pass and all(gate3a_results[m] for m in primary_metrics):
            verdict = "CLEAN_NEGATIVE_WRONG_ALPHA_LICENSE_SWEEP"
            print("Gate 2 fails, Gate 3a passes (C clearly not better/worse symmetric): coupling may exist but "
                  "alpha=-0.8 is mis-set. Proposal licenses ONE follow-up sweep over {-0.5,-0.9,-0.95} before closing.")
        elif not gate2_pass:
            verdict = "CLEAN_DECISIVE_NEGATIVE"
            print("Gate 2 fails and Gate 3a also fails/mixed: clean decisive negative at this scale. Close the angle.")
        else:
            verdict = "GAIN_BUT_SIGN_CONTROL_AMBIGUOUS"
            print("Gate 2 passes but sign-control separation is ambiguous: report as unconfirmed mechanism, not a win.")

    summary = {
        "gate0a": gate0a,
        "gate0b": gate0b,
        "NF_hi": NF_hi,
        "gate2_metrics_passing": gate2_metrics_passing,
        "gate3a": gate3a_results,
        "gate3b": gate3b_results,
        "hard_falsifier": hard_falsifier,
        "correctness_ok": correctness_ok,
        "correctness_violations": correctness_violations,
        "wall_ratio_B_over_A": wall_ratio,
        "verdict": verdict,
        "deviations_from_full_design": "N=4 (not 8), 100+400 sweeps (not 200+1500), Gate0b ensemble=2000 (not 20000)",
    }
    out_summary_path = REPO_ROOT / "examples" / "anti_correlated_overrelaxation_cheap_test_results.json"
    out_summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nFull summary written to {out_summary_path}")


if __name__ == "__main__":
    main()
