"""Cheap first test for 'Collapsed (Rao-Blackwellized) Holmes-Held probit
Z-augmentation' (angle B-untried-block proposal): does replacing the
per-cell truncated-normal probit Z draw (`updateZ.calculate_z_probit`,
conditional on the CURRENT iterate of Beta_j) with a Holmes & Held
(2006)-style collapsed sampler (marginalize Beta_j out of its own conjugate
prior N(Gamma@T_j, V), draw Z_j from the resulting truncated multivariate
normal via sequential site-by-site conditionals, then redraw Beta_j|Z_j via
the existing unmodified conjugate updateBetaLambda step) produce a real
ESS/sec win on class-imbalanced probit species, on a matched-compute basis?

No network anywhere at this gate (the proposal's optional learned
selection-policy layer is explicitly deferred to a follow-up only if this
first gate passes). Both Z-samplers are *exact* Gibbs draws of the same
conditional chain -- see the write-up accompanying this script for the
derivation showing the 2-step cycle
    Z_j ~ p(Z_j | Y_j, Lambda_j, Eta)      [marginal over Beta_j]
    (Beta_j, Lambda_j) ~ p(Beta_j, Lambda_j | Z_j)   [existing joint conjugate]
exactly implements the ancestral factorization pi(Z,B,L) = pi(Z) pi(B,L|Z)
of the TRUE per-sweep conditional target, hence leaves it invariant
regardless of proposal quality -- so this is not a representational/
generalization gamble like the amortized-posterior failures (1-4/7/8), not
a post-hoc estimator correction (9), and has no importance weights (10).

Downstream (Beta/Lambda/GammaV/RhoInd/LambdaPriors/Eta/Alpha) updaters are
the UNMODIFIED production updaters in both arms -- only the probit Z draw
differs. Uses the established two-subprocess compile/sample pattern (see
`run_lie_jump_mcmc_cheap_test.py`), eager-mode plain-Python Gibbs loop.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SUBPROCESS_ENV = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}

N_SITES = 25
N_SPECIES = 8
N_FACTORS = 2
BETA_SCALE = 1.6          # pushed up from the simulator's default (0.25) to
                           # deliberately create class-imbalanced species
BURNIN = 300
KEPT = 800
N_CHAINS = 5               # first cheap pass; proposal's own design asks
                            # for N=10 at the full-scale follow-up gate
N_INNER_SWEEPS = 1         # Holmes & Held's own recommendation: one scan
                            # of the site-by-site truncated-MVN sampler per
                            # outer Gibbs sweep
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
    distribution="probit", seed={SEED_SIMULATE}, beta_scale={BETA_SCALE},
)
prevalence = dataset.Y.mean(axis=0).values
print("prevalence per species:", prevalence, flush=True)
# exclude fully-separated columns (prevalence exactly 0 or 1): these carry
# no sign information for Beta/Z at all and are a degenerate, uninformative
# test case, not the "10-20% / 80-90%" skewed-but-present regime the
# proposal targets.
eligible = np.where((prevalence > 0.02) & (prevalence < 0.98))[0]
imbalance = np.abs(prevalence[eligible] - 0.5)
imbalanced_species = eligible[np.argsort(-imbalance)[:3]].tolist()
print("most imbalanced eligible species (idx):", imbalanced_species,
      "prevalence:", prevalence[imbalanced_species], flush=True)

model = HmscModel(
    Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
    study_design=dataset.study_design,
    random_levels={{
        "plot": {{
            "column": "plot", "type": "spatial_full",
            "coords": ["xcoord", "ycoord"], "nf": {N_FACTORS},
            "nfMin": {N_FACTORS}, "nfMax": {N_FACTORS} + 1,
        }}
    }},
)
compiled = model.compile(out_dir / "compiled", chains=1)
(out_dir / "init_json_path.txt").write_text(str(compiled.init_json))

import json as _json
(out_dir / "imbalanced_species.json").write_text(_json.dumps({{
    "idx": imbalanced_species, "prevalence": prevalence.tolist(),
}}))
"""

_RUN_SCRIPT = f"""
import json
import time
import sys
from pathlib import Path
import numpy as np
from scipy.stats import norm

from hmsc.utils.export_native_utils import load_native_params
from hmsc.updaters.updateZ import updateZ, calculate_z_probit, truncated_normal_tf
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateGammaV import updateGammaV
from hmsc.updaters.updateRhoInd import updateRhoInd
from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
from hmsc.updaters.updateEta import updateEta
from hmsc.updaters.updateAlpha import updateAlpha

out_dir = Path(sys.argv[1])
init_json = (out_dir / "init_json_path.txt").read_text().strip()
imbalanced = json.loads((out_dir / "imbalanced_species.json").read_text())
imbalanced_idx = imbalanced["idx"]
print("imbalanced species idx:", imbalanced_idx, "prevalence:", imbalanced["prevalence"], flush=True)

modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)
dtype = np.float64
ny = {N_SITES}
ns = {N_SPECIES}

X = np.asarray(initParList[0]["Xeff"])     # [ny, nc]
Y = np.asarray(modelData["Y"])             # [ny, ns]
T = np.asarray(modelData["T"])             # [ns, nt]
Pi = np.asarray(modelData["Pi"])           # [ny, nr]
INFTY = 1e3

def classical_sweep(params, z_fn):
    params["Z"], params["iD"], params["poisson_omega"] = z_fn(params)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    return params

def z_baseline(params):
    return updateZ(params, modelData, rLHyperparams, dtype=dtype)

def offset_matrix(params):
    # L_ran: random-effect contribution gathered to sites, matches updateZ's LRan logic
    EtaList, LambdaList = params["Eta"], params["Lambda"]
    LRanList = []
    for r, (Eta, Lambda, rLPar) in enumerate(zip(EtaList, LambdaList, rLHyperparams)):
        xMat = rLPar.get("xMat")
        Eta_np, Lambda_np = np.asarray(Eta), np.asarray(Lambda)
        if xMat is None:
            LRan = Eta_np @ Lambda_np
        else:
            LRan = np.einsum("ih,ik,hjk->ij", Eta_np, xMat, Lambda_np)
        LRanList.append(LRan[Pi[:, r]])
    return np.sum(LRanList, axis=0)  # [ny, ns]

def sample_truncnorm_vec(mean, sd, is_one):
    # vectorized inverse-CDF truncated normal sample, truncated to
    # (0, inf) if is_one else (-inf, 0)
    sd = np.maximum(sd, 1e-10)
    a = -mean / sd
    cdf_a = norm.cdf(a)
    u_lo = np.where(is_one, cdf_a, 0.0)
    u_hi = np.where(is_one, 1.0, cdf_a)
    u_lo = np.clip(u_lo, 1e-12, 1 - 1e-12)
    u_hi = np.clip(u_hi, 1e-12, 1 - 1e-12)
    u = np.random.uniform(u_lo, u_hi)
    return mean + sd * norm.ppf(u)

def z_collapsed(params):
    # baseline draw for non-probit columns (none in this all-probit test,
    # kept for structural parity with production updateZ) then collapsed
    # draw for every probit column.
    Beta = np.asarray(params["Beta"])
    iV = np.asarray(params["iV"])           # [nc, nc], shared prior precision
    Gamma = np.asarray(params["Gamma"])      # [nc, nt]
    V = np.linalg.inv(iV)
    GammaT = Gamma @ T.T                     # [nc, ns] prior means mu_j
    offsets = offset_matrix(params)          # [ny, ns]
    sigma = np.asarray(params["sigma"])      # [ns]
    Z = np.asarray(params["Z"]).copy() if params["Z"] is not None else np.zeros((ny, ns))

    Sigma_shared = X @ V @ X.T  # [ny, ny], V shared across species -> low-rank part shared
    for j in range(ns):
        sigma_j = float(sigma[j]) if sigma.ndim > 0 else float(sigma)
        Sigma_j = Sigma_shared + (sigma_j ** 2) * np.eye(ny)
        Prec_j = np.linalg.inv(Sigma_j)
        mean_j = X @ GammaT[:, j] + offsets[:, j]
        is_one = Y[:, j] == 1
        z_j = Z[:, j].copy()
        diag_prec = np.diag(Prec_j)
        for _sweep in range({N_INNER_SWEEPS}):
            for i in range(ny):
                resid = z_j - mean_j
                resid[i] = 0.0
                cond_mean = mean_j[i] - (Prec_j[i] @ resid) / diag_prec[i]
                cond_sd = (1.0 / diag_prec[i]) ** 0.5
                z_j[i] = sample_truncnorm_vec(np.array([cond_mean]), np.array([cond_sd]), np.array([is_one[i]]))[0]
        Z[:, j] = z_j
    iD = (sigma ** -2) * np.ones((ny, ns))
    return Z, iD, params.get("poisson_omega")

def effective_sample_size_1d(x):
    # simple monotone-sequence ESS estimator (Geyer 1992 initial monotone
    # sequence), avoids a tfp dependency for this diagnostic
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    x = x - x.mean()
    var = np.var(x)
    if var < 1e-14:
        return float(n)
    acov = np.correlate(x, x, mode="full")[n - 1:] / n
    rho = acov / var
    # pair sums (Geyer): find initial positive sequence
    max_lag = n - 2 if n % 2 == 0 else n - 3
    tau = 1.0
    prev_pair = np.inf
    for k in range(1, max_lag, 2):
        pair = rho[k] + rho[k + 1]
        if pair < 0 or pair > prev_pair:
            break
        tau += 2 * pair
        prev_pair = pair
    ess = n / max(tau, 1e-10)
    return float(np.clip(ess, 1.0, n))

params0 = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}

print("shared burn-in prep (baseline updater)...", flush=True)
for _ in range(50):
    params0 = classical_sweep(params0, z_baseline)
shared_state = {{key: (list(value) if isinstance(value, list) else value) for key, value in params0.items()}}
print("shared prep done", flush=True)

def run_chain(z_fn, seed, label):
    np.random.seed(seed)
    p = {{key: (list(value) if isinstance(value, list) else value) for key, value in shared_state.items()}}
    t0 = time.time()
    for _ in range({BURNIN}):
        p = classical_sweep(p, z_fn)
    burn_time = time.time() - t0
    beta_trace = np.zeros(({KEPT}, ns))
    t0 = time.time()
    for s in range({KEPT}):
        p = classical_sweep(p, z_fn)
        beta_trace[s] = np.asarray(p["Beta"])[0, :]
    sweep_time = time.time() - t0
    sec_per_sweep = sweep_time / {KEPT}
    return beta_trace, sec_per_sweep

results = {{"imbalanced_idx": imbalanced_idx, "prevalence": imbalanced["prevalence"],
            "chains": []}}

for chain_i in range({N_CHAINS}):
    seed = {SEED_TEST} + chain_i
    print(f"chain {{chain_i}}: baseline...", flush=True)
    base_trace, base_sec = run_chain(z_baseline, seed, "baseline")
    print(f"chain {{chain_i}}: collapsed...", flush=True)
    coll_trace, coll_sec = run_chain(z_collapsed, seed + 10000, "collapsed")

    chain_result = {{"baseline_sec_per_sweep": base_sec, "collapsed_sec_per_sweep": coll_sec, "species": {{}}}}
    for j in imbalanced_idx:
        ess_base = effective_sample_size_1d(base_trace[:, j])
        ess_coll = effective_sample_size_1d(coll_trace[:, j])
        essps_base = ess_base / base_sec
        essps_coll = ess_coll / coll_sec
        chain_result["species"][str(j)] = {{
            "ess_base": ess_base, "ess_coll": ess_coll,
            "essps_base": essps_base, "essps_coll": essps_coll,
            "ratio": essps_coll / max(essps_base, 1e-10),
        }}
    results["chains"].append(chain_result)
    print(f"  chain {{chain_i}} done: base_sec/sweep={{base_sec:.4f}} coll_sec/sweep={{coll_sec:.4f}} "
          f"ratio(collapsed/baseline sec)={{coll_sec/base_sec:.2f}}x", flush=True)
    for j in imbalanced_idx:
        r = chain_result["species"][str(j)]
        print(f"    species {{j}}: ESS base={{r['ess_base']:.1f}} coll={{r['ess_coll']:.1f}} "
              f"ESS/sec ratio={{r['ratio']:.3f}}", flush=True)

(out_dir / "results.json").write_text(json.dumps(results, indent=2))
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

        print(f"\nrunning collapsed Holmes-Held cheap test "
              f"({BURNIN} burn-in + {KEPT} kept sweeps x {N_CHAINS} chains x 2 variants, subprocess)...",
              flush=True)
        subprocess.run(
            [sys.executable, str(run_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True, env=_SUBPROCESS_ENV,
        )

        results = json.loads((out_dir / "results.json").read_text())

    print("\n=== SUMMARY ===")
    all_ratios = []
    for chain_result in results["chains"]:
        for j, r in chain_result["species"].items():
            all_ratios.append(r["ratio"])
    all_ratios_arr = __import__("numpy").array(all_ratios)
    median_ratio = float(__import__("numpy").median(all_ratios_arr))
    print(f"ratios (ESS/sec collapsed / baseline) across all (chain x imbalanced-species) cells: {all_ratios}")
    print(f"median ratio: {median_ratio:.4f}")

    try:
        from scipy.stats import wilcoxon
        # pair chain-level medians (one value per chain, median over its imbalanced species)
        import numpy as _np
        chain_medians = [
            float(_np.median([r["ratio"] for r in cr["species"].values()]))
            for cr in results["chains"]
        ]
        stat, pvalue = wilcoxon([m - 1.0 for m in chain_medians])
        print(f"per-chain median ratios: {chain_medians}")
        print(f"Wilcoxon signed-rank (ratio vs 1.0) p-value: {pvalue:.4f}")
    except Exception as e:
        pvalue = None
        print(f"Wilcoxon test failed: {e}")

    print("\n=== DECISION RULE (proposal's own falsification threshold) ===")
    print("Pass requires: median ratio >= 1.3x AND paired Wilcoxon p <= 0.05")
    passed = median_ratio >= 1.3 and (pvalue is not None and pvalue <= 0.05)
    if passed:
        print(f"NOT falsified at this cheap gate (median={median_ratio:.3f}x, p={pvalue:.4f}).")
    else:
        pstr = f"{pvalue:.4f}" if pvalue is not None else "N/A"
        print(f"FALSIFIED at this cheap gate (median={median_ratio:.3f}x, p={pstr}; "
              f"needs median>=1.3x AND p<=0.05).")


if __name__ == "__main__":
    main()
