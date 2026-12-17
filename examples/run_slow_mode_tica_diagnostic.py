"""Gap-innovation synthesis S1 (docs/neural_hmsc_gap_innovation_synthesis_2026-12-07.md,
section 4): linear TICA slow-mode diagnostic on real production-chain trajectories.

Purpose: find out what direction Omega's slow mixing actually lives in, before
building anything neural on top of a guess. Two arms, same simulated context,
matched seeds:
  (a) classical Gibbs (no --liejump, no --interceptsweep)
  (b) classical + --liejump + --interceptsweep, thin=1 each ("production configuration")

Per-sweep feature vector (~34 dims) per retained sweep: per-factor summaries
(log||Eta_h||, log||Lambda_h||, mean log Psi_h, log tau_h, AlphaInd_h, S_h, A_h),
two global Omega summaries (trace, log top eigenvalue), and the three Omega
entries with the largest integrated autocorrelation time in arm (a).

Pure diagnostic: no move is deployed, no efficiency claim is made. All
sampling happens in a subprocess (two-subprocess compile-then-sample
discipline, this project's standing macOS/ARM64 TF hang-risk mitigation).
The TICA/attribution analysis itself is plain numpy/scipy in the main
process -- there is no compilation or multiprocessing risk in that part.

AC power + caffeinate -s should be active for the real (non-smoke) run.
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
from scipy.linalg import eigh, subspace_angles

REPO_ROOT = Path(__file__).resolve().parents[1]
_repo_root_str = str(REPO_ROOT)
sys.path = [p for p in sys.path if p != _repo_root_str]
sys.path.insert(0, _repo_root_str)

SEED_SIMULATE = 92200001
SEEDS_SAMPLE = [99970001, 99970002, 99970003]

N_SITES, N_SPECIES, N_FACTORS = 150, 30, 4  # A3 scale2
N_BURNIN, N_RETAINED = 1000, 4000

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

_SAMPLE_SCRIPT = """
import sys, json, time, gc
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
from hmsc.updaters.updateNf import updateNf
from hmsc.updaters.updateLieJump import updateLieJump
from hmsc.updaters.updateInterceptSweep import updateInterceptSweep

init_json_path = sys.argv[1]
out_npz_path = sys.argv[2]
n_burnin = int(sys.argv[3])
n_retained = int(sys.argv[4])
lie_jump_thin = int(sys.argv[5])
intercept_sweep_thin = int(sys.argv[6])
seed = int(sys.argv[7])
dtype = np.float64

tf.random.set_seed(seed)
np.random.seed(seed)

(modelDims, modelData, priorHyperparams, modelHyperparams,
 rLHyperparams, initParList, nChainsTotal) = load_params(init_json_path, dtype)
params = dict(initParList[0])

ncRRR = int(modelDims["ncRRR"])
ncsel = int(modelDims["ncsel"])
assert ncRRR == 0 and ncsel == 0

nf = int(np.asarray(params["Delta"][0]).shape[0])
ns = int(modelDims["ns"])
iWg = rLHyperparams[0]["iWg"]

n_pairs = ns * (ns + 1) // 2
pair_i, pair_j = np.triu_indices(ns)

base_cols = []
for h in range(nf):
    base_cols += [f"log_eta_norm_h{{h}}", f"log_lambda_norm_h{{h}}",
                  f"mean_log_psi_h{{h}}", f"log_tau_h{{h}}",
                  f"alphaind_h{{h}}", f"S_h{{h}}", f"A_h{{h}}"]
base_cols += ["omega_trace", "log_omega_lmax"]

base_features = np.zeros((n_retained, len(base_cols)), dtype=np.float64)
omega_upper = np.zeros((n_retained, n_pairs), dtype=np.float64)

params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)

total_sweeps = n_burnin + n_retained
ret_idx = 0
for n in range(total_sweeps):
    if n % 200 == 0 and n > 0:
        gc.collect()
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Beta"], params["Eta"] = updateBetaEta(params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)

    if lie_jump_thin > 0 and n % lie_jump_thin == 0:
        params["Eta"], params["Lambda"] = updateLieJump(params, modelDims, rLHyperparams, n, dtype=dtype)
    if intercept_sweep_thin > 0 and n % intercept_sweep_thin == 0:
        params["Eta"], params["Beta"] = updateInterceptSweep(params, modelData, rLHyperparams, dtype=dtype)

    params["sigma"] = updateSigma(params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)

    if n < n_burnin:
        params["Lambda"], params["Psi"], params["Delta"], params["Eta"], params["AlphaInd"] = updateNf(
            params, rLHyperparams, n, dtype)
    else:
        Lambda0 = np.asarray(params["Lambda"][0])   # [nf, ns]
        Eta0 = np.asarray(params["Eta"][0])          # [n_sites, nf]
        Psi0 = np.asarray(params["Psi"][0])          # [nf, ns]
        Delta0 = np.asarray(params["Delta"][0])      # [nf, 1] or [nf]
        AlphaInd0 = np.asarray(params["AlphaInd"][0]).reshape(-1).astype(np.int64)  # [nf]
        iWg_np = np.asarray(iWg)                     # [n_grid, n_sites, n_sites]
        tau = np.cumprod(Delta0.reshape(-1))

        row = np.zeros(len(base_cols), dtype=np.float64)
        col = 0
        for h in range(nf):
            eta_h = Eta0[:, h]
            lambda_h = Lambda0[h, :]
            psi_h = Psi0[h, :]
            iwg_h = iWg_np[AlphaInd0[h]]
            row[col] = np.log(max(np.linalg.norm(eta_h), 1e-300)); col += 1
            row[col] = np.log(max(np.linalg.norm(lambda_h), 1e-300)); col += 1
            row[col] = float(np.mean(np.log(np.maximum(psi_h, 1e-300)))); col += 1
            row[col] = np.log(max(tau[h], 1e-300)); col += 1
            row[col] = float(AlphaInd0[h]); col += 1
            row[col] = float(np.sum(psi_h * lambda_h ** 2)); col += 1
            row[col] = float(eta_h @ iwg_h @ eta_h); col += 1
        Omega = Lambda0.T @ Lambda0  # [ns, ns]
        row[col] = float(np.trace(Omega)); col += 1
        M = Lambda0 @ Lambda0.T  # [nf, nf], shares nonzero eigenvalues with Omega
        row[col] = float(np.log(max(np.linalg.eigvalsh(M)[-1], 1e-300))); col += 1
        base_features[ret_idx] = row
        omega_upper[ret_idx] = Omega[pair_i, pair_j]
        ret_idx += 1

np.savez(out_npz_path, base_features=base_features, omega_upper=omega_upper,
         pair_i=pair_i, pair_j=pair_j, feature_names=np.array(base_cols), ns=ns, nf=nf)
print("wrote", out_npz_path)
"""


def _run(cmd, cwd):
    result = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    return result


def compile_one_seed(out_dir, n_sites, n_species, n_factors, seed):
    compile_script_path = out_dir / "compile.py"
    compile_script_path.write_text(_COMPILE_SCRIPT.format(
        repo_root=str(REPO_ROOT), n_sites=n_sites, n_species=n_species,
        n_factors=n_factors, seed=seed,
    ))
    _run([sys.executable, str(compile_script_path), str(out_dir)], REPO_ROOT)
    return (out_dir / "init_json_path.txt").read_text().strip()


def sample_one_arm(out_dir, init_json_path, n_burnin, n_retained, lie_jump_thin,
                    intercept_sweep_thin, seed, tag):
    sample_script_path = out_dir / f"sample_{tag}.py"
    sample_script_path.write_text(_SAMPLE_SCRIPT.format(repo_root=str(REPO_ROOT)))
    out_npz_path = out_dir / f"result_{tag}.npz"
    t0 = time.time()
    _run([sys.executable, str(sample_script_path), init_json_path, str(out_npz_path),
          str(n_burnin), str(n_retained), str(lie_jump_thin), str(intercept_sweep_thin),
          str(seed)], REPO_ROOT)
    print(f"  [{tag}] done in {time.time() - t0:.1f}s", flush=True)
    return dict(np.load(out_npz_path, allow_pickle=True))


# ---------------------------------------------------------------------------
# Analysis (pure numpy/scipy, no TF, no subprocess risk)
# ---------------------------------------------------------------------------

def integrated_autocorr_time(x):
    """Geyer (1992) initial-positive-sequence estimator of the integrated
    autocorrelation time. Returns >= 1.0, or nan if the series is degenerate."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 20:
        return float("nan")
    x = x - x.mean()
    var = np.var(x)
    if var <= 0:
        return float("nan")
    nfft = 1
    while nfft < 2 * n:
        nfft *= 2
    f = np.fft.fft(x, n=nfft)
    acov = np.fft.ifft(f * np.conjugate(f))[:n].real / (n * var)
    tau = 1.0
    m = 0
    while 2 * m + 1 < n:
        pair = acov[2 * m] + acov[2 * m + 1]
        if pair < 0:
            break
        tau += 2.0 * pair
        m += 1
    return max(tau, 1.0)


def pooled_lagged_covariance(feature_mats, lag):
    """feature_mats: list of (T, D) arrays (one per seed), already standardized
    per-arm. Returns (C0, Ctau), each (D, D), pooled across seeds by summing
    cross-moments (not naive concatenation, to avoid seam artifacts)."""
    D = feature_mats[0].shape[1]
    C0 = np.zeros((D, D))
    Ctau = np.zeros((D, D))
    total_n = 0
    for X in feature_mats:
        T = X.shape[0]
        if T <= lag + 1:
            continue
        X0 = X[: T - lag]
        Xtau = X[lag:]
        n = X0.shape[0]
        C0 += X0.T @ X0
        Ctau += X0.T @ Xtau
        total_n += n
    if total_n == 0:
        raise ValueError(f"lag={lag} leaves no usable sweeps in any seed (series too short)")
    C0 /= total_n
    Ctau /= total_n
    Ctau_sym = 0.5 * (Ctau + Ctau.T)
    return C0, Ctau_sym


def solve_tica(feature_mats, lag, ridge=1e-8):
    C0, Ctau = pooled_lagged_covariance(feature_mats, lag)
    C0 = C0 + ridge * np.eye(C0.shape[0])
    eigvals, eigvecs = eigh(Ctau, C0)
    order = np.argsort(-np.abs(eigvals))
    return eigvals[order], eigvecs[:, order]


def build_tangents(feature_names, nf):
    def idx(name):
        return feature_names.index(name)

    def make(pattern_per_h):
        v = np.zeros(len(feature_names))
        for h in range(nf):
            for suffix, val in pattern_per_h.items():
                name = f"{suffix}_h{h}"
                if name in feature_names:
                    v[idx(name)] = val
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    tangents = {
        "lie_jump_scaling": make({"log_eta_norm": 1.0, "log_lambda_norm": -1.0}),
        "shrinkage_absorbed_19": make({"log_eta_norm": -1.0, "log_lambda_norm": 1.0, "mean_log_psi": -2.0}),
        "alphaind_step": make({"alphaind": 1.0}),
    }
    v = np.zeros(len(feature_names))
    for h in range(nf):
        name = f"log_tau_h{h}"
        if name in feature_names:
            v[idx(name)] = 1.0 if h % 2 == 0 else -1.0
    norm = np.linalg.norm(v)
    tangents["ladder_shear_tau"] = v / norm if norm > 0 else v
    return tangents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-burnin", type=int, default=None)
    parser.add_argument("--n-retained", type=int, default=None)
    parser.add_argument("--out", type=str, default=None,
                         help="output JSON path (default: examples/slow_mode_tica_diagnostic_results.json)")
    parser.add_argument("--raw-dir", type=str, default=None,
                         help="if set, persist each (seed, arm) raw trajectory .npz here "
                              "(survives past this run, for cheap re-analysis later)")
    parser.add_argument("--analyze-only", type=str, default=None,
                         help="path to a directory of previously-saved raw .npz files "
                              "(from an earlier --raw-dir run); skips compile+sample entirely")
    args = parser.parse_args()

    if args.smoke:
        n_sites, n_species, n_factors = 20, 6, 2
        n_burnin, n_retained = 10, 40
        seeds = [99970001]
    else:
        n_sites, n_species, n_factors = N_SITES, N_SPECIES, N_FACTORS
        n_burnin, n_retained = N_BURNIN, N_RETAINED
        seeds = SEEDS_SAMPLE

    if args.n_burnin is not None:
        n_burnin = args.n_burnin
    if args.n_retained is not None:
        n_retained = args.n_retained

    arms = [
        dict(tag="classical", lie_jump_thin=0, intercept_sweep_thin=0),
        dict(tag="production", lie_jump_thin=1, intercept_sweep_thin=1),
    ]

    per_seed = {}
    if args.analyze_only:
        raw_dir = Path(args.analyze_only)
        print(f"analyze-only: loading raw trajectories from {raw_dir}", flush=True)
        for seed in seeds:
            per_arm = {}
            for arm in arms:
                npz_path = raw_dir / f"{seed}_{arm['tag']}.npz"
                per_arm[arm["tag"]] = dict(np.load(npz_path, allow_pickle=True))
            per_seed[seed] = per_arm
    else:
        raw_dir = Path(args.raw_dir) if args.raw_dir else None
        if raw_dir:
            raw_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            for seed in seeds:
                print(f"compiling seed={seed} ...", flush=True)
                init_json_path = compile_one_seed(out_dir, n_sites, n_species, n_factors, seed)
                per_arm = {}
                for arm in arms:
                    print(f"sampling seed={seed} arm={arm['tag']} ...", flush=True)
                    result = sample_one_arm(
                        out_dir, init_json_path, n_burnin, n_retained,
                        arm["lie_jump_thin"], arm["intercept_sweep_thin"], seed, f"{seed}_{arm['tag']}")
                    per_arm[arm["tag"]] = result
                    if raw_dir:
                        np.savez(raw_dir / f"{seed}_{arm['tag']}.npz", **result)
                per_seed[seed] = per_arm

    feature_names = list(per_seed[seeds[0]]["classical"]["feature_names"])
    nf = int(per_seed[seeds[0]]["classical"]["nf"])
    ns = int(per_seed[seeds[0]]["classical"]["ns"])
    pair_i = per_seed[seeds[0]]["classical"]["pair_i"]
    pair_j = per_seed[seeds[0]]["classical"]["pair_j"]
    n_pairs = len(pair_i)

    # --- F4 premise check + top-3 slow Omega entries, from arm (a) = classical ---
    tau_int_omega_classical = np.zeros((len(seeds), n_pairs))
    tau_int_base_classical = np.zeros((len(seeds), len(feature_names)))
    tau_int_omega_production = np.zeros((len(seeds), n_pairs))
    tau_int_base_production = np.zeros((len(seeds), len(feature_names)))
    for si, seed in enumerate(seeds):
        for p in range(n_pairs):
            tau_int_omega_classical[si, p] = integrated_autocorr_time(
                per_seed[seed]["classical"]["omega_upper"][:, p])
            tau_int_omega_production[si, p] = integrated_autocorr_time(
                per_seed[seed]["production"]["omega_upper"][:, p])
        for f in range(len(feature_names)):
            tau_int_base_classical[si, f] = integrated_autocorr_time(
                per_seed[seed]["classical"]["base_features"][:, f])
            tau_int_base_production[si, f] = integrated_autocorr_time(
                per_seed[seed]["production"]["base_features"][:, f])

    mean_tau_omega_classical = np.nanmean(tau_int_omega_classical, axis=0)
    mean_tau_omega_production = np.nanmean(tau_int_omega_production, axis=0)
    median_feature_tau_classical = np.nanmedian(tau_int_base_classical)
    median_feature_tau_production = np.nanmedian(tau_int_base_production)

    ratio_classical = np.nanmax(mean_tau_omega_classical) / median_feature_tau_classical
    ratio_production = np.nanmax(mean_tau_omega_production) / median_feature_tau_production

    print("\n=== F4 premise check: max(Omega tau_int) / median(feature tau_int) ===")
    print(f"  classical:  {ratio_classical:.2f}")
    print(f"  production: {ratio_production:.2f}")
    premise_resolved = ratio_production < 5.0 and ratio_production <= ratio_classical
    if premise_resolved:
        print("  STOP CANDIDATE: Omega-slowness premise resolved by production moves "
              "(ratio < 5 under --liejump --interceptsweep, and improved over classical). "
              "Continuing analysis for the record.")
    elif ratio_production < 5.0:
        print("  AMBIGUOUS: ratio is below 5 but INCREASED relative to classical "
              "-- production moves sped up other features more than Omega's worst entries, "
              "leaving Omega a relatively bigger laggard, not a resolved one. Do not stop on this alone.")
    else:
        print("  Premise holds: Omega still mixes much slower than the median feature "
              "even under production moves.")

    top3_idx = np.argsort(-mean_tau_omega_classical)[:3]
    top3_pairs = [(int(pair_i[p]), int(pair_j[p])) for p in top3_idx]
    print(f"\nTop-3 slowest Omega entries (arm classical), by mean tau_int across seeds: {top3_pairs}")
    print(f"  mean tau_int: {[round(float(mean_tau_omega_classical[p]), 1) for p in top3_idx]}")

    extended_names = feature_names + [f"omega_top{i+1}" for i in range(3)]

    # --- Build combined, per-arm-standardized feature matrices ---
    combined = {"classical": [], "production": []}
    for seed in seeds:
        for tag in ("classical", "production"):
            base = per_seed[seed][tag]["base_features"]
            omega_sel = per_seed[seed][tag]["omega_upper"][:, top3_idx]
            combined[tag].append(np.concatenate([base, omega_sel], axis=1))

    standardized = {}
    means_stds = {}
    for tag in ("classical", "production"):
        pooled = np.concatenate(combined[tag], axis=0)
        mu = pooled.mean(axis=0)
        sd = pooled.std(axis=0)
        sd[sd < 1e-12] = 1.0
        means_stds[tag] = (mu, sd)
        standardized[tag] = [(X - mu) / sd for X in combined[tag]]

    tangents = build_tangents(extended_names, nf)

    results_summary = {}
    for tag in ("classical", "production"):
        print(f"\n=== TICA, arm={tag} ===")
        min_n_retained = min(X.shape[0] for X in standardized[tag])
        lags = [l for l in (5, 20, 50) if 2 * l < min_n_retained]
        if not lags:
            lags = [max(1, min_n_retained // 10)]
        central_lag = lags[len(lags) // 2]
        fits = {}
        for lag in lags:
            eigvals, eigvecs = solve_tica(standardized[tag], lag)
            implied_t = [-lag / np.log(abs(ev)) if 0 < abs(ev) < 1 else float("inf") for ev in eigvals[:3]]
            fits[lag] = (eigvals, eigvecs)
            print(f"  lag={lag}: top-3 eigenvalues={np.round(eigvals[:3], 4).tolist()}, "
                  f"implied timescales={[round(t, 1) if np.isfinite(t) else t for t in implied_t]}")

        # Stability: leave-one-seed-out cosine of top eigenvector, at central_lag
        _, full_eigvecs = fits[central_lag]
        top_full = full_eigvecs[:, 0]
        if len(seeds) < 2:
            loo_cosines = [float("nan")]
            min_loo_cos = float("nan")
            print("  leave-one-seed-out check skipped (fewer than 2 seeds, e.g. --smoke)")
        else:
            loo_cosines = []
            for leave_out in range(len(seeds)):
                subset = [standardized[tag][i] for i in range(len(seeds)) if i != leave_out]
                ev, evec = solve_tica(subset, central_lag)
                cos = abs(np.dot(top_full, evec[:, 0]) / (np.linalg.norm(top_full) * np.linalg.norm(evec[:, 0]) + 1e-300))
                loo_cosines.append(cos)
            min_loo_cos = min(loo_cosines)
            print(f"  leave-one-seed-out |cos| of top eigenvector (lag={central_lag}): "
                  f"{[round(c, 3) for c in loo_cosines]}, min={min_loo_cos:.3f}")
        stable = min_loo_cos >= 0.8

        # Subspace stability: compare the top-2 eigenVECTOR SUBSPACE across LOO
        # folds, not individual eigenvector identity. If the top-2 eigenvalues
        # are near-degenerate, individual eigenvector ranking is noise-dominated
        # even when the 2D subspace they jointly span is stable.
        eigvals_full, _ = fits[central_lag]
        top2_gap = float(abs(eigvals_full[0]) - abs(eigvals_full[1]))
        near_degenerate = top2_gap < 0.02
        print(f"  top-1/top-2 eigenvalue gap (lag={central_lag}): {top2_gap:.4f}"
              f"{'  [NEAR-DEGENERATE]' if near_degenerate else ''}")
        if len(seeds) < 2:
            min_subspace_cos = float("nan")
        else:
            full_subspace = full_eigvecs[:, :2]
            subspace_coses = []
            for leave_out in range(len(seeds)):
                subset = [standardized[tag][i] for i in range(len(seeds)) if i != leave_out]
                ev, evec = solve_tica(subset, central_lag)
                angles = subspace_angles(full_subspace, evec[:, :2])
                subspace_coses.append(float(np.cos(np.max(angles))))
            min_subspace_cos = min(subspace_coses)
            print(f"  leave-one-seed-out top-2 SUBSPACE |cos(max principal angle)| "
                  f"(lag={central_lag}): {[round(c, 3) for c in subspace_coses]}, min={min_subspace_cos:.3f}")
        subspace_stable = min_subspace_cos >= 0.8

        # Attribution: regress slowest Omega summary (omega_top1) on top-3 TIC projections
        omega_top1_col = extended_names.index("omega_top1")
        top3_tics = full_eigvecs[:, :3]
        r2s = []
        for X in standardized[tag]:
            proj = X @ top3_tics
            s = X[:, omega_top1_col]
            coeffs, _, _, _ = np.linalg.lstsq(np.concatenate([proj, np.ones((len(s), 1))], axis=1), s, rcond=None)
            pred = np.concatenate([proj, np.ones((len(s), 1))], axis=1) @ coeffs
            ss_res = np.sum((s - pred) ** 2)
            ss_tot = np.sum((s - s.mean()) ** 2)
            r2s.append(1 - ss_res / ss_tot if ss_tot > 0 else float("nan"))
        mean_r2 = float(np.nanmean(r2s))
        print(f"  R^2(omega_top1 ~ top-3 TICs) per seed: {[round(r, 3) for r in r2s]}, mean={mean_r2:.3f}")

        top_tic_vec = top3_tics[:, 0]
        cosines = {}
        for name, tvec in tangents.items():
            cos = abs(np.dot(top_tic_vec, tvec) / (np.linalg.norm(top_tic_vec) * np.linalg.norm(tvec) + 1e-300))
            cosines[name] = float(cos)
        rounded_cosines = {k: round(v, 3) for k, v in cosines.items()}
        print(f"  |cos| of top TIC with tangents: {rounded_cosines}")

        # Subspace-robust version: alignment of each tangent with the whole
        # top-2 subspace (not just the possibly-arbitrary top-1 direction
        # within a near-degenerate pair). Orthonormalize in Euclidean space
        # first -- eigh's generalized-eigenproblem vectors are C0-orthogonal,
        # not Euclidean-orthonormal.
        Q, _ = np.linalg.qr(full_eigvecs[:, :2])
        subspace_cosines = {}
        for name, tvec in tangents.items():
            tnorm = tvec / (np.linalg.norm(tvec) + 1e-300)
            subspace_cosines[name] = float(np.linalg.norm(Q.T @ tnorm))
        rounded_subspace_cosines = {k: round(v, 3) for k, v in subspace_cosines.items()}
        print(f"  alignment of tangents with top-2 SUBSPACE (not just top-1): {rounded_subspace_cosines}")

        results_summary[tag] = {
            "stable": bool(stable), "min_loo_cos": float(min_loo_cos),
            "subspace_stable": bool(subspace_stable), "min_subspace_cos": float(min_subspace_cos),
            "top2_eigenvalue_gap": top2_gap, "near_degenerate": bool(near_degenerate),
            "mean_r2_omega_top1": mean_r2, "tangent_cosines": cosines,
            "subspace_tangent_alignment": subspace_cosines,
        }

    # --- Pre-registered routing, evaluated on the production arm ---
    # Uses the subspace-robust metrics (top-2 subspace stability, tangent
    # alignment with the whole subspace) when the top-2 eigenvalues are
    # near-degenerate, since individual top-1-eigenvector cosines/tangent
    # alignments are noise-dominated in that regime (see near_degenerate flag).
    prod = results_summary["production"]
    print("\n=== Pre-registered routing (arm=production) ===")
    use_subspace = prod["near_degenerate"]
    tangent_source = prod["subspace_tangent_alignment"] if use_subspace else prod["tangent_cosines"]
    cos19 = tangent_source["shrinkage_absorbed_19"]
    cos_lj = tangent_source["lie_jump_scaling"]
    cos_alpha = tangent_source["alphaind_step"]
    cos_tau = tangent_source["ladder_shear_tau"]
    r2 = prod["mean_r2_omega_top1"]
    is_stable = prod["subspace_stable"] if use_subspace else prod["stable"]
    print(f"  using {'top-2 SUBSPACE-robust' if use_subspace else 'top-1 eigenvector'} "
          f"metrics (near_degenerate={prod['near_degenerate']}, gap={prod['top2_eigenvalue_gap']:.4f})")

    if not is_stable:
        metric_name = "top-2 subspace cosine" if use_subspace else "top-1 eigenvector cosine"
        verdict = f"NOT IDENTIFIABLE at this run length (min leave-one-seed-out {metric_name} < 0.8). Longer run or a different analysis needed before trusting any routing below."
    elif cos19 >= 0.6 and cos_lj < 0.4:
        verdict = "Route -> re-run Round 1's Shrinkage-Absorbed Scale Move test (F3) on a valid apparatus (AC power, caffeinate -s, no concurrent jobs)."
    elif cos_alpha > max(cos19, cos_lj, cos_tau):
        verdict = "Route -> build the collapsed-alpha / S2 exact-collapse check next."
    elif cos_tau > max(cos19, cos_lj, cos_alpha):
        verdict = "Route -> Ladder-Shear territory realigned; this is already-dead territory. Record a negative."
    elif r2 < 0.3:
        verdict = "Route -> no linear slow mode explains Omega; this is the one outcome justifying a VAMPnet neural stage."
    else:
        verdict = "No single pre-registered condition triggered cleanly; report all cosines/R^2 above for manual judgment."
    print(f"  cos(#19)={cos19:.3f}  cos(lie_jump_scaling)={cos_lj:.3f}  "
          f"cos(alphaind)={cos_alpha:.3f}  cos(ladder_shear_tau)={cos_tau:.3f}  R^2={r2:.3f}")
    print(f"  VERDICT: {verdict}")

    out = {
        "n_sites": n_sites, "n_species": n_species, "n_factors": n_factors,
        "n_burnin": n_burnin, "n_retained": n_retained, "seeds": seeds,
        "ratio_classical": float(ratio_classical), "ratio_production": float(ratio_production),
        "premise_resolved_by_production": bool(premise_resolved),
        "top3_omega_pairs": top3_pairs,
        "results_summary": results_summary,
        "routing_verdict": verdict,
    }
    out_path = Path(args.out) if args.out else REPO_ROOT / "examples" / "slow_mode_tica_diagnostic_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
