"""Tune the Lie-Jump move's two proposal jitter-scale hyperparameters
(`ROTATION_JITTER_SCALE`, `SCALING_JITTER_SCALE` in
`hmsc/updaters/updateLieJump.py`), which were inherited unchanged from
the original eager-mode validation test
(`examples/run_lie_jump_mcmc_efficiency_test_v2_seeded.py`) and never
themselves tuned, through the just-completed production port
(`docs/lie_jump_production_port_result_2026-10-05.md`).

Design, mirroring this session's established cheap-scan-then-confirm
discipline:

1. Run the plain-Gibbs baseline (`--liejump 0`) ONCE, N_BASELINE=10
   replicates, through the real production CLI path -- cached and reused
   across every candidate below (the baseline doesn't depend on jitter
   scale at all, so this avoids ~12x redundant baseline computation).
2. Coarse scan: for each (rotation, scaling) candidate in a grid
   (including the CURRENT production default, 0.3/0.1, as one of the
   candidates -- for an apples-to-apples comparison under identical
   conditions), patch the two constants in `updateLieJump.py`, run
   N_SCAN=5 branch-B (`--liejump 1`) replicates, score via the SAME
   composite metric used by this session's CMA-ES training
   (`examples/run_lie_jump_cmaes_training.py`): log-geometric-mean of
   the ESS/sec ratio over {tau[0],tau[1],tau[2],Delta[1],Delta[2]}
   (never trace(Lambda^T Lambda), proven rotation-invariant).
3. Confirm: re-run the scan's best candidate with the FULL N_CONFIRM=10
   replicates (same discipline as every other efficiency measurement
   this session) for a trustworthy final CI, compared against the
   current default's own N=10 confirmation run.

The module file is patched via text substitution and restored
afterward -- this is a one-time tuning exploration, not a permanent
runtime-configurable knob (keeping the production module's scope
minimal, consistent with the port's own stated scope decisions).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
_repo_root_str = str(REPO_ROOT)
sys.path = [p for p in sys.path if p != _repo_root_str]
sys.path.insert(0, _repo_root_str)

UPDATER_PATH = REPO_ROOT / "hmsc" / "updaters" / "updateLieJump.py"

N_SITES = 60
N_SPECIES = 15
N_FACTORS = 3
SAMPLE_BURNIN = 1000
NUM_RETAINED = 4000
N_BASELINE = 10
N_SCAN = 5
N_CONFIRM = 10
SEED_SIMULATE = 55600001

CURRENT_DEFAULT = (0.3, 0.1)
SCAN_GRID = [
    (0.15, 0.05), (0.15, 0.1), (0.15, 0.2),
    (0.3, 0.05), (0.3, 0.1), (0.3, 0.2),
    (0.5, 0.05), (0.5, 0.1), (0.5, 0.2),
    (0.8, 0.1), (0.8, 0.2),
]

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

_WALL_TIME_RE = re.compile(r"1 chains completed in ([\d.]+) sec")


def _child_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _run_branch(init_json_path: str, out_json_path: str, lie_jump_thin: int) -> float:
    result = subprocess.run(
        [
            sys.executable, "-m", "hmsc.run_gibbs_sampler",
            "--input", init_json_path, "--output", out_json_path,
            "--samples", str(NUM_RETAINED), "--transient", str(SAMPLE_BURNIN),
            "--thin", "1", "--liejump", str(lie_jump_thin), "--verbose", "100000",
        ],
        cwd=REPO_ROOT, check=True, env=_child_env(),
        capture_output=True, text=True,
    )
    match = _WALL_TIME_RE.search(result.stdout)
    if not match:
        raise RuntimeError(f"could not parse wall-clock time from stdout:\n{result.stdout}\n{result.stderr}")
    return float(match.group(1))


def _extract_series(post_json_path: str):
    with open(post_json_path, "r") as f:
        post = json.load(f)
    chain = post["0"]
    n_samples = len(chain)
    tau_series = np.empty((n_samples, N_FACTORS))
    delta_series = np.empty((n_samples, N_FACTORS))
    for i in range(n_samples):
        sample = chain[str(i)]
        Delta = np.asarray(sample["Delta"][0]).reshape(-1)
        tau_series[i] = np.cumprod(Delta)
        delta_series[i] = Delta
    return tau_series, delta_series


def _patch_jitter_scales(rotation: float, scaling: float):
    src = UPDATER_PATH.read_text()
    src = re.sub(r"ROTATION_JITTER_SCALE = [\d.]+", f"ROTATION_JITTER_SCALE = {rotation}", src)
    src = re.sub(r"SCALING_JITTER_SCALE = [\d.]+", f"SCALING_JITTER_SCALE = {scaling}", src)
    UPDATER_PATH.write_text(src)


def main() -> None:
    import tensorflow as tf
    import tensorflow_probability as tfp

    def ess(series_1d):
        return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d)).numpy())

    def composite_log_reward(tau, delta, wall):
        wall = max(wall, 1e-3)  # guard against a near-zero wall-clock reading at tiny smoke scales
        log_rewards = []
        for h in range(N_FACTORS):
            log_rewards.append(np.log(max(ess(tau[:, h]) / wall, 1e-6)))
        for h in [1, 2]:
            log_rewards.append(np.log(max(ess(delta[:, h]) / wall, 1e-6)))
        return float(np.mean(log_rewards))

    original_src = UPDATER_PATH.read_text()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            compile_script_path = out_dir / "compile.py"
            compile_script_path.write_text(_COMPILE_SCRIPT)
            print("compiling HmscModel once (shared across baseline and every candidate)...", flush=True)
            subprocess.run(
                [sys.executable, str(compile_script_path), str(out_dir)],
                cwd=REPO_ROOT, check=True, env=_child_env(),
            )
            init_json_path = (out_dir / "init_json_path.txt").read_text().strip()

            print(f"\n=== BASELINE: {N_BASELINE} plain-Gibbs replicates (liejump=0, shared across all candidates) ===", flush=True)
            baseline_log_rewards = []
            for rep in range(N_BASELINE):
                out_a = out_dir / f"baseline_{rep}.json"
                wall_a = _run_branch(init_json_path, str(out_a), lie_jump_thin=0)
                tau_a, delta_a = _extract_series(str(out_a))
                baseline_log_rewards.append(composite_log_reward(tau_a, delta_a, wall_a))
                out_a.unlink()
                print(f"  baseline rep {rep}: wall={wall_a:.1f}s log_reward={baseline_log_rewards[-1]:.3f}", flush=True)

            def scan_one(rotation, scaling, n_reps):
                _patch_jitter_scales(rotation, scaling)
                deltas = []
                for rep in range(n_reps):
                    out_b = out_dir / f"cand_{rotation}_{scaling}_{rep}.json"
                    wall_b = _run_branch(init_json_path, str(out_b), lie_jump_thin=1)
                    tau_b, delta_b = _extract_series(str(out_b))
                    lr_b = composite_log_reward(tau_b, delta_b, wall_b)
                    deltas.append(lr_b - baseline_log_rewards[rep])
                    out_b.unlink()
                deltas = np.array(deltas)
                return deltas

            print(f"\n=== SCAN: {len(SCAN_GRID)} candidates x {N_SCAN} replicates each ===", flush=True)
            scan_results = {}
            for rotation, scaling in SCAN_GRID:
                deltas = scan_one(rotation, scaling, N_SCAN)
                mean_log_ratio = deltas.mean()
                scan_results[(rotation, scaling)] = mean_log_ratio
                print(f"rotation={rotation:.2f} scaling={scaling:.2f}  "
                      f"mean_log_ratio={mean_log_ratio:+.3f}  (exp={np.exp(mean_log_ratio):.3f}x)  "
                      f"per-rep: {np.round(deltas, 3).tolist()}", flush=True)

            best_candidate = max(scan_results, key=scan_results.get)
            print(f"\nBest scan candidate: rotation={best_candidate[0]}, scaling={best_candidate[1]} "
                  f"(mean_log_ratio={scan_results[best_candidate]:+.3f})", flush=True)

            print(f"\n=== CONFIRM: best candidate vs. current default, {N_CONFIRM} replicates each ===", flush=True)
            candidates_to_confirm = {best_candidate, CURRENT_DEFAULT}
            confirm_results = {}
            for rotation, scaling in candidates_to_confirm:
                deltas = scan_one(rotation, scaling, N_CONFIRM)
                mean = deltas.mean()
                se = deltas.std(ddof=1) / np.sqrt(len(deltas))
                ci_lo, ci_hi = mean - 1.96 * se, mean + 1.96 * se
                confirm_results[(rotation, scaling)] = (mean, ci_lo, ci_hi, deltas)
                label = "DEFAULT" if (rotation, scaling) == CURRENT_DEFAULT else "CANDIDATE"
                print(f"[{label}] rotation={rotation} scaling={scaling}: "
                      f"mean_log_ratio={mean:+.3f} [exp={np.exp(mean):.3f}x]  "
                      f"95% CI (log)=[{ci_lo:+.3f}, {ci_hi:+.3f}] = [exp={np.exp(ci_lo):.3f}x, exp={np.exp(ci_hi):.3f}x]", flush=True)

            print("\n=== DECISION ===", flush=True)
            default_mean = confirm_results[CURRENT_DEFAULT][0]
            best_mean = confirm_results[best_candidate][0]
            if best_candidate == CURRENT_DEFAULT:
                print("Scan's best candidate IS the current default -- no change warranted.")
            elif best_mean > default_mean:
                print(f"Candidate rotation={best_candidate[0]} scaling={best_candidate[1]} "
                      f"beats current default (0.3, 0.1) by {np.exp(best_mean-default_mean):.3f}x "
                      f"on the composite reward.")
            else:
                print("Best-scan candidate did not beat the default on full confirmation "
                      "(scan noise) -- no change warranted.")
    finally:
        UPDATER_PATH.write_text(original_src)
        print(f"\nrestored {UPDATER_PATH} to its original content.", flush=True)


if __name__ == "__main__":
    main()
