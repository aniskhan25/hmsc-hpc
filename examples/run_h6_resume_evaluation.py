"""Resume helper for examples/run_h6_differentiable_policy_check.py.

The original full run was interrupted (session restart) after compiling
the model, generating all N_EVAL shared burn-in states
(runs/h6_differentiable_policy_check/burnins.pkl), and finishing
gradient-policy training (grad_trained_policy_params.npy) -- but before
the fair-evaluation phase. This script reuses those cached artifacts
(no recompute) and runs only the evaluation phase: scoring the existing
CMA-ES-trained policy, the gradient-trained policy, and the zero-weights
baseline, all under the identical fitness function
(`_evaluate_candidate_replicate`, copied verbatim in the main script).
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
_repo_root_str = str(REPO_ROOT)
sys.path = [p for p in sys.path if p != _repo_root_str]
sys.path.insert(0, _repo_root_str)
_examples_dir_str = str(REPO_ROOT / "examples")
sys.path = [p for p in sys.path if p != _examples_dir_str]
sys.path.insert(0, _examples_dir_str)

import run_h6_differentiable_policy_check as h6  # noqa: E402


def main():
    import multiprocessing as mp
    start_method = "fork" if sys.platform.startswith("linux") else "spawn"
    try:
        mp.set_start_method(start_method)
    except RuntimeError:
        pass

    run_dir = h6.RUN_DIR
    assert run_dir.exists(), f"expected cached run dir at {run_dir}"
    init_json_path = (run_dir / "init_json_path.txt").read_text().strip()
    print(f"reusing compiled model: {init_json_path}", flush=True)

    with open(run_dir / "burnins.pkl", "rb") as f:
        burnins = pickle.load(f)
    print(f"loaded {len(burnins)} cached burn-in states", flush=True)

    theta_grad = np.load(run_dir / "grad_trained_policy_params.npy")
    theta_cma = np.load(h6.OLD_RUN_DIR / "final_best_policy_params.npy")
    theta_zero = np.zeros(h6.PARAM_DIM)
    print(f"loaded gradient-trained policy ({theta_grad.shape}), "
          f"CMA-ES policy ({theta_cma.shape}), zero baseline", flush=True)

    n_workers = max(1, (__import__("os").cpu_count() or 2) - 1)
    pool = mp.Pool(processes=n_workers, initializer=h6._worker_init,
                    initargs=(init_json_path, h6.N_SITES, h6.N_SPECIES, h6.N_FACTORS))

    print(f"\n=== fair evaluation: CMA-ES policy vs gradient-trained policy vs zero baseline "
          f"(N_EVAL={h6.N_EVAL}, TRAIN_SWEEPS={h6.TRAIN_SWEEPS}) ===", flush=True)
    candidates = {"cma_es_trained": theta_cma, "gradient_trained": theta_grad, "zero_baseline": theta_zero}
    final_results = {}
    for name, theta in candidates.items():
        t0 = time.time()
        tasks = [(theta, i, burnins[i]) for i in range(h6.N_EVAL)]
        log_rewards = pool.map(h6._evaluate_candidate_replicate, tasks)
        mean_log_reward = float(np.mean(log_rewards))
        se = float(np.std(log_rewards, ddof=1) / np.sqrt(len(log_rewards)))
        final_results[name] = {"mean_log_reward": mean_log_reward, "se": se, "per_rep": log_rewards}
        print(f"  {name:18s} mean_log_reward={mean_log_reward:.4f}  se={se:.4f}  "
              f"(eval took {time.time()-t0:.1f}s)", flush=True)

    pool.close()
    pool.join()

    print("\n=== SUMMARY ===")
    for name, r in final_results.items():
        print(f"  {name:18s} {r['mean_log_reward']:.4f} +/- {r['se']:.4f}")
    print(f"\n(historical CMA-ES training log reported best_log_reward in the 4.15-4.32 range "
          f"across generations 21-60, for reference)")

    with open(run_dir / "h6_comparison_results.json", "w") as f:
        json.dump(final_results, f, indent=2)
    print(f"\nwrote {run_dir / 'h6_comparison_results.json'}")


if __name__ == "__main__":
    main()
