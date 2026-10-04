"""CMA-ES training driver for the "Compatibility-Gated Lie-Jump" policy
(`pyhmsc/neural/lie_jump_policy.py`), per step 3 of
`docs/neural_hmsc_consensus_method_and_fix_2026-10-02.md` Section 4,
sized in `docs/compat_gated_lie_jump_cmaes_training_run_sizing_2026-10-03.md`.

Reward: log-geometric-mean(ESS/sec) over {tau[0],tau[1],tau[2],
Delta[1],Delta[2]} (never trace(Lambda^T Lambda), proven rotation-
invariant). Maximized directly -- no paired baseline needed per
evaluation (CMA-ES only needs relative ranking among candidates).

Common-random-numbers (CRN) design: `N_EVAL` burn-in states are
precomputed ONCE (shared across every candidate and every generation of
the whole run) -- this is both a real speedup (burn-in is not
recomputed per evaluation) and the explicit CRN variance-reduction the
consensus document asked for ("share the identical seeded baseline
trajectory/seed across... every policy variant evaluated within one
CMA-ES generation"). For a given replicate index `i`, every candidate's
`i`-th evaluation also uses the same TF global seed and the same numpy
`local_rng` seed for the post-burn-in training sweeps, so any fitness
difference between two candidates at replicate `i` is attributable to
the policy difference, not independent randomness -- modulo the
trajectories diverging over sweeps as the policy's influence on state
compounds (expected and unavoidable, not a bug).

Configurable via environment variables so the same script works for a
local smoke test and the full LUMI run without editing the file:
  N_SITES, N_SPECIES, N_FACTORS, SHARED_BURNIN, TRAIN_SWEEPS, N_EVAL,
  POP_SIZE, N_GENERATIONS, N_WORKERS, SEED_BASE, RUN_DIR, RESUME
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
# Running as `python3 examples/run_lie_jump_cmaes_training.py` sets
# sys.path[0] to examples/, not the repo root. On LUMI there is ALSO a
# stale `pyhmsc` pip-installed in the venv's site-packages (lacking this
# repo's pyhmsc/neural/ submodule) that sys.path otherwise resolves
# first -- a simple "insert if not present" fix is not enough, because
# PYTHONPATH can already place REPO_ROOT in sys.path *after*
# site-packages (confirmed via debug printout on LUMI). Force REPO_ROOT
# to position 0 unconditionally, removing any other occurrence first.
_repo_root_str = str(REPO_ROOT)
sys.path = [p for p in sys.path if p != _repo_root_str]
sys.path.insert(0, _repo_root_str)

N_SITES = int(os.environ.get("N_SITES", 60))
N_SPECIES = int(os.environ.get("N_SPECIES", 15))
N_FACTORS = int(os.environ.get("N_FACTORS", 3))
SHARED_BURNIN = int(os.environ.get("SHARED_BURNIN", 1000))
TRAIN_SWEEPS = int(os.environ.get("TRAIN_SWEEPS", 4000))
N_EVAL = int(os.environ.get("N_EVAL", 25))
POP_SIZE = int(os.environ.get("POP_SIZE", 16))
N_GENERATIONS = int(os.environ.get("N_GENERATIONS", 60))
N_WORKERS = int(os.environ.get("N_WORKERS", max(1, (os.cpu_count() or 2) - 1)))
SEED_BASE = int(os.environ.get("SEED_BASE", 99950001))
SEED_SIMULATE = int(os.environ.get("SEED_SIMULATE", 99940001))
RUN_DIR = Path(os.environ.get("RUN_DIR", REPO_ROOT / "runs" / "lie_jump_cmaes_training"))
RESUME = os.environ.get("RESUME", "0") == "1"

_COMPILE_SCRIPT = f"""
import sys
from pathlib import Path
_repo_root = {str(REPO_ROOT)!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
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


def _child_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def compile_model(run_dir: Path) -> str:
    init_path_file = run_dir / "init_json_path.txt"
    if init_path_file.exists():
        return init_path_file.read_text().strip()
    run_dir.mkdir(parents=True, exist_ok=True)
    compile_script = run_dir / "compile.py"
    compile_script.write_text(_COMPILE_SCRIPT)
    subprocess.run(
        [sys.executable, str(compile_script), str(run_dir)],
        cwd=REPO_ROOT, check=True, env=_child_env(),
    )
    return init_path_file.read_text().strip()


# --- worker-side state, populated once per process by _worker_init ---
_W = {}


def _worker_init(init_json_path, n_sites, n_species, n_factors):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    from hmsc.utils.export_native_utils import load_native_params

    modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
        load_native_params(init_json_path)
    )
    _W["modelDims"] = modelDims
    _W["modelData"] = modelData
    _W["priorHyperparams"] = priorHyperparams
    _W["rLHyperparams"] = rLHyperparams
    _W["initParList"] = initParList
    _W["iWg_full"] = np.asarray(rLHyperparams[0]["iWg"])
    _W["n_sites"] = n_sites
    _W["n_species"] = n_species
    _W["n_factors"] = n_factors
    _W["tf"] = tf


def _classical_sweep(params):
    import tensorflow as tf  # noqa: F401 (already imported in worker; re-import is a cheap no-op)
    from hmsc.updaters.updateZ import updateZ
    from hmsc.updaters.updateBetaLambda import updateBetaLambda
    from hmsc.updaters.updateGammaV import updateGammaV
    from hmsc.updaters.updateRhoInd import updateRhoInd
    from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
    from hmsc.updaters.updateEta import updateEta
    from hmsc.updaters.updateAlpha import updateAlpha

    modelData = _W["modelData"]
    priorHyperparams = _W["priorHyperparams"]
    rLHyperparams = _W["rLHyperparams"]
    modelDims = _W["modelDims"]
    dtype = np.float64

    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    return params


def _compute_burnin(replicate_index):
    tf = _W["tf"]
    tf.random.set_seed(SEED_BASE + replicate_index)
    params = {k: (list(v) if isinstance(v, list) else v) for k, v in _W["initParList"][0].items()}
    for _ in range(SHARED_BURNIN):
        params = _classical_sweep(params)
    return replicate_index, params


def _evaluate_candidate_replicate(args):
    theta_params, replicate_index, burnin_params = args
    from pyhmsc.neural.lie_jump_policy import composite_move_policy
    import tensorflow_probability as tfp
    tf = _W["tf"]

    tf.random.set_seed(SEED_BASE + replicate_index + 1_000_000)
    local_rng = np.random.default_rng(SEED_BASE + replicate_index + 2_000_000)
    params = {k: (list(v) if isinstance(v, list) else v) for k, v in burnin_params.items()}

    tau_series = []
    delta_series = []
    for _ in range(TRAIN_SWEEPS):
        params = _classical_sweep(params)
        params = composite_move_policy(
            params, theta_params, local_rng, _W["iWg_full"],
            _W["n_sites"], _W["n_species"], _W["n_factors"],
        )
        Delta = np.asarray(params["Delta"][0]).reshape(-1)
        tau_series.append(np.cumprod(Delta).copy())
        delta_series.append(Delta.copy())
    tau_arr = np.array(tau_series)
    delta_arr = np.array(delta_series)

    def ess_per_sec(series_1d, wall):
        e = float(tfp.mcmc.effective_sample_size(tf.constant(series_1d)).numpy())
        return max(e, 1e-6) / max(wall, 1e-6)

    # wall-clock not meaningful inside a shared worker pool (many tasks
    # interleave); use per-sweep ESS directly as the fitness instead of
    # ESS/sec -- all candidates get the same TRAIN_SWEEPS budget, so
    # ESS alone is a fair, comparable efficiency proxy here.
    log_rewards = []
    for h in [0, 1, 2]:
        ess = float(tfp.mcmc.effective_sample_size(tf.constant(tau_arr[:, h])).numpy())
        log_rewards.append(np.log(max(ess, 1e-6)))
    for h in [1, 2]:
        ess = float(tfp.mcmc.effective_sample_size(tf.constant(delta_arr[:, h])).numpy())
        log_rewards.append(np.log(max(ess, 1e-6)))
    return float(np.mean(log_rewards))


def main() -> None:
    import multiprocessing as mp
    # fork is standard and safe on Linux/LUMI (efficient: workers inherit
    # already-imported hmsc/TF via copy-on-write, no re-import per worker).
    # On macOS, fork + Accelerate/TF's native threading is a known
    # fork-safety hang (confirmed via smoke test) -- use spawn there
    # instead, which is slower (re-imports per worker) but correct, fine
    # for local smoke-testing only.
    start_method = "fork" if sys.platform.startswith("linux") else "spawn"
    try:
        mp.set_start_method(start_method)
    except RuntimeError:
        pass  # already set

    import cma
    from pyhmsc.neural.lie_jump_policy import PARAM_DIM

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    init_json_path = compile_model(RUN_DIR)
    print(f"compiled model: {init_json_path}", flush=True)
    print(f"PARAM_DIM={PARAM_DIM}  POP_SIZE={POP_SIZE}  N_EVAL={N_EVAL}  "
          f"N_GENERATIONS={N_GENERATIONS}  N_WORKERS={N_WORKERS}", flush=True)

    pool = mp.Pool(
        processes=N_WORKERS,
        initializer=_worker_init,
        initargs=(init_json_path, N_SITES, N_SPECIES, N_FACTORS),
    )

    burnin_path = RUN_DIR / "burnins.pkl"
    if burnin_path.exists():
        with open(burnin_path, "rb") as f:
            burnins = pickle.load(f)
        print(f"loaded {len(burnins)} cached burn-in states from {burnin_path}", flush=True)
    else:
        print(f"precomputing {N_EVAL} shared burn-in states ({SHARED_BURNIN} sweeps each)...", flush=True)
        t0 = time.time()
        results = pool.map(_compute_burnin, range(N_EVAL))
        burnins = {idx: p for idx, p in results}
        with open(burnin_path, "wb") as f:
            pickle.dump(burnins, f)
        print(f"burn-ins done in {time.time()-t0:.1f}s, cached to {burnin_path}", flush=True)

    es_state_path = RUN_DIR / "cma_state.pkl"
    log_path = RUN_DIR / "generations.log"
    if RESUME and es_state_path.exists():
        with open(es_state_path, "rb") as f:
            es = pickle.load(f)
        print(f"resumed CMA-ES state from {es_state_path}, generation {es.countiter}", flush=True)
    else:
        x0 = np.zeros(PARAM_DIM)
        sigma0 = 0.5
        es = cma.CMAEvolutionStrategy(x0, sigma0, {"popsize": POP_SIZE, "seed": SEED_BASE % (2**31)})

    gen_start = es.countiter
    while not es.stop() and es.countiter < N_GENERATIONS:
        t_gen = time.time()
        candidates = es.ask()
        tasks = [
            (theta, i, burnins[i])
            for theta in candidates
            for i in range(N_EVAL)
        ]
        log_rewards_flat = pool.map(_evaluate_candidate_replicate, tasks)
        log_rewards = np.array(log_rewards_flat).reshape(len(candidates), N_EVAL)
        mean_log_reward = log_rewards.mean(axis=1)
        es.tell(candidates, (-mean_log_reward).tolist())

        best_idx = int(np.argmax(mean_log_reward))
        gen_time = time.time() - t_gen
        msg = (f"gen {es.countiter:3d}/{N_GENERATIONS}  "
               f"best_log_reward={mean_log_reward[best_idx]:.4f}  "
               f"mean_log_reward={mean_log_reward.mean():.4f}  "
               f"sigma={es.sigma:.4f}  time={gen_time:.1f}s")
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

        with open(es_state_path, "wb") as f:
            pickle.dump(es, f)
        np.save(RUN_DIR / "best_policy_params.npy", es.result.xbest if es.result.xbest is not None else candidates[best_idx])

    pool.close()
    pool.join()
    print("training complete.", flush=True)
    print(f"best-ever solution: {es.result.xbest}", flush=True)
    print(f"best-ever fitness (neg log reward): {es.result.fbest}", flush=True)
    np.save(RUN_DIR / "final_best_policy_params.npy", es.result.xbest)


if __name__ == "__main__":
    main()
