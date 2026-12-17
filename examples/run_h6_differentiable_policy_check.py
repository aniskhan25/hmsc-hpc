"""Catalog entry H6 (docs/neural_hmsc_alternatives_exploration_2026-12-06.md):
does gradient-based training of the Lie-Jump move-selection policy
(`pyhmsc/neural/lie_jump_policy.py`) reach a better optimum than the
existing CMA-ES-trained policy (`runs/lie_jump_cmaes_training/
final_best_policy_params.npy`, log_reward ~4.2-4.3, per
`docs/lie_jump_cmaes_trained_policy_result_2026-10-05.md`)?

Archive check (2026-12-07) already established: the original policy
module is pure NumPy/SciPy with a hard discrete top-k selection and a
hard MH accept/reject sample -- there is no existing differentiable
objective to swap optimizers on. This script BUILDS one: a differentiable
one-step expected-squared-jump-distance (ESJD) surrogate, trained via
Adam on a batch of real, on-distribution states, with the SAME 75-param
architecture (`PARAM_DIM`, `unpack_params`) so the trained parameter
vector can be dropped into the UNCHANGED, exact, deployed
`composite_move_policy` for evaluation -- training method differs,
deployed code and its exactness guarantee do not change at all.

Three deliberate, explicitly documented simplifications versus the exact
deployed move (all affect only the TRAINING SIGNAL, never deployed
correctness, since evaluation always uses the real, unmodified
`composite_move_policy`):

1. Discrete pair/factor selection is relaxed from hard top-k to an exact
   EXPECTATION over the small enumerable set of candidates (nf=3 here,
   so 3 possible rotation pairs and 3 possible scaling factors) weighted
   by a softmax over the policy's own selection scores -- not a sampled
   relaxation (Gumbel-softmax), since full enumeration is cheap at this
   nf. This is the natural continuous relaxation of "pick the arg-top-k",
   not an approximation of acceptance/correctness.
2. The Hastings correction term (`log_q_reverse - log_q_forward`) is
   OMITTED from the training-time acceptance surrogate -- recomputing it
   requires evaluating the policy at the POST-move state, which is itself
   a function of the policy's own output, and differentiating through
   that second-order dependency is a materially bigger undertaking not
   justified for a first cheap test of the core hypothesis (does a
   gradient-trained policy reach a better optimum at all). The deployed
   move always computes the full exact correction regardless of how
   theta was trained, so this only affects training-signal fidelity, not
   correctness.
3. The scaling arm's selection score is trained using the SAME forward
   pass as the rotation arm (not recomputed on a simulated post-rotation
   state, as the deployed sequential code does) -- decouples the two arms
   for training tractability; the deployed move still runs them
   sequentially, exactly as before.

Fair-evaluation phase reuses the ORIGINAL CMA-ES training script's exact
fitness function (`_evaluate_candidate_replicate`, `_classical_sweep`,
real production updaters) verbatim, at the SAME scale/settings
(N_SITES=60, N_SPECIES=15, N_FACTORS=3, SHARED_BURNIN=1000,
TRAIN_SWEEPS=4000, N_EVAL=25, SEED_BASE matching the original run) --
comparing three theta vectors under identical conditions: the existing
CMA-ES-trained policy, the newly gradient-trained policy, and the
zero-weights heuristic baseline.
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[1]
_repo_root_str = str(REPO_ROOT)
sys.path = [p for p in sys.path if p != _repo_root_str]
sys.path.insert(0, _repo_root_str)

from pyhmsc.neural.lie_jump_policy import (  # noqa: E402
    PARAM_DIM, N_FACTOR_FEATURES, HIDDEN_UNITS, N_FACTOR_OUTPUTS,
    ANGLE_JITTER_SCALE, ANGLE_OFFSET_BOUND, SCALE_JITTER_SCALE, SCALE_OFFSET_BOUND,
    unpack_params, factor_features, get_iwg, solve_c_star,
)

import os

SMOKE = "--smoke" in sys.argv

N_SITES, N_SPECIES, N_FACTORS = 60, 15, 3
SHARED_BURNIN = 20 if SMOKE else 1000
TRAIN_SWEEPS = 30 if SMOKE else 4000
N_EVAL = 3 if SMOKE else 25
SEED_BASE = 99950001
SEED_SIMULATE = 99940001
OLD_RUN_DIR = Path(os.environ["OLD_RUN_DIR"]) if "OLD_RUN_DIR" in os.environ else REPO_ROOT / "runs" / "lie_jump_cmaes_training"
RUN_DIR = Path(os.environ["RUN_DIR"]) if "RUN_DIR" in os.environ else REPO_ROOT / "runs" / ("h6_smoke" if SMOKE else "h6_differentiable_policy_check")

SNAPSHOTS_PER_CHAIN = 2 if SMOKE else 5     # extra diversity, free (recorded during burn-in)
GRAD_TRAIN_STEPS = 50 if SMOKE else 3000
GRAD_LEARNING_RATE = 3e-3

PAIRS = [(0, 1), (0, 2), (1, 2)]   # all C(3,2) rotation pairs, nf=3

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


def compile_model(run_dir: Path) -> str:
    init_path_file = run_dir / "init_json_path.txt"
    if init_path_file.exists():
        return init_path_file.read_text().strip()
    import os
    import subprocess
    run_dir.mkdir(parents=True, exist_ok=True)
    compile_script = run_dir / "compile.py"
    compile_script.write_text(_COMPILE_SCRIPT)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, str(compile_script), str(run_dir)], cwd=REPO_ROOT, check=True, env=env)
    return init_path_file.read_text().strip()


# ---- worker-side state & fitness function, copied VERBATIM from
# examples/run_lie_jump_cmaes_training.py so the fair-evaluation phase
# uses the exact same measurement the CMA-ES run was scored with. ----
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


def _compute_burnin_with_snapshots(replicate_index):
    """Like the original script's _compute_burnin, but also returns a
    few intermediate state snapshots (free -- same sweeps, just saved
    along the way) for the gradient-training batch."""
    tf = _W["tf"]
    tf.random.set_seed(SEED_BASE + replicate_index)
    params = {k: (list(v) if isinstance(v, list) else v) for k, v in _W["initParList"][0].items()}
    snapshot_sweeps = set(
        int(SHARED_BURNIN * (i + 1) / (SNAPSHOTS_PER_CHAIN + 1)) for i in range(SNAPSHOTS_PER_CHAIN)
    )
    snapshots = []
    for sweep_idx in range(SHARED_BURNIN):
        params = _classical_sweep(params)
        if sweep_idx in snapshot_sweeps:
            snapshots.append({
                "Eta": np.array(params["Eta"][0]), "Lambda": np.array(params["Lambda"][0]),
                "Psi": np.array(params["Psi"][0]), "Delta": np.array(params["Delta"][0]),
                "AlphaInd": np.array(params["AlphaInd"][0]),
            })
    return replicate_index, params, snapshots


def _evaluate_candidate_replicate(args):
    theta_params, replicate_index, burnin_params = args
    from pyhmsc.neural.lie_jump_policy import composite_move_policy
    import tensorflow_probability as tfp
    tf = _W["tf"]

    tf.random.set_seed(SEED_BASE + replicate_index + 1_000_000)
    local_rng = np.random.default_rng(SEED_BASE + replicate_index + 2_000_000)
    params = {k: (list(v) if isinstance(v, list) else v) for k, v in burnin_params.items()}

    tau_series, delta_series = [], []
    for _ in range(TRAIN_SWEEPS):
        params = _classical_sweep(params)
        params = composite_move_policy(
            params, theta_params, local_rng, _W["iWg_full"],
            _W["n_sites"], _W["n_species"], _W["n_factors"],
        )
        Delta = np.asarray(params["Delta"][0]).reshape(-1)
        tau_series.append(np.cumprod(Delta).copy())
        delta_series.append(Delta.copy())
    tau_arr, delta_arr = np.array(tau_series), np.array(delta_series)

    log_rewards = []
    for h in [0, 1, 2]:
        ess = float(tfp.mcmc.effective_sample_size(tf.constant(tau_arr[:, h])).numpy())
        log_rewards.append(np.log(max(ess, 1e-6)))
    for h in [1, 2]:
        ess = float(tfp.mcmc.effective_sample_size(tf.constant(delta_arr[:, h])).numpy())
        log_rewards.append(np.log(max(ess, 1e-6)))
    return float(np.mean(log_rewards))


# ---- NEW: differentiable ESJD-surrogate training ----

def _precompute_training_tensors(states, iWg_full, n_sites, n_species):
    """For every sampled state, precompute everything needed for the
    closed-form target-ratio formulas (fixed, non-policy-dependent), and
    the 5-dim per-factor features (same function the deployed policy
    uses), as plain arrays ready to become TF constants."""
    n = len(states)
    nf = N_FACTORS
    exponent = n_sites - n_species

    feats = np.zeros((n, nf, N_FACTOR_FEATURES))
    old_q = np.zeros((n, len(PAIRS)))
    old_l = np.zeros((n, len(PAIRS)))
    e_pairs = np.zeros((n, len(PAIRS), 2, n_sites))
    l_pairs = np.zeros((n, len(PAIRS), 2, n_species))
    iWg_pairs = np.zeros((n, len(PAIRS), 2, n_sites, n_sites))
    psi_pairs = np.zeros((n, len(PAIRS), 2, n_species))
    tau_pairs = np.zeros((n, len(PAIRS), 2))
    A_h = np.zeros((n, nf))
    B_h = np.zeros((n, nf))
    t_star_old = np.zeros((n, nf))

    for i, st in enumerate(states):
        Eta, Lambda, Psi = st["Eta"], st["Lambda"], st["Psi"]
        alpha_ind = np.asarray(st["AlphaInd"]).reshape(-1)
        tau = np.cumprod(np.asarray(st["Delta"]).reshape(-1))
        feats[i] = np.stack([factor_features(h, Eta, Lambda, Psi, tau, alpha_ind, nf) for h in range(nf)])

        for p_idx, (h1, h2) in enumerate(PAIRS):
            e_h1, e_h2 = Eta[:, h1], Eta[:, h2]
            l_h1, l_h2 = Lambda[h1, :], Lambda[h2, :]
            iWg_h1, iWg_h2 = get_iwg(iWg_full, alpha_ind, h1), get_iwg(iWg_full, alpha_ind, h2)
            old_q[i, p_idx] = e_h1 @ iWg_h1 @ e_h1 + e_h2 @ iWg_h2 @ e_h2
            old_l[i, p_idx] = np.sum(Psi[h1, :] * tau[h1] * l_h1 ** 2) + np.sum(Psi[h2, :] * tau[h2] * l_h2 ** 2)
            e_pairs[i, p_idx, 0], e_pairs[i, p_idx, 1] = e_h1, e_h2
            l_pairs[i, p_idx, 0], l_pairs[i, p_idx, 1] = l_h1, l_h2
            iWg_pairs[i, p_idx, 0], iWg_pairs[i, p_idx, 1] = iWg_h1, iWg_h2
            psi_pairs[i, p_idx, 0], psi_pairs[i, p_idx, 1] = Psi[h1, :], Psi[h2, :]
            tau_pairs[i, p_idx, 0], tau_pairs[i, p_idx, 1] = tau[h1], tau[h2]

        for h in range(nf):
            iWg_h = get_iwg(iWg_full, alpha_ind, h)
            A_h[i, h] = max(float(Eta[:, h] @ iWg_h @ Eta[:, h]), 1e-8)
            B_h[i, h] = max(float(tau[h] * np.sum(Psi[h, :] * Lambda[h, :] ** 2)), 1e-8)
            t_star_old[i, h] = solve_c_star(A_h[i, h], B_h[i, h], n_sites, n_species)

    return dict(
        feats=feats, old_q=old_q, old_l=old_l, e_pairs=e_pairs, l_pairs=l_pairs,
        iWg_pairs=iWg_pairs, psi_pairs=psi_pairs, tau_pairs=tau_pairs,
        A_h=A_h, B_h=B_h, t_star_old=t_star_old, exponent=float(exponent),
    )


def _tf_const(x):
    return tf.constant(x, dtype=tf.float64)


def train_differentiable_policy(states, iWg_full, n_sites, n_species, seed):
    print(f"precomputing training tensors for {len(states)} sampled states...", flush=True)
    T = _precompute_training_tensors(states, iWg_full, n_sites, n_species)
    feats = _tf_const(T["feats"])                 # [n, nf, 5]
    old_q, old_l = _tf_const(T["old_q"]), _tf_const(T["old_l"])           # [n, 3]
    e_pairs, l_pairs = _tf_const(T["e_pairs"]), _tf_const(T["l_pairs"])   # [n,3,2,*]
    iWg_pairs = _tf_const(T["iWg_pairs"])          # [n,3,2,ns,ns]
    psi_pairs, tau_pairs = _tf_const(T["psi_pairs"]), _tf_const(T["tau_pairs"])
    A_h, B_h, t_star_old = _tf_const(T["A_h"]), _tf_const(T["B_h"]), _tf_const(T["t_star_old"])
    exponent = T["exponent"]

    rng = np.random.default_rng(seed)
    init_scale = 0.1
    W1 = tf.Variable(rng.normal(scale=init_scale, size=(N_FACTOR_FEATURES, HIDDEN_UNITS)))
    b1 = tf.Variable(np.zeros(HIDDEN_UNITS))
    W2 = tf.Variable(rng.normal(scale=init_scale, size=(HIDDEN_UNITS, N_FACTOR_OUTPUTS)))
    b2 = tf.Variable(np.zeros(N_FACTOR_OUTPUTS))
    trainable = [W1, b1, W2, b2]
    optimizer = tf.keras.optimizers.Adam(learning_rate=GRAD_LEARNING_RATE)

    def policy_forward(feats_batch):
        hidden = tf.tanh(tf.einsum("nhf,fd->nhd", feats_batch, W1) + b1)
        out = tf.einsum("nhd,do->nho", hidden, W2) + b2
        return out[..., 0], out[..., 1], out[..., 2]   # s, a, c  each [n, nf]

    def rotation_log_target_ratio(theta, p_idx):
        c, sn = tf.cos(theta), tf.sin(theta)             # [n]
        e1, e2 = e_pairs[:, p_idx, 0, :], e_pairs[:, p_idx, 1, :]
        l1, l2 = l_pairs[:, p_idx, 0, :], l_pairs[:, p_idx, 1, :]
        iW1, iW2 = iWg_pairs[:, p_idx, 0], iWg_pairs[:, p_idx, 1]
        psi1, psi2 = psi_pairs[:, p_idx, 0, :], psi_pairs[:, p_idx, 1, :]
        tau1, tau2 = tau_pairs[:, p_idx, 0], tau_pairs[:, p_idx, 1]
        c_, sn_ = c[:, None], sn[:, None]
        er1, er2 = c_ * e1 - sn_ * e2, sn_ * e1 + c_ * e2
        lr1, lr2 = c_ * l1 - sn_ * l2, sn_ * l1 + c_ * l2
        new_q = tf.einsum("ni,nij,nj->n", er1, iW1, er1) + tf.einsum("ni,nij,nj->n", er2, iW2, er2)
        new_l = tf.reduce_sum(psi1 * tau1[:, None] * lr1 ** 2, -1) + tf.reduce_sum(psi2 * tau2[:, None] * lr2 ** 2, -1)
        return -0.5 * (new_q - old_q[:, p_idx]) - 0.5 * (new_l - old_l[:, p_idx])

    def scaling_log_target_ratio(t, h):
        A, B = A_h[:, h], B_h[:, h]
        return (-0.5 * (tf.exp(2 * t) - 1) * A - 0.5 * (tf.exp(-2 * t) - 1) * B + exponent * t)

    @tf.function
    def train_step(epsilon_rot, epsilon_scale):
        with tf.GradientTape() as tape:
            s, a, c = policy_forward(feats)   # each [n, nf]

            rot_esjds = []
            pair_logits = []
            for p_idx, (h1, h2) in enumerate(PAIRS):
                mu = tf.tanh(a[:, h1] - a[:, h2]) * ANGLE_OFFSET_BOUND
                theta = mu + ANGLE_JITTER_SCALE * epsilon_rot[:, p_idx]
                log_ratio = rotation_log_target_ratio(theta, p_idx)
                accept_prob = tf.exp(tf.minimum(tf.zeros_like(log_ratio), log_ratio))
                rot_esjds.append(accept_prob * theta ** 2)
                pair_logits.append(s[:, h1] + s[:, h2])
            rot_esjds = tf.stack(rot_esjds, axis=1)       # [n, 3]
            pair_weights = tf.nn.softmax(tf.stack(pair_logits, axis=1), axis=1)
            expected_esjd_rot = tf.reduce_sum(pair_weights * rot_esjds, axis=1)   # [n]

            scale_esjds = []
            for h in range(N_FACTORS):
                mu = t_star_old[:, h] + tf.tanh(c[:, h]) * SCALE_OFFSET_BOUND
                t = mu + SCALE_JITTER_SCALE * epsilon_scale[:, h]
                log_ratio = scaling_log_target_ratio(t, h)
                accept_prob = tf.exp(tf.minimum(tf.zeros_like(log_ratio), log_ratio))
                scale_esjds.append(accept_prob * t ** 2)
            scale_esjds = tf.stack(scale_esjds, axis=1)   # [n, nf]
            factor_weights = tf.nn.softmax(s, axis=1)
            expected_esjd_scale = tf.reduce_sum(factor_weights * scale_esjds, axis=1)   # [n]

            loss = -tf.reduce_mean(expected_esjd_rot + expected_esjd_scale)
        grads = tape.gradient(loss, trainable)
        optimizer.apply_gradients(zip(grads, trainable))
        return loss

    n_states = feats.shape[0]
    for step in range(GRAD_TRAIN_STEPS):
        epsilon_rot = tf.constant(rng.normal(size=(n_states, len(PAIRS))))
        epsilon_scale = tf.constant(rng.normal(size=(n_states, N_FACTORS)))
        loss = train_step(epsilon_rot, epsilon_scale)
        if step % 500 == 0 or step == GRAD_TRAIN_STEPS - 1:
            print(f"  step {step}: loss={float(loss):.4f}", flush=True)

    theta_trained = np.concatenate([
        W1.numpy().ravel(), b1.numpy().ravel(), W2.numpy().ravel(), b2.numpy().ravel(),
    ])
    assert theta_trained.shape == (PARAM_DIM,)
    return theta_trained


def main():
    import multiprocessing as mp
    start_method = "fork" if sys.platform.startswith("linux") else "spawn"
    try:
        mp.set_start_method(start_method)
    except RuntimeError:
        pass

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    init_json_path = compile_model(RUN_DIR)
    print(f"compiled model: {init_json_path}", flush=True)

    n_workers = int(os.environ["N_WORKERS"]) if "N_WORKERS" in os.environ else max(1, (os.cpu_count() or 2) - 1)
    pool = mp.Pool(processes=n_workers, initializer=_worker_init,
                    initargs=(init_json_path, N_SITES, N_SPECIES, N_FACTORS))

    print(f"generating {N_EVAL} shared burn-in states + snapshots ({SHARED_BURNIN} sweeps each, "
          f"{n_workers} workers)...", flush=True)
    t0 = time.time()
    results = pool.map(_compute_burnin_with_snapshots, range(N_EVAL))
    burnins = {idx: p for idx, p, _ in results}
    all_snapshots = []
    for _, p, snaps in results:
        all_snapshots.extend(snaps)
        all_snapshots.append({k: np.array(p[k][0]) for k in ["Eta", "Lambda", "Psi", "Delta", "AlphaInd"]})
    print(f"burn-ins done in {time.time()-t0:.1f}s; {len(all_snapshots)} training states collected", flush=True)

    with open(RUN_DIR / "burnins.pkl", "wb") as f:
        pickle.dump(burnins, f)

    print("\n=== training differentiable-ESJD policy (gradient descent, Adam) ===", flush=True)
    t0 = time.time()
    from hmsc.utils.export_native_utils import load_native_params
    _, _, _, _, rLHyperparams_main, _, _ = load_native_params(init_json_path)
    iWg_full = np.asarray(rLHyperparams_main[0]["iWg"])

    theta_grad = train_differentiable_policy(all_snapshots, iWg_full, N_SITES, N_SPECIES, seed=SEED_BASE + 42)
    print(f"gradient training done in {time.time()-t0:.1f}s", flush=True)
    np.save(RUN_DIR / "grad_trained_policy_params.npy", theta_grad)

    print("\n=== fair evaluation: CMA-ES policy vs gradient-trained policy vs zero baseline ===", flush=True)
    cma_theta_path = OLD_RUN_DIR / "final_best_policy_params.npy"
    theta_cma = np.load(cma_theta_path)
    theta_zero = np.zeros(PARAM_DIM)

    candidates = {"cma_es_trained": theta_cma, "gradient_trained": theta_grad, "zero_baseline": theta_zero}
    final_results = {}
    for name, theta in candidates.items():
        t0 = time.time()
        tasks = [(theta, i, burnins[i]) for i in range(N_EVAL)]
        log_rewards = pool.map(_evaluate_candidate_replicate, tasks)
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

    import json
    with open(RUN_DIR / "h6_comparison_results.json", "w") as f:
        json.dump(final_results, f, indent=2)
    print(f"\nwrote {RUN_DIR / 'h6_comparison_results.json'}")


if __name__ == "__main__":
    main()
