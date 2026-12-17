"""Catalog entry J1 (docs/neural_hmsc_alternatives_exploration_2026-12-06.md):
does a learned (deep-kernel) spatial covariance improve posterior
recovery over the production isotropic kernel, on data with genuine
non-stationary spatial structure a single global alpha cannot represent?

Per J1's own cheap test: freeze theta from a quick fit on synthetic data
with known non-stationary structure, plug the learned kernel into the
UNCHANGED exact Eta Gibbs conditional, and compare truth recovery against
the isotropic kernel. No sampler redesign, no joint inference of theta.

Data-generating process: a non-stationary covariance whose local range
varies across the spatial domain (geometric-mean-of-local-ranges
construction, a standard valid/PSD non-stationary covariance in spatial
statistics: K(s_i,s_j) = exp(-dist(s_i,s_j) / sqrt(range(s_i)*range(s_j))),
range(x) linear in the x-coordinate). A single isotropic
exp(-dist/alpha) kernel, however alpha is chosen, cannot represent this.

Learned kernel (deep-kernel-learning style, PSD by construction): a small
feature network phi(x,y) -> R^d, kernel k_theta(s_i,s_j) =
exp(-||phi(s_i)-phi(s_j)||^2 / (2 ell^2)) -- an RBF kernel on learned
features, which is a valid PSD kernel for ANY phi. Theta (phi's weights
and ell) is fit ONCE, offline, by regressing k_theta against the known
true covariance at the actual deployment site coordinates (the most
favorable, idealized version of an empirical-Bayes fit -- isolates "does
a correctly-shaped kernel help" from "can we practically learn the
mapping", appropriately scoped for a cheap test).

Deployment: the learned, FROZEN kernel is plugged into
hmsc/updaters/updateEta.py's existing modelSpatialFull function completely
UNCHANGED, as a single-candidate alpha grid (AlphaInd fixed at 0,
updateAlpha never called for this random level) -- "no sampler change, no
MCMC design work", per J1's own description. Arm A (isotropic) uses the
model's own normal, production, multi-candidate alpha grid with
updateAlpha called every sweep, exactly as today.

Recovery metric: posterior-mean species-association matrix
(Lambda^T Lambda, rotation-invariant) correlation against the known truth
association, the same metric used throughout this project's
generative-neural-hmsc / diffusion-SBI closed results.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[1]
_repo_root_str = str(REPO_ROOT)
sys.path = [p for p in sys.path if p != _repo_root_str]
sys.path.insert(0, _repo_root_str)

SMOKE = "--smoke" in sys.argv

N_SITES, N_SPECIES, N_FACTORS = 60, 15, 3
SEED_DATA = 71100001
RANGE_MIN, RANGE_MAX = 0.08, 0.5     # true local range varies by this much across the domain
BETA_SCALE = 0.25
LAMBDA_SCALE = 1.0

KERNEL_FEATURE_DIM = 4
KERNEL_TRAIN_STEPS = 20 if SMOKE else 800

BURNIN = 20 if SMOKE else 300
RETAINED = 15 if SMOKE else 1200
N_REPLICATES = 1 if SMOKE else 3
BASE_RNG_SEED = 7110000


def _true_nonstationary_covariance(coords):
    n = coords.shape[0]
    x = coords[:, 0]
    local_range = RANGE_MIN + (RANGE_MAX - RANGE_MIN) * x
    d = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))
    range_geom_mean = np.sqrt(local_range[:, None] * local_range[None, :])
    K = np.exp(-d / range_geom_mean)
    return K + np.eye(n) * 1e-6


def _simulate_nonstationary_dataset(n_sites, n_species, n_factors, seed):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, 1, size=(n_sites, 2))
    K_true = _true_nonstationary_covariance(coords)

    x1 = rng.normal(size=n_sites)
    x2 = rng.normal(size=n_sites)
    X = np.column_stack([x1, x2])
    design = np.column_stack([np.ones(n_sites), x1, x2])

    eta_cols = []
    L = np.linalg.cholesky(K_true)
    for _ in range(n_factors):
        z = rng.normal(size=n_sites)
        latent = L @ z
        latent = (latent - latent.mean()) / max(latent.std(ddof=1), 1e-12)
        eta_cols.append(latent)
    Eta_true = np.column_stack(eta_cols)
    Lambda_true = rng.normal(scale=LAMBDA_SCALE, size=(n_factors, n_species))
    Beta_true = rng.normal(scale=BETA_SCALE, size=(3, n_species))

    linear = design @ Beta_true + Eta_true @ Lambda_true
    from scipy.special import ndtr
    Y = rng.binomial(1, ndtr(linear))

    site_names = [f"site_{i:04d}" for i in range(n_sites)]
    species_names = [f"sp{i+1}" for i in range(n_species)]
    import pandas as pd
    Y_df = pd.DataFrame(Y, index=site_names, columns=species_names)
    X_df = pd.DataFrame({"x1": x1, "x2": x2}, index=site_names)
    study_design = pd.DataFrame(
        {"plot": site_names, "xcoord": coords[:, 0], "ycoord": coords[:, 1]}, index=site_names
    )
    truth_association = np.einsum("hs,ht->st", Lambda_true, Lambda_true)
    return dict(Y=Y_df, X=X_df, study_design=study_design, coords=coords,
                K_true=K_true, truth_association=truth_association)


def _fit_learned_kernel(coords, K_true, seed):
    rng = np.random.default_rng(seed)
    n = coords.shape[0]
    coords_tf = tf.constant(coords, dtype=tf.float64)
    K_true_tf = tf.constant(K_true, dtype=tf.float64)

    W1 = tf.Variable(rng.normal(scale=0.5, size=(2, 16)))
    b1 = tf.Variable(np.zeros(16))
    W2 = tf.Variable(rng.normal(scale=0.5, size=(16, KERNEL_FEATURE_DIM)))
    b2 = tf.Variable(np.zeros(KERNEL_FEATURE_DIM))
    log_ell = tf.Variable(0.0, dtype=tf.float64)
    trainable = [W1, b1, W2, b2, log_ell]
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-2)

    @tf.function
    def train_step():
        with tf.GradientTape() as tape:
            hidden = tf.tanh(tf.matmul(coords_tf, W1) + b1)
            phi = tf.matmul(hidden, W2) + b2
            sq_dist = tf.reduce_sum((phi[:, None, :] - phi[None, :, :]) ** 2, axis=-1)
            ell2 = tf.exp(2 * log_ell)
            K_learned = tf.exp(-sq_dist / (2 * ell2))
            loss = tf.reduce_mean((K_learned - K_true_tf) ** 2)
        grads = tape.gradient(loss, trainable)
        optimizer.apply_gradients(zip(grads, trainable))
        return loss

    for step in range(KERNEL_TRAIN_STEPS):
        loss = train_step()
        if step % 200 == 0 or step == KERNEL_TRAIN_STEPS - 1:
            print(f"  kernel fit step {step}: mse={float(loss):.5f}", flush=True)

    hidden = tf.tanh(tf.matmul(coords_tf, W1) + b1)
    phi = (tf.matmul(hidden, W2) + b2).numpy()
    ell2 = float(tf.exp(2 * log_ell))
    sq_dist = ((phi[:, None, :] - phi[None, :, :]) ** 2).sum(-1)
    K_learned = np.exp(-sq_dist / (2 * ell2)) + np.eye(n) * 1e-6
    return K_learned


_COMPILE_SCRIPT = """
import sys, pickle
_repo_root = {repo_root!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
from pathlib import Path
from pyhmsc import HmscModel

out_dir = Path(sys.argv[1])
with open(out_dir / "dataset.pkl", "rb") as f:
    dataset = pickle.load(f)

model = HmscModel(
    Y=dataset["Y"], X=dataset["X"], x_formula="~ x1 + x2", distr="probit",
    study_design=dataset["study_design"],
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
""".format(repo_root=str(REPO_ROOT), n_factors=N_FACTORS)

_RUN_SCRIPT = """
import sys, json, pickle
_repo_root = {repo_root!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
import numpy as np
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

init_json_path = sys.argv[1]
arm = sys.argv[2]           # "isotropic" or "learned"
n_burnin = int(sys.argv[3])
n_retained = int(sys.argv[4])
rng_seed = int(sys.argv[5])
out_path = sys.argv[6]
learned_iwg_path = sys.argv[7] if len(sys.argv) > 7 else None
dtype = np.float64

import tensorflow as tf
tf.random.set_seed(rng_seed)

(modelDims, modelData, priorHyperparams, modelHyperparams,
 rLHyperparams, initParList, nChainsTotal) = load_params(init_json_path, dtype)
params = dict(initParList[0])

rLHyperparams = [dict(r) for r in rLHyperparams]
if arm == "learned":
    with open(learned_iwg_path, "rb") as f:
        iWg_learned, detWg_learned = pickle.load(f)
    rLHyperparams[0]["iWg"] = tf.constant(iWg_learned[None, :, :], dtype=dtype)
    rLHyperparams[0]["detWg"] = tf.constant(np.array([detWg_learned]), dtype=dtype)
    rLHyperparams[0]["alphapw"] = np.array([[0.0, 1.0]])
    params["AlphaInd"] = [tf.zeros_like(a) for a in params["AlphaInd"]]

params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)

lambda_mean_accum = None
n_accum = 0
total_sweeps = n_burnin + n_retained
for n in range(total_sweeps):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Beta"], params["Eta"] = updateBetaEta(params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    if arm == "isotropic":
        params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    params["sigma"] = updateSigma(params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)

    if n >= n_burnin:
        Lambda0 = np.asarray(params["Lambda"][0])
        assoc = np.einsum("hs,ht->st", Lambda0, Lambda0)
        lambda_mean_accum = assoc if lambda_mean_accum is None else lambda_mean_accum + assoc
        n_accum += 1

mean_association = (lambda_mean_accum / n_accum).tolist()
with open(out_path, "w") as f:
    json.dump({{"mean_association": mean_association}}, f)
"""


def _run(cmd, cwd):
    result = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    return result


def main():
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        print("generating non-stationary synthetic dataset...", flush=True)
        dataset = _simulate_nonstationary_dataset(N_SITES, N_SPECIES, N_FACTORS, SEED_DATA)

        import pickle
        with open(out_dir / "dataset.pkl", "wb") as f:
            pickle.dump({"Y": dataset["Y"], "X": dataset["X"], "study_design": dataset["study_design"]}, f)

        compile_script_path = out_dir / "compile.py"
        compile_script_path.write_text(_COMPILE_SCRIPT)
        print("compiling model (production isotropic alpha grid)...", flush=True)
        _run([sys.executable, str(compile_script_path), str(out_dir)], REPO_ROOT)
        init_json_path = (out_dir / "init_json_path.txt").read_text().strip()

        print("\nfitting learned (deep-kernel) covariance to the known true "
              "non-stationary covariance...", flush=True)
        K_learned = _fit_learned_kernel(dataset["coords"], dataset["K_true"], seed=BASE_RNG_SEED)
        iWg_learned = np.linalg.inv(K_learned)
        sign, logdet = np.linalg.slogdet(K_learned)
        assert sign > 0
        with open(out_dir / "learned_iwg.pkl", "wb") as f:
            pickle.dump((iWg_learned, logdet), f)

        best_isotropic_fit = np.linalg.norm(
            np.exp(-np.sqrt(((dataset["coords"][:, None, :] - dataset["coords"][None, :, :]) ** 2).sum(-1))
                   / RANGE_MIN) - dataset["K_true"]
        )
        learned_fit = np.linalg.norm(K_learned - dataset["K_true"])
        print(f"  Frobenius fit error -- learned kernel: {learned_fit:.3f}  "
              f"(for reference, a short-range isotropic guess: {best_isotropic_fit:.3f})", flush=True)

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT.format(repo_root=str(REPO_ROOT)))

        results = {"isotropic": [], "learned": []}
        for rep in range(N_REPLICATES):
            seed = BASE_RNG_SEED + 1000 * (rep + 1)
            for arm in ["isotropic", "learned"]:
                out_path = out_dir / f"{arm}_{rep}.json"
                print(f"replicate {rep}: running {arm} arm ({BURNIN}+{RETAINED} sweeps)...", flush=True)
                cmd = [sys.executable, str(run_script_path), init_json_path, arm,
                       str(BURNIN), str(RETAINED), str(seed), str(out_path)]
                if arm == "learned":
                    cmd.append(str(out_dir / "learned_iwg.pkl"))
                _run(cmd, REPO_ROOT)
                import json
                with open(out_path) as f:
                    mean_assoc = np.array(json.load(f)["mean_association"])
                truth = dataset["truth_association"]
                corr = np.corrcoef(mean_assoc.ravel(), truth.ravel())[0, 1]
                results[arm].append(corr)
                print(f"  {arm} arm truth-association correlation: {corr:.4f}", flush=True)

    print("\n=== SUMMARY: posterior-mean association-vs-truth correlation ===")
    for arm in ["isotropic", "learned"]:
        vals = np.array(results[arm])
        print(f"  {arm:10s} {np.round(vals, 4).tolist()}  mean={vals.mean():.4f}")
    diff = np.array(results["learned"]) - np.array(results["isotropic"])
    print(f"\nlearned - isotropic per-replicate diff: {np.round(diff, 4).tolist()}  "
          f"mean={diff.mean():.4f}")


if __name__ == "__main__":
    main()
