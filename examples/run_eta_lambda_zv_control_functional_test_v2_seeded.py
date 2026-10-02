"""Corrected version of
`examples/run_eta_lambda_zv_control_functional_test.py` (the script
behind `docs/neural_zero_variance_control_functionals_cheap_test_result_2026-09-30.md`'s
"falsified, variance-reduction ratio 1.0014, tight CI [0.9988, 1.0034]"
conclusion), fixing the SAME class of bug found and corrected in
`docs/lie_jump_mcmc_efficiency_test_CORRECTION_2026-10-02.md`: the
original script never calls `tf.random.set_seed`, so every classical
Gibbs updater draws from TF's global, unseeded random state -- the
single chain it analyzed was one uncontrolled, irreproducible
realization, and its block-bootstrap CI only characterizes uncertainty
*within* that one arbitrary chain, not between independent chain
realizations.

**Fix**: explicit `tf.random.set_seed(...)` per replicate, `N`
independent replicates (each its own full chain + Tier-0 OLS fit +
held-out evaluation, exactly as the original script did once), and a
between-replicate mean + 95% CI of the variance-reduction ratio and
IAT ratio -- not a single chain's own internal bootstrap CI.

Same model scale (60 sites, 15 species, 3 factors, 1000 burn-in + 4000
retained sweeps), same Tier-0 mechanism (per-factor scalar Stein gain,
closed-form OLS on the first half, evaluated on the held-out second
half) as the original test.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

N_SITES = 60
N_SPECIES = 15
N_FACTORS = 3
SAMPLE_BURNIN = 1000
NUM_RETAINED = 4000
N_REPLICATES = 10
SEED_SIMULATE = 96100001
SEED_BASE = 96200001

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
from pyhmsc.neural.eta_lambda_oracle import eta_lambda_exact_conditional_log_target

out_dir = Path(sys.argv[1])
replicate_index = int(sys.argv[2])
init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)
dtype = np.float64
nf = {N_FACTORS}
n_sites = {N_SITES}
n_species = {N_SPECIES}
iWg_full = tf.constant(rLHyperparams[0]["iWg"], dtype=dtype)
detWg_full = tf.constant(rLHyperparams[0]["detWg"], dtype=dtype)

replicate_seed = {SEED_BASE} + replicate_index
# FIX: explicitly seed TF's global random state, consumed by every
# classical updater call below (previously unseeded).
tf.random.set_seed(replicate_seed)
rng = np.random.default_rng(replicate_seed)  # Hutchinson probes only

params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}

f_series = []
u_series = []

total_sweeps = {SAMPLE_BURNIN} + {NUM_RETAINED}
for n in range(total_sweeps):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)

    if n < {SAMPLE_BURNIN}:
        continue

    alpha_ind = params["AlphaInd"][0]
    iWg_at_alpha = tf.gather(iWg_full, alpha_ind)
    detWg_at_alpha = tf.gather(detWg_full, alpha_ind)
    Eta_t = tf.constant(params["Eta"][0], dtype=dtype)
    Lambda_t = tf.constant(params["Lambda"][0], dtype=dtype)
    Beta_t = tf.constant(params["Beta"], dtype=dtype)
    Z_t = tf.constant(params["Z"], dtype=dtype)
    iD_t = tf.constant(params["iD"], dtype=dtype)
    X_t = tf.constant(params["Xeff"], dtype=dtype)
    Psi_t = tf.constant(params["Psi"][0], dtype=dtype)
    Delta_t = tf.constant(params["Delta"][0], dtype=dtype)

    f_t = float(tf.reduce_sum(tf.square(Lambda_t)))
    f_series.append(f_t)

    Eta_v = tf.Variable(Eta_t[None, :, :])
    Lambda_v = tf.Variable(Lambda_t[None, :, :])

    def _log_target():
        return eta_lambda_exact_conditional_log_target(
            Eta_v, Lambda_v, Beta=Beta_t, Z=Z_t, iD=iD_t, X=X_t,
            iWg_at_alpha=iWg_at_alpha, detWg_at_alpha=detWg_at_alpha, Psi=Psi_t, Delta=Delta_t,
        )

    with tf.GradientTape() as tape0:
        tape0.watch([Eta_v, Lambda_v])
        log_target = _log_target()
    grad_eta, grad_lambda = tape0.gradient(log_target, [Eta_v, Lambda_v])
    grad_eta = grad_eta[0].numpy()
    grad_lambda = grad_lambda[0].numpy()

    u_h = []
    for h in range(nf):
        probe_eta = np.zeros((n_sites, nf), dtype=np.float64)
        probe_lambda = np.zeros((nf, n_species), dtype=np.float64)
        probe_eta[:, h] = rng.choice([-1.0, 1.0], size=n_sites)
        probe_lambda[h, :] = rng.choice([-1.0, 1.0], size=n_species)
        probe_eta_t = tf.constant(probe_eta[None, :, :], dtype=dtype)
        probe_lambda_t = tf.constant(probe_lambda[None, :, :], dtype=dtype)

        with tf.GradientTape() as outer:
            outer.watch([Eta_v, Lambda_v])
            with tf.GradientTape() as inner:
                inner.watch([Eta_v, Lambda_v])
                log_target_h = _log_target()
            g_eta, g_lambda = inner.gradient(log_target_h, [Eta_v, Lambda_v])
            directional = tf.reduce_sum(g_eta * probe_eta_t) + tf.reduce_sum(g_lambda * probe_lambda_t)
        hvp_eta, hvp_lambda = outer.gradient(directional, [Eta_v, Lambda_v])
        div_h = float(tf.reduce_sum(hvp_eta * probe_eta_t) + tf.reduce_sum(hvp_lambda * probe_lambda_t))

        score_sq_h = float(np.sum(grad_eta[:, h] ** 2) + np.sum(grad_lambda[h, :] ** 2))
        u_h.append(div_h + score_sq_h)
    u_series.append(u_h)

result = {{"f_series": f_series, "u_series": u_series}}
(out_dir / f"replicate_{{replicate_index}}.json").write_text(json.dumps(result))
print(f"replicate {{replicate_index}} done", flush=True)
"""


def _analyze_one_replicate(f_series, u_series):
    import numpy as np
    n = len(f_series)
    half = n // 2
    f_fit, f_eval = f_series[:half], f_series[half:]
    u_fit, u_eval = u_series[:half], u_series[half:]

    design_fit = np.column_stack([np.ones(half), u_fit])
    coeffs, *_ = np.linalg.lstsq(design_fit, f_fit, rcond=None)
    c_hat = coeffs[0]

    design_eval = np.column_stack([np.ones(len(f_eval)), u_eval])
    sg_eval = design_eval @ coeffs
    corrected_eval = f_eval - (sg_eval - c_hat)
    raw_var = float(np.var(f_eval))
    corrected_var = float(np.var(corrected_eval))
    variance_ratio = corrected_var / raw_var

    def _iat(series):
        c = series - series.mean()
        v = float(np.var(series))
        m = min(500, len(series) // 4)
        a = np.array([float(np.dot(c[:len(c) - lag], c[lag:]) / len(c)) if lag > 0 else v
                       for lag in range(m + 1)]) / (v + 1e-12)
        return 1.0 + 2.0 * float(np.sum(a[1:]))

    iat_raw = _iat(f_eval)
    iat_corrected = _iat(corrected_eval)
    return variance_ratio, iat_corrected / iat_raw


def main() -> None:
    import os
    import tempfile
    import numpy as np

    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + child_env.get("PYTHONPATH", "")

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_script_path = out_dir / "compile.py"
        compile_script_path.write_text(_COMPILE_SCRIPT)

        print("compiling HmscModel once (subprocess, shared across all replicates)...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True, env=child_env,
        )

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT)

        replicate_results = []
        for rep in range(N_REPLICATES):
            print(f"\nreplicate {rep+1}/{N_REPLICATES} ({SAMPLE_BURNIN} burn-in + "
                  f"{NUM_RETAINED} sweeps, subprocess, seeded)...", flush=True)
            subprocess.run(
                [sys.executable, str(run_script_path), str(out_dir), str(rep)],
                cwd=REPO_ROOT, check=True, env=child_env,
            )
            replicate_results.append(json.loads((out_dir / f"replicate_{rep}.json").read_text()))

    variance_ratios, iat_ratios = [], []
    for r in replicate_results:
        f_series = np.array(r["f_series"])
        u_series = np.array(r["u_series"])
        vr, ir = _analyze_one_replicate(f_series, u_series)
        variance_ratios.append(vr)
        iat_ratios.append(ir)
    variance_ratios = np.array(variance_ratios)
    iat_ratios = np.array(iat_ratios)

    def _mean_ci(x):
        mean = x.mean()
        se = x.std(ddof=1) / np.sqrt(len(x))
        return mean, mean - 1.96 * se, mean + 1.96 * se

    vr_mean, vr_lo, vr_hi = _mean_ci(variance_ratios)
    iat_mean, iat_lo, iat_hi = _mean_ci(iat_ratios)

    print("\n=== PROPERLY SEEDED, REPLICATED RESULT ===")
    print(f"variance-reduction ratios across {N_REPLICATES} reps: {np.round(variance_ratios, 4).tolist()}")
    print(f"  mean={vr_mean:.4f}  95% CI=[{vr_lo:.4f}, {vr_hi:.4f}]")
    print(f"IAT ratios across {N_REPLICATES} reps: {np.round(iat_ratios, 4).tolist()}")
    print(f"  mean={iat_mean:.4f}  95% CI=[{iat_lo:.4f}, {iat_hi:.4f}]")

    print("\n=== COMPARISON TO THE ORIGINAL (UNSEEDED, SINGLE-CHAIN) CONCLUSION ===")
    print("Original run_eta_lambda_zv_control_functional_test.py (unseeded, N=1 chain): "
          "variance-reduction ratio = 1.0014, block-bootstrap 90% CI [0.9988, 1.0034]")
    print(f"This corrected, seeded, N={N_REPLICATES}-replicate result: "
          f"mean={vr_mean:.4f}, 95% CI=[{vr_lo:.4f}, {vr_hi:.4f}]")
    if vr_lo <= 1.0 <= vr_hi:
        print("CI includes 1.0: confirms a null result (no variance reduction) -- "
              "consistent with the original conclusion, now on firmer ground (between-chain replication, "
              "not just within-chain bootstrap).")
    elif vr_hi < 1.0:
        print("CI excludes 1.0 on the IMPROVEMENT side (ratio < 1.0 means variance reduced) -- "
              "the original conclusion was wrong in direction; this shows a real effect the original "
              "single-chain analysis missed.")
    else:
        print("CI excludes 1.0 on the WORSENING side -- the control variate makes things worse, "
              "a different conclusion from the original null result.")


if __name__ == "__main__":
    main()
