"""Cheap first test for the tournament-winning proposal (see
`docs/neural_zero_variance_control_functionals_proposal_2026-09-30.md`,
Section 5: "Test 0" and "Test 1"): does a Stein-identity zero-variance
control variate, built from the already-known exact score of HMSC's
Eta/Lambda conditional, meaningfully reduce the variance/integrated
autocorrelation time of the identified association functional
f_t = trace(Lambda_t^T Lambda_t), when fit on real classical-Gibbs
chain draws?

No network is built here -- this is Tier 0 (one scalar gain per
factor, fit by closed-form OLS), exactly as the proposal specifies must
be validated before any Tier-1 (neural, species/site-indexed) upgrade
is attempted.

**Why a fresh chain, not existing LUMI data.** The proposal's own Test
0 suggests reusing attempt 5's 360,000-sweep chains; a quick check
found no raw per-sweep Eta/Lambda/Beta/Z/Psi/Delta/AlphaInd trace
saved anywhere reusable (that protocol's own `samples` dict never
included Z, and its saved artifacts are gate/summary results, not full
per-sweep traces). Regenerating a fresh, moderate-scale chain locally
is cheap (existing, unmodified classical updaters; a few minutes) and
avoids depending on unavailable remote data -- consistent with how
every other cheap test in this project's history was actually run.

**Why a hand-rolled classical loop, not `run_augmented_gibbs_sampler`
with no move.** That function (part of the now-closed
`neural_hmsc_eta_lambda_hmc_v0_1`/`..._joint_proposal_v0_1` protocols)
exactly reproduces classical Gibbs when no move is requested, but its
`samples` dict does not save `Z` per sweep (needed here to recompute
the exact score at each retained sweep) -- modifying that file would
violate this project's "don't modify closed-protocol code" discipline.
This script instead calls the same underlying classical updaters
directly, in the same order, unmodified -- a fresh, non-invasive
caller, not an edit to existing code.

**Divergence estimation.** `Sg_phi(theta_t) = div(g_phi)(theta_t) +
g_phi(theta_t) . s_t`, with `g_phi[:,h] = a[h] * s_t[:,h]` (Tier 0:
`a[h]` a constant per factor). Since `div(g_phi[:,h]) = a[h] *
div(s_t[:,h])` = `a[h] * tr(Hessian_hh)`, and computing the exact
per-factor Hessian trace would cost `O(n_sites + n_species)` extra
backward passes per sweep, this uses a single-probe Hutchinson
estimator per factor per sweep instead (a probe vector, Rademacher on
factor h's own coordinates and zero elsewhere, gives an unbiased
estimate of `tr(Hessian_hh)` via one Hessian-vector product) -- noisier
per-sweep than the exact trace, but unbiased, and cheap enough to use
thousands of sweeps to average out the added noise.

Runs via two subprocesses (compile, then run+analyze) -- the
established macOS/ARM64-safe pattern for this whole `pyhmsc.neural`
family (see `tests/test_neural_hmsc_eta_lambda_augmented_sampler_hmc.py`):
in-process `HmscModel.compile()` followed by later Wishart sampling in
the same process has caused real hangs on this platform before.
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
SEED_SIMULATE = 96000001
SEED_COMPILE = 96000002
SEED_SAMPLER = 96000003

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
init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)
dtype = np.float64
params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}

iWg_full = tf.constant(rLHyperparams[0]["iWg"], dtype=dtype)
detWg_full = tf.constant(rLHyperparams[0]["detWg"], dtype=dtype)

nf = {N_FACTORS}
n_sites = {N_SITES}
n_species = {N_SPECIES}
rng = np.random.default_rng({SEED_SAMPLER})

f_series = []
u_series = []  # per-sweep, per-factor u_h(theta_t) = hutchinson_div_h + ||s_t[:,h]||^2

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

    if (n - {SAMPLE_BURNIN}) % 500 == 0:
        print(f"retained sweep {{n - {SAMPLE_BURNIN}}}/{NUM_RETAINED}: f_t={{f_t:.4f}}", flush=True)

result = {{"f_series": f_series, "u_series": u_series}}
(out_dir / "chain_result.json").write_text(json.dumps(result))
print("done", flush=True)
"""


def main() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_script_path = out_dir / "compile.py"
        run_script_path = out_dir / "run.py"
        compile_script_path.write_text(_COMPILE_SCRIPT)
        run_script_path.write_text(_RUN_SCRIPT)

        print("compiling HmscModel (subprocess)...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True,
        )

        print(f"running classical Gibbs for {SAMPLE_BURNIN} burn-in + {NUM_RETAINED} retained sweeps "
              f"(subprocess, computing exact score + Hutchinson divergence per sweep)...", flush=True)
        subprocess.run(
            [sys.executable, str(run_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True,
        )

        chain_result = json.loads((out_dir / "chain_result.json").read_text())

    import numpy as np

    f_series = np.array(chain_result["f_series"])
    u_series = np.array(chain_result["u_series"])  # [num_retained, nf]
    n = len(f_series)
    print(f"\nretained {n} sweeps, f_t range=[{f_series.min():.3f},{f_series.max():.3f}] "
          f"mean={f_series.mean():.3f} std={f_series.std():.3f}", flush=True)

    # --- Test 0: short-lag vs long-lag variance decomposition ---
    f_centered = f_series - f_series.mean()
    total_var = float(np.var(f_series))
    max_lag = min(1000, n // 4)
    acf = np.array([
        float(np.dot(f_centered[:n - lag], f_centered[lag:]) / n) if lag > 0 else total_var
        for lag in range(max_lag + 1)
    ]) / total_var  # normalized autocorrelation
    short_lag_sum = float(np.sum(acf[1:51]))   # lags 1-50
    long_lag_sum = float(np.sum(acf[51:]))     # lags 51-max_lag
    iat_raw = 1.0 + 2.0 * float(np.sum(acf[1:]))
    print(f"\n=== TEST 0: short-lag (1-50) vs long-lag (51-{max_lag}) ACF sum ===")
    print(f"short-lag sum={short_lag_sum:.3f}  long-lag sum={long_lag_sum:.3f}  "
          f"long-lag fraction of total={long_lag_sum/(short_lag_sum+long_lag_sum+1e-9):.3f}")
    print(f"raw IAT estimate (1 + 2*sum ACF): {iat_raw:.1f} sweeps")

    # --- Test 1: closed-form OLS on first half, evaluate on held-out second half ---
    half = n // 2
    f_fit, f_eval = f_series[:half], f_series[half:]
    u_fit, u_eval = u_series[:half], u_series[half:]

    design_fit = np.column_stack([np.ones(half), u_fit])  # intercept + nf gains
    coeffs, *_ = np.linalg.lstsq(design_fit, f_fit, rcond=None)
    c_hat, a_hat = coeffs[0], coeffs[1:]
    print(f"\n=== TEST 1: OLS fit (first {half} sweeps) ===")
    print(f"intercept={c_hat:.4f}  per-factor gains a={a_hat}")

    design_eval = np.column_stack([np.ones(len(f_eval)), u_eval])
    sg_eval = design_eval @ coeffs
    corrected_eval = f_eval - (sg_eval - c_hat)  # f - (Sg - c), keeping the mean at c via intercept
    raw_var = float(np.var(f_eval))
    corrected_var = float(np.var(corrected_eval))
    variance_ratio = corrected_var / raw_var

    def _iat(series):
        c = series - series.mean()
        v = float(np.var(series))
        m = min(1000, len(series) // 4)
        a = np.array([float(np.dot(c[:len(c)-lag], c[lag:]) / len(c)) if lag > 0 else v for lag in range(m+1)]) / (v + 1e-12)
        return 1.0 + 2.0 * float(np.sum(a[1:]))

    iat_raw_eval = _iat(f_eval)
    iat_corrected_eval = _iat(corrected_eval)

    # Block bootstrap (block size ~ raw IAT, to respect autocorrelation) for the variance ratio's own uncertainty.
    rng = np.random.default_rng(97000001)
    block_size = max(int(iat_raw_eval), 10)
    n_eval = len(f_eval)
    n_blocks = max(n_eval // block_size, 1)
    boot_ratios = []
    for _ in range(500):
        idx = rng.integers(0, n_eval - block_size, size=n_blocks)
        f_boot = np.concatenate([f_eval[i:i+block_size] for i in idx])
        c_boot = np.concatenate([corrected_eval[i:i+block_size] for i in idx])
        boot_ratios.append(np.var(c_boot) / (np.var(f_boot) + 1e-12))
    boot_ratios = np.array(boot_ratios)

    print(f"\n=== TEST 1 RESULT (held-out {len(f_eval)} sweeps) ===")
    print(f"raw Var(f)={raw_var:.4f}  corrected Var(f - Sg)={corrected_var:.4f}")
    print(f"variance-reduction ratio: {variance_ratio:.4f}  "
          f"(block-bootstrap 90% CI: [{np.percentile(boot_ratios,5):.4f}, {np.percentile(boot_ratios,95):.4f}])")
    print(f"raw IAT={iat_raw_eval:.1f}  corrected IAT={iat_corrected_eval:.1f}  "
          f"IAT ratio (corrected/raw): {iat_corrected_eval/iat_raw_eval:.4f}")

    print("\n=== FALSIFICATION CHECK (per the proposal's own bar) ===")
    long_lag_dominant = long_lag_sum > 9 * short_lag_sum
    negligible_variance_reduction = variance_ratio >= 0.9
    print(f"Test 0 long-lag dominant (>90% of ACF sum from lag>50): {long_lag_dominant}")
    print(f"Test 1 variance-reduction ratio >= 0.9 (negligible): {negligible_variance_reduction}")
    if long_lag_dominant or negligible_variance_reduction:
        print("FALSIFIED: core premise does not hold at this scale -- do not proceed to Tier 1.")
    else:
        ess_equiv_gain = 1.0 / variance_ratio
        print(f"NOT falsified. ESS-equivalent gain from variance ratio alone: {ess_equiv_gain:.2f}x "
              f"(promotion bar to Tier 1 requires >=1.5-2x on BOTH variance-ratio and IAT-ratio diagnostics)")


if __name__ == "__main__":
    main()
