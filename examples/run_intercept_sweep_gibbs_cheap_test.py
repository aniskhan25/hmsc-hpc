"""Cheap first test for the "Intercept-Sweep Gibbs Move" (Eta-Beta
recentering) proposal from the A-new-eta-lambda-invariance angle.

Claim under test: the site-level linear predictor contribution of
random-level factor h, `Eta_r[:,h] @ Lambda_r[h,:]`, is exactly invariant
under the joint shift

    Eta_r[:,h] -> Eta_r[:,h] - v*1,   Beta[0,:] -> Beta[0,:] + v*Lambda_r[h,:]

(Lambda untouched) whenever X's column 0 is the all-ones intercept column
(it is, for every "~x1+x2"-style formula compiled by `pyhmsc.formulas`
-- verified directly below by inspecting `Xeff[:,0]`). The likelihood/Z
term is exactly flat in the scalar v; both priors (Eta_r[:,h]'s spatial-GP
prior with precision `iWg[AlphaInd[h]]`, and Beta[0,:]'s conjugate-normal
prior with precision `iV`, mean `Mu = Gamma @ T^T`) are exactly quadratic
in v, so the true full conditional of v is closed-form Gaussian:

    P_eta  = 1^T iWg 1
    Q_eta  = 1^T iWg Eta_h
    P_beta = iV[0,0] * sum_j Lambda_h[j]^2
    Q_beta = sum_j Lambda_h[j] * (iV[0,0]*u_j + iV[0,1:].w_j),
             u_j = Beta[0,j]-Mu[0,j], w_j = Beta[1:,j]-Mu[1:,j]
    v | rest ~ N( (Q_eta-Q_beta)/(P_eta+P_beta), 1/(P_eta+P_beta) )

This was checked analytically by hand (see conversation) before writing
any code -- the algebra holds exactly given the codebase's actual
conventions (confirmed directly against this repo, not assumed):
`iWg`/`iV` are genuinely PRECISION (inverse-covariance) matrices, `Xeff`'s
column 0 is an exact all-ones intercept column, `Mu = Gamma @ T^T` is
Beta's real prior mean. So this does NOT reduce to any of the 13 prior
neural-HMSC negative results (none of which touched the Eta-Beta/intercept
pairing -- all 13 were intra-Eta-Lambda), and is a different invariance
(additive translation linking a random-effect level to the fixed-effect
intercept, the classical spatial-confounding / centering-parameterization
degeneracy) from Lie-Jump's GL(nf) action entirely within Eta-Lambda. It
survives inspection, so it is tested empirically here per the project's
standing rule that passing correctness is necessary but NOT sufficient
for an efficiency claim.

**Deviations from the proposer's own test design, for cheap-test speed**
(all noted explicitly, per this project's "small scale, quick diagnostic"
convention -- see `run_lie_jump_mcmc_cheap_test.py`):
  - Scale: 25 sites / 8 species / 2 factors (proposer's own numbers).
  - Burn-in/sweeps cut from 300+2000 to 100+400 per branch, and
    N_REPLICATES from 10 to 5 -- a first falsification pass, not a
    publication-grade measurement. ESS estimates at this sweep count will
    be noisier than the proposer's design; if the result is borderline
    this script's own output says so and recommends a longer follow-up
    rather than a long run with no clear plan.
  - No separate 10,000-sweep "reference" chain for correctness: the
    (a) classical-Gibbs-ONLY branch across all 5 replicates (purely
    unmodified updaters, already trusted) IS the reference, pooled; the
    (b) classical+move branch is checked against it. This is weaker than
    a dedicated long reference but avoids a second multi-minute run and
    is a legitimate choice given (a) is definitionally correct.
  - Alpha/lengthscale regime: rather than hoping the sampler visits the
    top/bottom alpha-grid quartile by chance, AlphaInd is pinned by
    DIRECT OVERRIDE each sweep (grid index 0 = alpha=0, roughest/iid; grid
    index len-1 = alpha_max, smoothest/longest-range) -- `updateAlpha` is
    skipped entirely. This is a cleaner experimental control than relying
    on `updateAlpha`'s own stochastic draw to land in a quartile, and
    matches the proposer's own intent ("set/force the spatial kernel's
    alpha").

Mandatory two-subprocess compile-then-sample pattern (macOS/ARM64
constraint), following `run_lie_jump_mcmc_cheap_test.py` /
`run_lie_jump_mcmc_efficiency_test_v2_seeded.py` directly as templates.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

N_SITES = 25
N_SPECIES = 8
N_FACTORS = 2
BURNIN = 100
RECORDED_SWEEPS = 400
N_REPLICATES = 5
SEED_SIMULATE = 99800001
SEED_BASE = 99900001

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

out_dir = Path(sys.argv[1])
replicate_index = int(sys.argv[2])
init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)
dtype = np.float64
nf = {N_FACTORS}
n_units = {N_SITES}
n_species = {N_SPECIES}

iWg_full = np.asarray(rLHyperparams[0]["iWg"])  # [n_alpha_grid, n_units, n_units]
n_alpha_grid = iWg_full.shape[0]
ALPHA_IDX_ROUGH = 0                 # alpha = 0 (iid / shortest range)
ALPHA_IDX_SMOOTH = n_alpha_grid - 1  # alpha = max grid value (smoothest / longest range)

T = np.asarray(modelData["T"])  # [ns, nt]

# Sanity check (blocking, checked once): Xeff column 0 really is the
# all-ones intercept column the whole derivation depends on.
Xeff0 = np.asarray(initParList[0]["Xeff"])[:, 0]
assert np.allclose(Xeff0, 1.0), f"Xeff column 0 is not all-ones: {{Xeff0}}"

replicate_seed = {SEED_BASE} + replicate_index

def classical_sweep_no_alpha(params):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    return params

def pin_alpha(params, alpha_idx):
    params["AlphaInd"][0] = np.full([nf], alpha_idx, dtype=np.int32)
    return params

def intercept_sweep_move(params, local_rng):
    \"\"\"Exact closed-form Gibbs draw of the shared Eta/Beta[0,:] null
    direction v, applied once per factor h (single random level here).
    Mutates params in place (Eta[0], Beta) and also returns it.\"\"\"
    Eta = np.array(params["Eta"][0])       # [n_units, nf]
    Lambda = np.array(params["Lambda"][0]) # [nf, n_species]
    Beta = np.array(params["Beta"])        # [nc, ns]
    iV = np.array(params["iV"])            # [nc, nc]
    Gamma = np.array(params["Gamma"])      # [nc, nt]
    Mu = Gamma @ T.T                       # [nc, ns]
    alpha_ind = np.array(params["AlphaInd"][0]).reshape(-1)
    ones = np.ones(n_units)

    u_full = Beta[0, :] - Mu[0, :]          # [ns]
    for h in range(nf):
        iWg_h = iWg_full[int(alpha_ind[h])]
        Eta_h = Eta[:, h]
        Lambda_h = Lambda[h, :]

        P_eta = float(ones @ iWg_h @ ones)
        Q_eta = float(ones @ iWg_h @ Eta_h)

        w = Beta[1:, :] - Mu[1:, :]          # [nc-1, ns]
        u = Beta[0, :] - Mu[0, :]            # [ns]
        P_beta = float(iV[0, 0] * np.sum(Lambda_h ** 2))
        Q_beta = float(np.sum(Lambda_h * (iV[0, 0] * u + iV[0, 1:] @ w)))

        precision = P_eta + P_beta
        mean_v = (Q_eta - Q_beta) / precision
        v = local_rng.normal(mean_v, 1.0 / np.sqrt(precision))

        Eta[:, h] = Eta_h - v
        Beta[0, :] = Beta[0, :] + v * Lambda_h

    params["Eta"][0] = Eta
    params["Beta"] = Beta
    return params

def run_branch(alpha_idx, use_move, tf_seed, np_seed):
    tf.random.set_seed(tf_seed)
    local_rng = np.random.default_rng(np_seed)
    params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}
    params = pin_alpha(params, alpha_idx)

    beta0_series = []
    for sweep in range({BURNIN} + {RECORDED_SWEEPS}):
        params = classical_sweep_no_alpha(params)
        params = pin_alpha(params, alpha_idx)
        if use_move:
            params = intercept_sweep_move(params, local_rng)
        if sweep >= {BURNIN}:
            beta0_series.append(float(np.mean(np.asarray(params["Beta"])[0, :])))
    return np.array(beta0_series)

result = {{}}
for config_name, alpha_idx in [("A_smooth", ALPHA_IDX_SMOOTH), ("B_rough", ALPHA_IDX_ROUGH)]:
    base_seed = replicate_seed * 10 + (0 if config_name == "A_smooth" else 1)
    beta0_a = run_branch(alpha_idx, False, base_seed * 2, base_seed * 2)
    beta0_b = run_branch(alpha_idx, True, base_seed * 2 + 1, base_seed * 2 + 1)
    result[config_name] = {{"baseline": beta0_a.tolist(), "move": beta0_b.tolist()}}

(out_dir / f"replicate_{{replicate_index}}.json").write_text(json.dumps(result))
print(f"replicate {{replicate_index}} done", flush=True)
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

        print("compiling HmscModel once (subprocess, shared across all replicates)...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True,
        )

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT)

        replicate_results = []
        for rep in range(N_REPLICATES):
            print(f"\\nreplicate {rep+1}/{N_REPLICATES} ({BURNIN} burn-in + "
                  f"{RECORDED_SWEEPS} sweeps x 2 configs x 2 variants, subprocess, seeded)...", flush=True)
            subprocess.run(
                [sys.executable, str(run_script_path), str(out_dir), str(rep)],
                cwd=REPO_ROOT, check=True,
            )
            replicate_results.append(json.loads((out_dir / f"replicate_{rep}.json").read_text()))

    def ess(series_1d):
        return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d)).numpy())

    print("\\n=== PER-REPLICATE ESS (Beta[0,:] mean-over-species series) ===")
    summary = {}
    for config_name in ["A_smooth", "B_rough"]:
        ess_ratios = []
        baseline_means, baseline_sds = [], []
        move_means, move_sds = [], []
        for r in replicate_results:
            base = np.array(r[config_name]["baseline"])
            move = np.array(r[config_name]["move"])
            ess_base = ess(base)
            ess_move = ess(move)
            ess_ratios.append(ess_move / ess_base if ess_base > 0 else float("nan"))
            baseline_means.append(base.mean()); baseline_sds.append(base.std(ddof=1))
            move_means.append(move.mean()); move_sds.append(move.std(ddof=1))
            print(f"  [{config_name}] ess_base={ess_base:8.2f} ess_move={ess_move:8.2f} "
                  f"ratio={ess_ratios[-1]:.3f}  mean_base={baseline_means[-1]:+.4f} mean_move={move_means[-1]:+.4f}")
        ess_ratios = np.array(ess_ratios)
        median_ratio = float(np.median(ess_ratios))
        baseline_means = np.array(baseline_means)
        move_means = np.array(move_means)
        pooled_base_mean = baseline_means.mean()
        pooled_base_mcse = baseline_means.std(ddof=1) / np.sqrt(len(baseline_means))
        pooled_move_mean = move_means.mean()
        pooled_base_sd = np.mean(baseline_sds)
        pooled_move_sd = np.mean(move_sds)
        summary[config_name] = {
            "median_ess_ratio": median_ratio,
            "ess_ratios": ess_ratios.tolist(),
            "pooled_base_mean": float(pooled_base_mean),
            "pooled_base_mcse": float(pooled_base_mcse),
            "pooled_move_mean": float(pooled_move_mean),
            "pooled_base_sd": float(pooled_base_sd),
            "pooled_move_sd": float(pooled_move_sd),
        }
        mean_diff = abs(pooled_move_mean - pooled_base_mean)
        tolerance = 2 * pooled_base_mcse
        correctness_ok = mean_diff <= tolerance
        sd_ratio = pooled_move_sd / pooled_base_sd if pooled_base_sd > 0 else float("nan")
        print(f"\\n  [{config_name}] median ESS ratio (move/baseline) = {median_ratio:.3f}")
        print(f"  [{config_name}] correctness: |mean_move - mean_base| = {mean_diff:.4f} "
              f"vs tolerance (2x baseline MCSE) = {tolerance:.4f} -> {'OK' if correctness_ok else 'VIOLATION'}")
        print(f"  [{config_name}] SD ratio (move/baseline) = {sd_ratio:.3f} "
              f"(base_sd={pooled_base_sd:.4f}, move_sd={pooled_move_sd:.4f})")
        summary[config_name]["correctness_ok"] = bool(correctness_ok)

    print("\\n=== FALSIFICATION VERDICT (proposal's own thresholds) ===")
    ratio_A = summary["A_smooth"]["median_ess_ratio"]
    ratio_B = summary["B_rough"]["median_ess_ratio"]
    correctness_all_ok = summary["A_smooth"]["correctness_ok"] and summary["B_rough"]["correctness_ok"]
    print(f"Config A (smooth, predicted real effect): median ESS ratio = {ratio_A:.3f}  (bar: >= 1.3)")
    print(f"Config B (rough, predicted null effect):  median ESS ratio = {ratio_B:.3f}  (bar: in [0.9, 1.1])")
    print(f"Correctness (both configs): {'OK' if correctness_all_ok else 'VIOLATION'}")

    a_passes = ratio_A >= 1.3
    b_passes = 0.9 <= ratio_B <= 1.1
    mechanism_specific = a_passes and b_passes and abs(ratio_A - ratio_B) > 0.3  # loose separation check
    if not correctness_all_ok:
        print("FALSIFIED: correctness violation -- derivation bug, re-derive before any efficiency claim.")
    elif not a_passes:
        print("FALSIFIED: config A does not clear the >=1.3x efficiency floor.")
    elif not b_passes:
        print("FALSIFIED (as a mechanism claim): config B shows a spurious effect where none was predicted.")
    else:
        print("NOT falsified by this cheap pass: both thresholds clear. Recommend the proposer's full-scale "
              "design (300+2000 sweeps, N=10) before any production claim -- this was a reduced-scale first pass.")

    out_summary_path = REPO_ROOT / "examples" / "intercept_sweep_cheap_test_results.json"
    out_summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\\nFull summary written to {out_summary_path}")


if __name__ == "__main__":
    main()
