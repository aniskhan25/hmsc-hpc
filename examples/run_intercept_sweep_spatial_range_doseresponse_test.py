"""Sharper follow-up to `examples/run_intercept_sweep_gibbs_cheap_test.py`
(see `docs/neural_hmsc_prover_disprover_tournament_result_2026-10-06.md`,
Result A: "Intercept-Sweep Gibbs Move", falsified AS A MECHANISM CLAIM
because its own internal control -- gain should vanish in a rough-field
regime -- failed, with heavily overlapping ranges between the "smooth"
and "rough" configs (median ESS ratio 3.78x vs 2.02x). The synthesis
judge's own diagnosis: pinning `AlphaInd` to the two extremes of ONE
compiled alpha-grid only gave a weak ~20% contrast in `P_eta` (the
analytic confounding-strength proxy) -- too weak a manipulation to
cleanly separate "mechanism-specific" (gain tracks spatial confounding)
from "generic two-block decorrelation" (gain is roughly constant
regardless of spatial structure).

This test fixes that by manipulating the TRUE spatial structure directly
in the DATA-GENERATING PROCESS instead: `simulate_spatial_latent_effect_
dataset`'s `spatial_range` parameter controls the true covariance decay
`exp(-distance/spatial_range)` used to simulate Eta, independent of
whatever alpha-grid gets compiled from the (spatial_range-invariant)
site coordinates. Five `spatial_range` values spanning a wide dose-
response curve (effectively-iid to effectively-constant-field) are
tested, with `AlphaInd` NOT pinned -- `updateAlpha` runs every sweep as
it would in real deployment, so the chain finds its own alpha regardless
of the true `spatial_range`, directly testing the real-world claim
rather than an artificial override.

Two additional diagnostics beyond the original test's ESS ratio:
1. An EMPIRICAL confounding measure, independent of the analytic P_eta
   formula: the within-baseline-chain correlation between Eta[:,h]'s
   per-sweep mean (its projection onto the confounded all-ones direction)
   and Beta[0,:]'s per-sweep mean. If the claimed mechanism is real, this
   correlation should be strongly negative (the two blocks visibly
   trading off against each other sweep to sweep) and grow in magnitude
   with spatial_range; if it's flat across spatial_range, the move's
   benefit (if any) is not actually being driven by this confounding.
2. The realized mean alpha_ind drawn per branch, confirming the DGP
   manipulation actually produces the intended effect on what the model
   infers (a sanity check on the experiment itself, not just its result).

Decision rule (pre-registered here, before running): the mechanism-
specific explanation is SUPPORTED if (a) the empirical Eta-Beta0
correlation grows monotonically (or near-monotonically) in magnitude
with spatial_range, confirming the manipulation worked, AND (b) the ESS
gain also grows with spatial_range in a way that tracks it (e.g.
Spearman correlation between the two across the 5 points is strongly
positive). It is REFUTED (supporting the generic-decorrelation
alternative instead) if the empirical confounding measure clearly varies
across spatial_range but the ESS gain does not track it (e.g. gain is
roughly flat, or the Spearman correlation is weak/null).

Mandatory two-subprocess compile-then-sample pattern (macOS/ARM64
constraint), following the original intercept-sweep test and
`run_lie_jump_mcmc_cheap_test.py` as templates.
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
BURNIN = 150
RECORDED_SWEEPS = 600
N_REPLICATES = 4
SEED_SIMULATE_BASE = 99700001
SEED_BASE = 99700501

# Short (near-iid relative to a unit-square site layout) to long (nearly
# a constant field across the whole unit square) -- a genuine dose-
# response sweep, not two arbitrary points.
SPATIAL_RANGE_GRID = [0.03, 0.1, 0.25, 0.6, 1.5]

_COMPILE_SCRIPT_TEMPLATE = """
import sys
from pathlib import Path
import numpy as np
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])
dataset = simulate_spatial_latent_effect_dataset(
    n_sites={n_sites}, n_species={n_species}, n_factors={n_factors},
    distribution="probit", seed={seed_simulate}, spatial_range={spatial_range},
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

_RUN_SCRIPT_TEMPLATE = """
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

out_dir = Path(sys.argv[1])
replicate_index = int(sys.argv[2])
init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)
dtype = np.float64
nf = {n_factors}
n_units = {n_sites}
n_species = {n_species}

iWg_full = np.asarray(rLHyperparams[0]["iWg"])  # [n_alpha_grid, n_units, n_units]

T = np.asarray(modelData["T"])  # [ns, nt]

Xeff0 = np.asarray(initParList[0]["Xeff"])[:, 0]
assert np.allclose(Xeff0, 1.0), f"Xeff column 0 is not all-ones: {{Xeff0}}"

replicate_seed = {seed_base} + replicate_index

def classical_sweep(params):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    return params

def intercept_sweep_move(params, local_rng):
    Eta = np.array(params["Eta"][0])       # [n_units, nf]
    Lambda = np.array(params["Lambda"][0]) # [nf, n_species]
    Beta = np.array(params["Beta"])        # [nc, ns]
    iV = np.array(params["iV"])            # [nc, nc]
    Gamma = np.array(params["Gamma"])      # [nc, nt]
    Mu = Gamma @ T.T                       # [nc, ns]
    alpha_ind = np.array(params["AlphaInd"][0]).reshape(-1)
    ones = np.ones(n_units)

    for h in range(nf):
        iWg_h = iWg_full[int(alpha_ind[h])]
        Eta_h = Eta[:, h]
        Lambda_h = Lambda[h, :]

        P_eta = float(ones @ iWg_h @ ones)
        Q_eta = float(ones @ iWg_h @ Eta_h)

        w = Beta[1:, :] - Mu[1:, :]
        u = Beta[0, :] - Mu[0, :]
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

def run_branch(use_move, tf_seed, np_seed):
    tf.random.set_seed(tf_seed)
    local_rng = np.random.default_rng(np_seed)
    params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}

    beta0_series = []
    eta_mean_series = []
    alpha_ind_series = []
    for sweep in range({burnin} + {recorded_sweeps}):
        params = classical_sweep(params)
        if use_move:
            params = intercept_sweep_move(params, local_rng)
        if sweep >= {burnin}:
            beta0_series.append(float(np.mean(np.asarray(params["Beta"])[0, :])))
            eta_mean_series.append(float(np.mean(np.asarray(params["Eta"][0]))))
            alpha_ind_series.append(np.asarray(params["AlphaInd"][0]).reshape(-1).tolist())
    return np.array(beta0_series), np.array(eta_mean_series), alpha_ind_series

base_seed = replicate_seed * 2
beta0_a, eta_a, alpha_a = run_branch(False, base_seed, base_seed)
beta0_b, eta_b, alpha_b = run_branch(True, base_seed + 1, base_seed + 1)

result = {{
    "baseline": {{"beta0": beta0_a.tolist(), "eta_mean": eta_a.tolist(), "alpha_ind": alpha_a}},
    "move": {{"beta0": beta0_b.tolist(), "eta_mean": eta_b.tolist(), "alpha_ind": alpha_b}},
}}
(out_dir / f"replicate_{{replicate_index}}.json").write_text(json.dumps(result))
print(f"replicate {{replicate_index}} done", flush=True)
"""


def main() -> None:
    import tempfile
    import numpy as np
    import tensorflow as tf
    import tensorflow_probability as tfp

    def ess(series_1d):
        return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d)).numpy())

    results_by_range = {}

    for spatial_range in SPATIAL_RANGE_GRID:
        print(f"\n=== spatial_range={spatial_range} ===", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            compile_script_path = out_dir / "compile.py"
            compile_script_path.write_text(_COMPILE_SCRIPT_TEMPLATE.format(
                n_sites=N_SITES, n_species=N_SPECIES, n_factors=N_FACTORS,
                seed_simulate=SEED_SIMULATE_BASE, spatial_range=spatial_range,
            ))
            print("  compiling HmscModel (subprocess, shared across replicates for this spatial_range)...", flush=True)
            subprocess.run(
                [sys.executable, str(compile_script_path), str(out_dir)],
                cwd=REPO_ROOT, check=True,
            )

            run_script_path = out_dir / "run.py"
            run_script_path.write_text(_RUN_SCRIPT_TEMPLATE.format(
                n_sites=N_SITES, n_species=N_SPECIES, n_factors=N_FACTORS,
                seed_base=SEED_BASE + int(spatial_range * 1000),
                burnin=BURNIN, recorded_sweeps=RECORDED_SWEEPS,
            ))

            replicate_results = []
            for rep in range(N_REPLICATES):
                print(f"  replicate {rep+1}/{N_REPLICATES}...", flush=True)
                subprocess.run(
                    [sys.executable, str(run_script_path), str(out_dir), str(rep)],
                    cwd=REPO_ROOT, check=True,
                )
                replicate_results.append(json.loads((out_dir / f"replicate_{rep}.json").read_text()))

        ess_ratios = []
        confounding_corrs = []
        mean_alpha_base, mean_alpha_move = [], []
        for r in replicate_results:
            base_beta0 = np.array(r["baseline"]["beta0"])
            move_beta0 = np.array(r["move"]["beta0"])
            ess_base = ess(base_beta0)
            ess_move = ess(move_beta0)
            ess_ratios.append(ess_move / ess_base if ess_base > 0 else float("nan"))

            base_eta = np.array(r["baseline"]["eta_mean"])
            corr = float(np.corrcoef(base_eta, base_beta0)[0, 1])
            confounding_corrs.append(corr)

            mean_alpha_base.append(float(np.mean(r["baseline"]["alpha_ind"])))
            mean_alpha_move.append(float(np.mean(r["move"]["alpha_ind"])))

        median_ess_ratio = float(np.median(ess_ratios))
        median_confounding_corr = float(np.median(confounding_corrs))
        results_by_range[spatial_range] = {
            "ess_ratios": ess_ratios,
            "median_ess_ratio": median_ess_ratio,
            "confounding_corrs": confounding_corrs,
            "median_confounding_corr": median_confounding_corr,
            "mean_alpha_ind_baseline": float(np.mean(mean_alpha_base)),
            "mean_alpha_ind_move": float(np.mean(mean_alpha_move)),
        }
        print(f"  median ESS ratio (move/baseline) = {median_ess_ratio:.3f}  "
              f"(per-rep: {[round(x,3) for x in ess_ratios]})")
        print(f"  median empirical Eta-Beta0 confounding corr (baseline chain) = {median_confounding_corr:+.3f}  "
              f"(per-rep: {[round(x,3) for x in confounding_corrs]})")
        print(f"  mean realized alpha_ind: baseline={np.mean(mean_alpha_base):.2f} move={np.mean(mean_alpha_move):.2f}")

    print("\n=== DOSE-RESPONSE SUMMARY ===")
    print(f"{'spatial_range':>14s} {'median_ess_ratio':>18s} {'median_confound_corr':>22s} {'mean_alpha_ind':>15s}")
    for sr in SPATIAL_RANGE_GRID:
        r = results_by_range[sr]
        print(f"{sr:>14.3f} {r['median_ess_ratio']:>18.3f} {r['median_confounding_corr']:>+22.3f} "
              f"{r['mean_alpha_ind_baseline']:>15.2f}")

    from scipy.stats import spearmanr
    ess_vals = [results_by_range[sr]["median_ess_ratio"] for sr in SPATIAL_RANGE_GRID]
    confound_vals = [abs(results_by_range[sr]["median_confounding_corr"]) for sr in SPATIAL_RANGE_GRID]
    rho_confound_vs_range, p_confound = spearmanr(SPATIAL_RANGE_GRID, confound_vals)
    rho_ess_vs_range, p_ess = spearmanr(SPATIAL_RANGE_GRID, ess_vals)
    rho_ess_vs_confound, p_ess_confound = spearmanr(confound_vals, ess_vals)

    print("\n=== PRE-REGISTERED DECISION ===")
    print(f"Spearman(|empirical confounding|, spatial_range) = {rho_confound_vs_range:+.3f} (p={p_confound:.3f}) "
          f"-- confirms manipulation worked if strongly positive")
    print(f"Spearman(ESS gain, spatial_range) = {rho_ess_vs_range:+.3f} (p={p_ess:.3f})")
    print(f"Spearman(ESS gain, |empirical confounding|) = {rho_ess_vs_confound:+.3f} (p={p_ess_confound:.3f}) "
          f"-- the key test: does gain track confounding directly?")

    manipulation_worked = rho_confound_vs_range > 0.5
    mechanism_specific = manipulation_worked and rho_ess_vs_confound > 0.5
    if not manipulation_worked:
        print("INCONCLUSIVE: the spatial_range manipulation did not clearly change empirical confounding "
              "as expected -- cannot adjudicate the mechanism-specific question from this run.")
    elif mechanism_specific:
        print("SUPPORTS MECHANISM-SPECIFIC explanation: ESS gain tracks empirical confounding across "
              "a genuine dose-response curve in true spatial range.")
    else:
        print("SUPPORTS GENERIC-DECORRELATION explanation: confounding varies clearly with spatial_range "
              "but ESS gain does not track it -- the move's benefit is likely NOT specifically about "
              "spatial confounding, consistent with a generic two-block-decorrelation effect instead.")

    out_summary_path = REPO_ROOT / "examples" / "intercept_sweep_doseresponse_results.json"
    out_summary_path.write_text(json.dumps({str(k): v for k, v in results_by_range.items()}, indent=2))
    print(f"\nFull summary written to {out_summary_path}")


if __name__ == "__main__":
    main()
