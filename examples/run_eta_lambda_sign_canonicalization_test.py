"""Cheap first test for SEC-FM (Sign-Equivariant Conditional Flow
Matching), the tournament's 4th-place proposal (score 13.8, see
`docs/neural_zero_variance_control_functionals_proposal_2026-09-30.md`'s
provenance section) -- the last untested tournament candidate, and
structurally different again from the three already tested: one-shot
global *generation* conditioned only on dataset features, not a local
correction (ZV control functional, falsified) or a reweighting of an
existing proposal (ILRE-v2, falsified).

Per SEC-FM's own specified cheap first test: before any network is
built, test the one load-bearing premise the whole design depends on --
that the residual identifiability symmetry of HMSC's Eta/Lambda
*posterior* really is just the finite group (Z_2)^nf (independent
per-factor sign flips), not a larger, near-degenerate continuous group
(full rotation or near-tied-factor permutation) that a simple per-factor
sign canonicalization could not resolve.

Procedure (exactly as specified, no training, no new sampler code):
run 4 independent classical Gibbs chains, different seeds, on the
IDENTICAL context. Canonicalize each chain's post-burn-in draws
per-factor (flip sign of (Eta[:,h], Lambda[h,:]) so that
Lambda[h, argmax_j|Lambda[h,j]|] > 0). Compute, per factor:
(a) cross-chain correlation of canonicalized Lambda[h,:] and Eta[:,h];
(b) cross-chain correlation of the induced (gauge-invariant)
association matrix Lambda^T Lambda, as a sanity check that the chains
are sampling the same posterior at all (should be ~1.0 regardless of
any gauge issue). PASS: per-factor canonicalized correlation >=0.9 for
the leading (least-shrunk) factors, across all chain pairs.

Reuses the same classical-updater-calling pattern (not a modification
of any file) as `run_eta_lambda_zv_control_functional_test.py`, and
the same macOS/ARM64-safe two-subprocess pattern (in-process
`HmscModel.compile()` followed by later Wishart sampling in the same
process has caused real hangs on this platform before).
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
NUM_RETAINED = 1000
N_CHAINS = 4
SEED_SIMULATE = 99000001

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

from hmsc.utils.export_native_utils import load_native_params
from hmsc.updaters.updateZ import updateZ
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateGammaV import updateGammaV
from hmsc.updaters.updateRhoInd import updateRhoInd
from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
from hmsc.updaters.updateEta import updateEta
from hmsc.updaters.updateAlpha import updateAlpha

out_dir = Path(sys.argv[1])
chain_seed = int(sys.argv[2])
init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)
dtype = np.float64
np.random.seed(chain_seed)
import tensorflow as tf
tf.random.set_seed(chain_seed)

params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}
rng = np.random.default_rng(chain_seed)
# Randomize the initial Eta/Lambda state per chain so the 4 chains genuinely start differently.
params["Eta"][0] = params["Eta"][0] + tf.constant(rng.normal(scale=0.5, size=params["Eta"][0].shape), dtype=dtype)
params["Lambda"][0] = params["Lambda"][0] + tf.constant(rng.normal(scale=0.5, size=params["Lambda"][0].shape), dtype=dtype)

eta_sum = np.zeros(({N_SITES}, {N_FACTORS}))
lambda_sum = np.zeros(({N_FACTORS}, {N_SPECIES}))
assoc_sum = np.zeros(({N_SPECIES}, {N_SPECIES}))
n_saved = 0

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

    Eta_t = np.array(params["Eta"][0])
    Lambda_t = np.array(params["Lambda"][0])

    # Per-factor sign canonicalization (SEC-FM's own ~20-line rule):
    # flip sign of (Eta[:,h], Lambda[h,:]) so Lambda[h, argmax_j|Lambda[h,j]|] > 0.
    for h in range(Lambda_t.shape[0]):
        j_star = np.argmax(np.abs(Lambda_t[h, :]))
        if Lambda_t[h, j_star] < 0:
            Lambda_t[h, :] = -Lambda_t[h, :]
            Eta_t[:, h] = -Eta_t[:, h]

    eta_sum += Eta_t
    lambda_sum += Lambda_t
    assoc_sum += Lambda_t.T @ Lambda_t
    n_saved += 1

    if (n - {SAMPLE_BURNIN}) % 500 == 0:
        print(f"chain {{chain_seed}}: retained sweep {{n - {SAMPLE_BURNIN}}}/{NUM_RETAINED}", flush=True)

result = {{
    "eta_mean": (eta_sum / n_saved).tolist(),
    "lambda_mean": (lambda_sum / n_saved).tolist(),
    "assoc_mean": (assoc_sum / n_saved).tolist(),
}}
(out_dir / f"chain_{{chain_seed}}_result.json").write_text(json.dumps(result))
print(f"chain {{chain_seed}} done", flush=True)
"""


def main() -> None:
    import tempfile
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_script_path = out_dir / "compile.py"
        compile_script_path.write_text(_COMPILE_SCRIPT)

        print("compiling HmscModel (subprocess, shared across all 4 chains)...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True,
        )

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT)

        chain_seeds = [99100001, 99100002, 99100003, 99100004]
        for seed in chain_seeds:
            print(f"\nrunning chain seed={seed} ({SAMPLE_BURNIN} burn-in + {NUM_RETAINED} retained sweeps, subprocess)...",
                  flush=True)
            subprocess.run(
                [sys.executable, str(run_script_path), str(out_dir), str(seed)],
                cwd=REPO_ROOT, check=True,
            )

        chains = []
        for seed in chain_seeds:
            chains.append(json.loads((out_dir / f"chain_{seed}_result.json").read_text()))

    eta_means = [np.array(c["eta_mean"]) for c in chains]
    lambda_means = [np.array(c["lambda_mean"]) for c in chains]
    assoc_means = [np.array(c["assoc_mean"]) for c in chains]

    print(f"\n=== Cross-chain correlation (canonicalized), {N_CHAINS} chains, {N_FACTORS} factors ===")
    import itertools
    pairs = list(itertools.combinations(range(N_CHAINS), 2))

    per_factor_lambda_corrs = {h: [] for h in range(N_FACTORS)}
    per_factor_eta_corrs = {h: [] for h in range(N_FACTORS)}
    assoc_corrs = []

    for i, j in pairs:
        assoc_corr = np.corrcoef(assoc_means[i].ravel(), assoc_means[j].ravel())[0, 1]
        assoc_corrs.append(assoc_corr)
        for h in range(N_FACTORS):
            lc = np.corrcoef(lambda_means[i][h, :], lambda_means[j][h, :])[0, 1]
            ec = np.corrcoef(eta_means[i][:, h], eta_means[j][:, h])[0, 1]
            per_factor_lambda_corrs[h].append(lc)
            per_factor_eta_corrs[h].append(ec)
        print(f"  chains ({i+1},{j+1}): assoc_corr={assoc_corr:.4f}  "
              f"per-factor Lambda corr={[f'{per_factor_lambda_corrs[h][-1]:.3f}' for h in range(N_FACTORS)]}  "
              f"per-factor Eta corr={[f'{per_factor_eta_corrs[h][-1]:.3f}' for h in range(N_FACTORS)]}")

    print(f"\n=== SUMMARY ===")
    print(f"association-matrix cross-chain correlation (sanity check, should be ~1.0): "
          f"median={np.median(assoc_corrs):.4f}")
    for h in range(N_FACTORS):
        print(f"factor {h}: canonicalized Lambda corr median={np.median(per_factor_lambda_corrs[h]):.4f} "
              f"min={np.min(per_factor_lambda_corrs[h]):.4f}  |  "
              f"Eta corr median={np.median(per_factor_eta_corrs[h]):.4f} "
              f"min={np.min(per_factor_eta_corrs[h]):.4f}")

    print(f"\n=== FALSIFICATION CHECK (SEC-FM's own bar: per-factor canonicalized corr >= 0.9 for leading factors) ===")
    leading_factors_pass = all(
        np.min(per_factor_lambda_corrs[h]) >= 0.9 and np.min(per_factor_eta_corrs[h]) >= 0.9
        for h in range(min(2, N_FACTORS))  # "leading" = first 2 (least-shrunk) factors
    )
    if np.median(assoc_corrs) < 0.9:
        print("WARNING: association-matrix sanity check itself failed (<0.9) -- chains may not have converged "
              "to the same posterior at all; results below are not trustworthy.")
    print(f"Leading factors (0,1) pass canonicalized-correlation >= 0.9 bar: {leading_factors_pass}")
    if not leading_factors_pass:
        print("FALSIFIED: per-factor sign canonicalization alone is insufficient -- the true residual symmetry "
              "is larger/more near-degenerate than (Z_2)^nf in practice. The architecture needs rethinking "
              "before any flow-matching network is built.")
    else:
        print("NOT falsified. Sign canonicalization is sufficient for the leading factors -- proceeding to "
              "build the sign-equivariant flow-matching network would be justified.")


if __name__ == "__main__":
    main()
