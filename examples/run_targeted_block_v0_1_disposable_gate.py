"""Disposable gate for `neural_hmsc_targeted_block_v0_1` Milestone 0.

Operational-only smoke check per the Disposable Gate section of
``docs/neural_hmsc_targeted_block_v0_1_preregistration_2026-09-07.md``.
Establishes that the frozen simulator call, ``HmscModel.sample(...,
init="python-native")`` call, and per-block ESS/R-hat computation all run
and return finite, correctly-shaped output on one disposable (non-ledger,
below-one-million-seed) dataset at a much shorter sweep budget, before
opening any seed from the sealed ``830M`` block. No model, threshold, or
target-block selection is made from these results.

Per that preregistration's frozen procedure, per-block bulk ESS/R-hat are
computed via ``pyhmsc.neural.generative_iid_mcmc.split_rhat_values``/
``bulk_ess_values`` (already used throughout this project for exactly this
purpose) applied to samples pulled via ``HmscFit``'s existing
``beta_samples``/``eta_samples``/``lambda_samples``/``alpha_samples``
accessors, stacked across one-``sample()``-call-per-chain runs (this
repo's established convention, since ``HmscModel.sample``'s ``rng_seed`` is
one value per call) -- functionally identical to the preregistration's
``HmscFit.ess``/``HmscFit.rhat`` reference, and explicitly anticipated as
resolvable plumbing, not a design change.

One real adjustment found here, also plumbing rather than a design change:
``Sigma`` is dropped from the tracked-block list. ``hmsc/updaters/updateSigma.py``
only updates residual variance where ``indVarSigma = (distr[:, 1] == 1)``;
probit maps to ``distr[:, 1] == 0``
(``hmsc/utils/export_native_utils.py``'s distribution-code table,
``"probit": (2, 0)``), so under this frozen model's probit response, Sigma
never varies -- there is nothing to compute R-hat/ESS on, and the
preregistration's frozen model scope, sweep budget, seeds, and decision
rule are otherwise unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pyhmsc import HmscModel
from pyhmsc.neural.generative_iid_mcmc import bulk_ess_values, split_rhat_values
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

N_SITES = 100
N_SPECIES = 30
N_FACTORS = 2

# Disposable-only: non-ledger, below-one-million seeds, distinct from the
# sealed 830M block reserved in
# docs/neural_hmsc_targeted_block_v0_1_seed_audit_2026-09-07.json.md. Not
# opening that block is deliberate -- see this protocol's preregistration,
# whose "Next Authorized Step" section requires the disposable gate to use
# only non-ledger fixtures below one million.
DISPOSABLE_DATASET_SEED = 1
DISPOSABLE_CHAIN_SEEDS = [2, 3, 4, 5]

# Frozen disposable sweep budget per the preregistration's Disposable Gate
# section -- much shorter than any real diagnostic run, purely to confirm
# the pipeline executes and returns finite, correctly-shaped output.
TRANSIENT = 200
THIN = 2
SAMPLES = 50

TRACKED_BLOCKS = ["Beta", "Eta", "Lambda", "Alpha"]


def main() -> None:
    dataset = simulate_spatial_latent_effect_dataset(
        n_sites=N_SITES,
        n_species=N_SPECIES,
        n_factors=N_FACTORS,
        distribution="probit",
        seed=DISPOSABLE_DATASET_SEED,
    )
    finite_inputs = bool(
        np.isfinite(dataset.X.to_numpy()).all()
        and np.isfinite(dataset.Y.to_numpy()).all()
    )

    model = HmscModel(
        Y=dataset.Y,
        X=dataset.X,
        x_formula="~ x1 + x2",
        distr="probit",
        study_design=dataset.study_design,
        random_levels={
            "plot": {
                "column": "plot",
                "type": "spatial_full",
                "coords": ["xcoord", "ycoord"],
                "nf": N_FACTORS,
            }
        },
    )

    workdir_root = Path("/private/tmp/targeted_block_v0_1_disposable_gate")
    workdir_root.mkdir(parents=True, exist_ok=True)

    per_block_samples: dict[str, list[np.ndarray]] = {name: [] for name in TRACKED_BLOCKS}
    for chain_index, chain_seed in enumerate(DISPOSABLE_CHAIN_SEEDS):
        fit = model.sample(
            samples=SAMPLES,
            transient=TRANSIENT,
            thin=THIN,
            chains=1,
            init="python-native",
            verbose=TRANSIENT + SAMPLES * THIN,
            workdir=workdir_root / f"chain_{chain_index}",
            rng_seed=chain_seed,
        )
        per_block_samples["Beta"].append(fit.beta_samples())
        per_block_samples["Eta"].append(fit.eta_samples())
        per_block_samples["Lambda"].append(fit.lambda_samples())
        per_block_samples["Alpha"].append(fit.alpha_samples())
        print(f"chain {chain_index} (seed {chain_seed}): sampling complete", flush=True)

    report: dict = {
        "protocol": "neural_hmsc_targeted_block_v0_1",
        "stage": "disposable_gate",
        "n_sites": N_SITES,
        "n_species": N_SPECIES,
        "n_factors": N_FACTORS,
        "dataset_seed": DISPOSABLE_DATASET_SEED,
        "chain_seeds": DISPOSABLE_CHAIN_SEEDS,
        "sweep_budget": {"transient": TRANSIENT, "thin": THIN, "samples": SAMPLES},
        "finite_inputs": finite_inputs,
        "tracked_blocks_note": (
            "Sigma dropped from the preregistration's tracked-block list: "
            "fixed (not sampled) under this model's probit response, per "
            "hmsc/updaters/updateSigma.py's indVarSigma flag -- see module "
            "docstring."
        ),
        "blocks": {},
    }

    all_finite = finite_inputs
    for name in TRACKED_BLOCKS:
        stacked = np.concatenate(per_block_samples[name], axis=0)  # [chains, draws, ...]
        finite = bool(np.isfinite(stacked).all())
        all_finite = all_finite and finite
        flat = stacked.reshape(stacked.shape[0], stacked.shape[1], -1)
        rhat = split_rhat_values(flat)
        ess = bulk_ess_values(flat)
        max_rhat = float(np.max(rhat))
        min_ess = float(np.min(ess))
        report["blocks"][name] = {
            "shape": list(stacked.shape),
            "finite": finite,
            "max_split_rhat": max_rhat,
            "min_bulk_ess": min_ess,
        }
        print(
            f"{name}: shape={stacked.shape} finite={finite} "
            f"max_rhat={max_rhat:.3f} min_ess={min_ess:.1f}",
            flush=True,
        )

    report["all_disposable_checks_finite"] = all_finite
    report["gate_conclusion"] = (
        "disposable_gate_operational_pass" if all_finite else "disposable_gate_failure"
    )
    report["explicit_non_claims"] = (
        "This stage is operational only. It selects no model, threshold, or "
        "target-block finding, and qualifies nothing. It does not open any "
        "seed from the sealed 830M block."
    )

    report_path = Path(
        "docs/neural_hmsc_targeted_block_v0_1_disposable_gate_2026-09-07.json"
    )
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nwrote {report_path}")


if __name__ == "__main__":
    main()
