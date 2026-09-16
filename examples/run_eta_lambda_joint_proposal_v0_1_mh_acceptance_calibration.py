"""M-H healthy-acceptance-range calibration for
`neural_hmsc_eta_lambda_joint_proposal_v0_1` Fixed Validation
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_fixed_validation_plan_2026-09-14.md`,
stage 3).

Runs the augmented-sampler harness
(`pyhmsc.neural.eta_lambda_augmented_sampler.run_augmented_gibbs_sampler`)
with the actual trained checkpoint
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_production_training_corrected_complete_2026-09-14.md`)
on several non-ledger datasets, to characterize the empirical M-H
acceptance-rate distribution this checkpoint actually produces --
neither assumed nor invented before seeing real numbers. No seed from
the sealed `840M` block is opened.

Intended to run on LUMI (not local): the local development machine has a
documented, unrelated bug where running `HmscModel.compile()` in the same
process as any subsequent `tfd.WishartTriL.sample()` call (inside
`updateGammaV`, part of every sweep) hangs indefinitely -- see
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_augmented_sampler_validation_2026-09-14.md`.
Every real production run on LUMI already exercises `updateGammaV`
successfully via the identical in-process `HmscModel.sample()` path, so
this is treated as environment-specific (very likely macOS/ARM64), not
expected to recur here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf

from pyhmsc import HmscModel
from pyhmsc.neural.eta_lambda_joint_proposal import EtaLambdaFlowProposal
from pyhmsc.neural.eta_lambda_augmented_sampler import run_augmented_gibbs_sampler
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset
from hmsc.utils.export_native_utils import load_native_params

N_SITES = 100
N_SPECIES = 30
# SIMULATOR_N_FACTORS: the true, ground-truth generative factor count
# (kept at 2, this protocol's original simulated-data convention),
# distinct from N_FACTORS below (the classical inference model's nf,
# which converges to 4 regardless) -- see
# docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_nf_scope_amendment_2026-09-15.md.
# Conflating the two was a real mistake caught while retraining the
# production checkpoint.
SIMULATOR_N_FACTORS = 2

# Amended from 2 to 4. This is exactly the value that produced the
# fallback this file's own on_nf_mismatch handling was built for
# (datasets 601-603 all settled at nf=4 against an nf=2 proposal) -- now
# that nfMin=nfMax=4 is pinned in model construction below, nf cannot
# drift at all, so no dataset should hit that fallback anymore; it
# remains as a real safety net, not the expected path.
N_FACTORS = 4

# Non-ledger, below-one-million seeds, distinct from every seed already
# used elsewhere in this protocol's non-ledger fixtures. Overridable via
# --dataset-seeds so each dataset can run as its own parallel LUMI job --
# see the note on CALIBRATION_TRANSIENT/CALIBRATION_SAMPLES below on why
# that turned out to matter in practice, not just in principle.
DATASET_SEEDS = [601, 602, 603, 604]

HIDDEN_UNITS = 64
N_AUTOREGRESSIVE_STEPS = 4
MADE_HIDDEN_UNITS = (64, 64)

# A first real LUMI attempt at nf=2's scale (burnin=2000, recorded=3000)
# measured ~48ms/sweep locally at a smaller 20-site/10-species scope; at
# the real nf=4, 100-site/30-species scope, LUMI itself measured
# ~7.2s/sweep instead (only 3000/5000 sweeps of dataset 601 completed in
# a full 6h job before timing out) -- roughly 150x slower than the
# smaller local test, from the combination of real scope size and nf=4's
# doubled joint-state dimension. Cut down accordingly: 1000 recorded
# post-burnin M-H moves already gives a binomial standard error of
# ~1.6% on the acceptance rate at p=0.5, more than sufficient precision
# for calibrating a healthy range, without needing thousands of moves.
CALIBRATION_TRANSIENT = 500
CALIBRATION_THIN = 1
CALIBRATION_SAMPLES = 1000  # sweeps whose M-H accept/reject is recorded, post-transient


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", type=str, required=True,
                         help="Path to the trained EtaLambdaFlowProposal checkpoint prefix.")
    parser.add_argument("--dataset-seeds", type=str, default=None,
                         help="Comma-separated override for DATASET_SEEDS (e.g. a single seed, "
                              "to let each dataset run as its own parallel job).")
    parser.add_argument("--report", type=Path,
                         default=Path("docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_mh_acceptance_calibration_2026-09-14.json"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    proposal = EtaLambdaFlowProposal(
        n_sites=N_SITES, n_species=N_SPECIES, nf=N_FACTORS,
        hidden_units=HIDDEN_UNITS, n_autoregressive_steps=N_AUTOREGRESSIVE_STEPS,
        made_hidden_units=MADE_HIDDEN_UNITS,
    )
    # Build variables with a dummy forward pass before restoring (matches
    # the pattern already used when diagnosing the trainable_variables
    # bug). 2 covariates, not 3: `simulate_spatial_latent_effect_dataset`'s
    # `dataset.X` has only ["x1", "x2"] columns -- "Intercept" is handled
    # by the model formula internally, never an explicit X column (this
    # was gotten wrong on the first attempt at this script, caught by the
    # shape-mismatch this checkpoint-restore verification exists to catch).
    dummy_X = tf.zeros([1, N_SITES, 2], dtype=tf.float32)
    dummy_Y = tf.zeros([1, N_SITES, N_SPECIES], dtype=tf.float32)
    dummy_ctx = proposal.encode_context(dummy_X, dummy_Y)
    _ = proposal.log_prob_from_context(
        tf.zeros([1, N_SITES, N_FACTORS], dtype=tf.float32),
        tf.zeros([1, N_FACTORS, N_SPECIES], dtype=tf.float32),
        dummy_ctx,
    )
    # assert_existing_objects_matched (not expect_partial): fail loudly if
    # any tracked object -- including self.mades, a plain list of
    # tf.Module (not tf.keras.layers.Layer) objects, the exact structure
    # already found to break Keras's own trainable_variables aggregation
    # -- did not actually restore, rather than silently proceeding with a
    # partially-random proposal.
    made_checksum_before = float(tf.reduce_sum(tf.abs(proposal.mades[0].trainable_variables[0])).numpy())
    checkpoint = tf.train.Checkpoint(proposal=proposal)
    checkpoint.restore(args.checkpoint_path).assert_existing_objects_matched()
    made_checksum_after = float(tf.reduce_sum(tf.abs(proposal.mades[0].trainable_variables[0])).numpy())
    if made_checksum_before == made_checksum_after:
        raise RuntimeError(
            "mades[0]'s first trainable variable is bit-identical before and after "
            "restore -- the flow's weights were not actually updated by the checkpoint "
            "restore (checksum before/after: "
            f"{made_checksum_before} == {made_checksum_after}). Refusing to proceed with "
            "what would be an effectively untrained proposal."
        )
    print(f"restored checkpoint from {args.checkpoint_path} "
          f"(mades[0] checksum {made_checksum_before:.4f} -> {made_checksum_after:.4f}, confirmed changed)", flush=True)

    dataset_seeds = (
        [int(s) for s in args.dataset_seeds.split(",")] if args.dataset_seeds else DATASET_SEEDS
    )

    report = {
        "protocol": "neural_hmsc_eta_lambda_joint_proposal_v0_1",
        "stage": "mh_acceptance_calibration",
        "checkpoint_path": args.checkpoint_path,
        "dataset_seeds": dataset_seeds,
        "calibration_transient": CALIBRATION_TRANSIENT,
        "calibration_thin": CALIBRATION_THIN,
        "calibration_samples": CALIBRATION_SAMPLES,
        "datasets": [],
    }

    for dataset_seed in dataset_seeds:
        dataset = simulate_spatial_latent_effect_dataset(
            n_sites=N_SITES, n_species=N_SPECIES, n_factors=SIMULATOR_N_FACTORS,
            distribution="probit", seed=dataset_seed,
        )
        with TemporaryDirectory() as tmp:
            model = HmscModel(
                Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
                study_design=dataset.study_design,
                random_levels={
                    "plot": {
                        "column": "plot", "type": "spatial_full",
                        "coords": ["xcoord", "ycoord"], "nf": N_FACTORS,
                        "nfMin": N_FACTORS, "nfMax": N_FACTORS,
                    }
                },
            )
            compiled = model.compile(Path(tmp) / "compiled", chains=1)
            modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
                load_native_params(compiled.init_json)
            )

            X_tensor = tf.constant(dataset.X.to_numpy()[None, :, :], dtype=tf.float32)
            Y_tensor = tf.constant(dataset.Y.to_numpy()[None, :, :], dtype=tf.float32)
            context = proposal.encode_context(X_tensor, Y_tensor)

            print(f"dataset {dataset_seed}: running augmented sampler with trained proposal...", flush=True)
            samples = run_augmented_gibbs_sampler(
                initParList[0], modelDims, modelData, priorHyperparams, rLHyperparams,
                num_samples=CALIBRATION_SAMPLES, sample_burnin=CALIBRATION_TRANSIENT,
                sample_thining=CALIBRATION_THIN,
                proposal=proposal, context=context, expected_nf=N_FACTORS,
                on_nf_mismatch="fallback_to_classical",
                rng_seed=dataset_seed, dtype=np.float64, verbose=500,
            )
            nf_mismatch = samples["nf_mismatch"]
            if nf_mismatch is not None:
                print(f"dataset {dataset_seed}: nf settled at {nf_mismatch} (expected {N_FACTORS}) "
                      "by end of burn-in -- fell back to classical_gibbs, no M-H moves for this dataset. "
                      "This is a real, expected outcome for some datasets (see the augmented sampler's "
                      "own docstring), not an error.", flush=True)
                report["datasets"].append({
                    "dataset_seed": dataset_seed, "nf_mismatch": nf_mismatch, "n_mh_moves": 0,
                })
                args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
                continue

            mh_log = samples["mh_log"]
            accepted = np.array(mh_log["accepted"])
            log_ratios = np.array(mh_log["log_accept_ratio"])
            # The augmented sampler only inserts the M-H move for
            # n >= sample_burnin (nf is only guaranteed stable there --
            # see eta_lambda_augmented_sampler's module docstring), so
            # every entry in mh_log is already post-burnin; no further
            # slicing needed.
            acceptance_rate = float(accepted.mean())
            print(f"dataset {dataset_seed}: acceptance_rate={acceptance_rate:.4f} "
                  f"(n={len(accepted)} post-burnin M-H moves)", flush=True)
            report["datasets"].append({
                "dataset_seed": dataset_seed,
                "nf_mismatch": None,
                "n_mh_moves": len(accepted),
                "acceptance_rate": acceptance_rate,
                "log_accept_ratio_median": float(np.median(log_ratios)),
                "log_accept_ratio_p10": float(np.percentile(log_ratios, 10)),
                "log_accept_ratio_p90": float(np.percentile(log_ratios, 90)),
            })
            args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    rates = [d["acceptance_rate"] for d in report["datasets"] if d.get("nf_mismatch") is None]
    n_nf_mismatch = sum(1 for d in report["datasets"] if d.get("nf_mismatch") is not None)
    report["acceptance_rate_summary"] = (
        {"mean": float(np.mean(rates)), "min": float(np.min(rates)), "max": float(np.max(rates)),
         "n_datasets_used": len(rates), "n_datasets_nf_mismatch": n_nf_mismatch}
        if rates else
        {"mean": None, "min": None, "max": None, "n_datasets_used": 0, "n_datasets_nf_mismatch": n_nf_mismatch}
    )
    report["explicit_non_claims"] = (
        "This stage characterizes the empirical acceptance-rate distribution only. "
        "It does not itself select a healthy-range threshold or score any Fixed "
        "Validation gate -- that decision is made from these numbers, not assumed here."
    )
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nwrote {args.report}")


if __name__ == "__main__":
    main()
