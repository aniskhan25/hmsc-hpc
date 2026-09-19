"""M-H healthy-acceptance-range calibration for the per-factor block
redesign of `neural_hmsc_eta_lambda_joint_proposal_v0_1` (the one
permitted redesign attempt, see
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_block_redesign_preregistration_2026-09-17.md`),
stage 3 of that document's execution plan: "Recalibrate M-H acceptance
at the new, 130-dimensional block size, the same empirical, non-ledger-
seed methodology as before (not assuming this fixes the problem --
measuring it)."

Runs the augmented-sampler harness
(`pyhmsc.neural.eta_lambda_augmented_sampler.run_augmented_gibbs_sampler`,
`move_mode="per_factor"`) with the per-factor production checkpoint
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_per_factor_production_training_complete_2026-09-18.md`)
on the same `4` non-ledger datasets Milestone 1's own joint-design
calibration used (seeds `601`-`604`), so the two results are directly
comparable. No seed from the sealed `840M` block is opened.

Compared to the joint design's calibration script
(`run_eta_lambda_joint_proposal_v0_1_mh_acceptance_calibration.py`):
each post-burnin sweep now inserts `N_FACTORS=4` sequential per-factor
M-H moves instead of `1` joint move, so `CALIBRATION_SAMPLES` (post-
burnin sweeps recorded) is halved (`500`, not `1000`) -- `500` sweeps
still yields `2000` recorded per-factor moves per dataset, a binomial
standard error of ~1.1% at p=0.5, tighter than the joint design's own
1.6% bar despite fewer sweeps, because each sweep now contributes `4`
moves' worth of information rather than `1`.

Intended to run on LUMI (not local): see
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_augmented_sampler_validation_2026-09-14.md`'s
"In-Process `.compile()` Poisons Later Wishart Sampling" finding
(macOS/ARM64-specific, not expected to recur on LUMI).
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
# SIMULATOR_N_FACTORS: the true, ground-truth generative factor count --
# must stay at 2 (unchanged since this protocol's original convention),
# distinct from N_FACTORS below (the frozen classical-inference scope,
# unaffected by the per-factor redesign -- only *how many M-H moves per
# sweep* changed, not the classical model itself).
SIMULATOR_N_FACTORS = 2
N_FACTORS = 4

# The shared per-factor proposal's own dimensionality: one factor's
# slice of (Eta, Lambda) at a time.
PROPOSAL_NF = 1

# Same non-ledger seeds as Milestone 1's own calibration, for direct
# comparability of the two results.
DATASET_SEEDS = [601, 602, 603, 604]

HIDDEN_UNITS = 64
N_AUTOREGRESSIVE_STEPS = 4
MADE_HIDDEN_UNITS = (64, 64)

CALIBRATION_TRANSIENT = 500
CALIBRATION_THIN = 1
CALIBRATION_SAMPLES = 500  # post-burnin sweeps recorded; N_FACTORS moves logged per sweep


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", type=str, required=True,
                         help="Path to the trained per-factor EtaLambdaFlowProposal checkpoint prefix.")
    parser.add_argument("--dataset-seeds", type=str, default=None,
                         help="Comma-separated override for DATASET_SEEDS (e.g. a single seed, "
                              "to let each dataset run as its own parallel job).")
    parser.add_argument("--report", type=Path,
                         default=Path("docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_per_factor_mh_acceptance_calibration_2026-09-18.json"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    proposal = EtaLambdaFlowProposal(
        n_sites=N_SITES, n_species=N_SPECIES, nf=PROPOSAL_NF,
        hidden_units=HIDDEN_UNITS, n_autoregressive_steps=N_AUTOREGRESSIVE_STEPS,
        made_hidden_units=MADE_HIDDEN_UNITS,
    )
    # Build variables with a dummy forward pass before restoring. 2
    # covariates, not 3 (Intercept is handled by the model formula
    # internally, never an explicit X column -- see the joint design's
    # own calibration script for how this was first gotten wrong).
    dummy_X = tf.zeros([1, N_SITES, 2], dtype=tf.float32)
    dummy_Y = tf.zeros([1, N_SITES, N_SPECIES], dtype=tf.float32)
    dummy_ctx = proposal.encode_context(dummy_X, dummy_Y, factor_scale=tf.zeros([1, 1], dtype=tf.float32))
    _ = proposal.log_prob_from_context(
        tf.zeros([1, N_SITES, PROPOSAL_NF], dtype=tf.float32),
        tf.zeros([1, PROPOSAL_NF, N_SPECIES], dtype=tf.float32),
        dummy_ctx,
    )
    # assert_existing_objects_matched (not expect_partial): fail loudly if
    # any tracked object did not actually restore, rather than silently
    # proceeding with a partially-random proposal.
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
        "stage": "per_factor_mh_acceptance_calibration",
        "redesign": "per_factor_block",
        "checkpoint_path": args.checkpoint_path,
        "dataset_seeds": dataset_seeds,
        "calibration_transient": CALIBRATION_TRANSIENT,
        "calibration_thin": CALIBRATION_THIN,
        "calibration_samples": CALIBRATION_SAMPLES,
        "n_factors": N_FACTORS,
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

            print(f"dataset {dataset_seed}: running augmented sampler (per_factor) with trained proposal...", flush=True)
            samples = run_augmented_gibbs_sampler(
                initParList[0], modelDims, modelData, priorHyperparams, rLHyperparams,
                num_samples=CALIBRATION_SAMPLES, sample_burnin=CALIBRATION_TRANSIENT,
                sample_thining=CALIBRATION_THIN,
                proposal=proposal, move_mode="per_factor", X_tensor=X_tensor, Y_tensor=Y_tensor,
                expected_nf=N_FACTORS, on_nf_mismatch="fallback_to_classical",
                rng_seed=dataset_seed, dtype=np.float64, verbose=100,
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
            factors = np.array(mh_log["factor"])
            acceptance_rate = float(accepted.mean())
            per_factor = {}
            for h in range(N_FACTORS):
                mask = factors == h
                per_factor[str(h)] = {
                    "n_mh_moves": int(mask.sum()),
                    "acceptance_rate": float(accepted[mask].mean()) if mask.any() else None,
                    "log_accept_ratio_median": float(np.median(log_ratios[mask])) if mask.any() else None,
                }
            print(f"dataset {dataset_seed}: acceptance_rate={acceptance_rate:.4f} "
                  f"(n={len(accepted)} post-burnin per-factor M-H moves, "
                  f"{CALIBRATION_SAMPLES} sweeps x {N_FACTORS} factors)", flush=True)
            report["datasets"].append({
                "dataset_seed": dataset_seed,
                "nf_mismatch": None,
                "n_mh_moves": len(accepted),
                "acceptance_rate": acceptance_rate,
                "log_accept_ratio_median": float(np.median(log_ratios)),
                "log_accept_ratio_p10": float(np.percentile(log_ratios, 10)),
                "log_accept_ratio_p90": float(np.percentile(log_ratios, 90)),
                "per_factor": per_factor,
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
        "This stage characterizes the empirical acceptance-rate distribution only, "
        "for the per-factor redesign's shared 130-dimensional proposal. It does not "
        "itself select a healthy-range threshold or score any Fixed Validation gate "
        "-- that decision is made from these numbers, not assumed here. A workable "
        "acceptance rate here does not by itself mean the redesign should proceed to "
        "the real 27-context evaluation -- see the block-redesign preregistration's "
        "own staged execution plan."
    )
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nwrote {args.report}")


if __name__ == "__main__":
    main()
