"""Production training for the per-factor block redesign of
`neural_hmsc_eta_lambda_joint_proposal_v0_1` Milestone 1 (the one
permitted redesign attempt, see
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_block_redesign_preregistration_2026-09-17.md`),
stage 2 of that document's execution plan: "Retrain: re-slice the
existing 58-context real corpus per factor and retrain the shared
proposal (no new MCMC)."

Reuses exactly the same real teacher-chain corpus as
`run_eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus.py`
(LUMI job `21910928`, `58/72` eligible contexts) -- no new sampling, no
new seed from the sealed `840200M`/`840300M` block. The only change from
that script is *what* is extracted from each context's already-loaded
posterior draws and *how* the proposal is shaped:

- Each eligible context's pooled `(Eta, Lambda)` draws are re-sliced per
  factor (`Eta[:, :, h]`, `Lambda[:, h, :]` for each of the `N_FACTORS`
  factors), together with that factor's own `AlphaInd[h]` draws (a new
  read from the same `posterior.h5` files, via `HmscFit.alpha_samples`,
  not previously used by this protocol's training scripts). Every
  context now contributes `N_FACTORS` separate training *units*
  (context, factor) instead of `1`, each with its own factor-conditioned
  training examples -- the "4x as many training examples per context"
  the preregistration's "What Changes" section describes.
- One `EtaLambdaFlowProposal` is trained, shared across every factor of
  every context (`nf=1`, `130`-dimensional, not `520`), conditioned on
  `(X, Y, AlphaInd[h])` -- `factor_scale` is a *per-draw* quantity (each
  pooled draw has its own `AlphaInd[h]`, since it varies sweep-to-sweep
  in the teacher chain), so context is re-encoded per training example,
  not once per context as in the joint design (see this script's
  `train_step`: `X`/`Y` are tiled to match each batch's per-draw
  `factor_scale`, then `encode_context` is called once, vectorized, over
  that batch).

`ALPHA_GRID_MAX = 100`: the spatial range grid has `101` points (indices
`0..100`), matching `pyhmsc.compiler._spatial_alphapw`'s `alpha_n = 100`
default (confirmed by reading that function) -- normalizing
`AlphaInd[h] / 100` gives `factor_scale` a `[0, 1]` range, matching the
augmented sampler's own normalization in
`pyhmsc/neural/eta_lambda_augmented_sampler.py`'s per-factor move.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from pyhmsc.neural.eta_lambda_joint_proposal import EtaLambdaFlowProposal
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset
from pyhmsc.posterior import HmscFit

N_SITES = 100
N_SPECIES = 30
# SIMULATOR_N_FACTORS is the *true*, ground-truth factor count used to
# generate each dataset's (X, Y) -- must stay at 2 to reproduce the exact
# same (X, Y) already used to generate the real posterior.h5 files this
# script reads (the simulator draws Eta/Lambda from the same seeded RNG
# stream before X/Y, so changing n_factors shifts X/Y too).
SIMULATOR_N_FACTORS = 2

# N_FACTORS is the *inference* factor count classical HMSC's own
# posterior inference actually converges to at this scope (frozen scope,
# see docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_nf_scope_amendment_2026-09-15.md).
# The per-factor redesign does NOT change this -- it changes how many
# separate M-H moves (and, here, training units) that scope is broken
# into per sweep/context.
N_FACTORS = 4

# The shared per-factor proposal's own dimensionality: one factor's
# slice of (Eta, Lambda) at a time.
PROPOSAL_NF = 1

ALPHA_GRID_MAX = 100.0

TEACHER_SAMPLES = 1000
TEACHER_TRANSIENT = 60000
TEACHER_THIN = 120
TEACHER_CHAINS = 4
ELIGIBILITY_DISCREPANCY_MAX = 0.05
ELIGIBILITY_MATCH_TOLERANCE = 1e-6

# Distinct from the joint design's 840900001/840900002 -- a different
# architecture and training-unit slicing, trained independently. Not
# from any sealed ledger block (network-init/shuffle seeds are ordinary
# training-reproducibility seeds, not MCMC draws).
NETWORK_SEED = 840900101
SHUFFLE_SEED = 840900102

INITIAL_LR = 1e-3
FINAL_LR = 1e-5
GRAD_CLIP_NORM = 5.0
HIDDEN_UNITS = 64
N_AUTOREGRESSIVE_STEPS = 4
MADE_HIDDEN_UNITS = (64, 64)


def _array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _induced_effect_posterior_mean(eta_chain: np.ndarray, lambda_chain: np.ndarray) -> np.ndarray:
    n_draws = eta_chain.shape[0]
    half = n_draws // 2
    induced = np.einsum("dsf,dfk->dsk", eta_chain[half:], lambda_chain[half:])
    return induced.mean(axis=0)


def _eligibility(eta_by_chain: np.ndarray, lambda_by_chain: np.ndarray) -> dict:
    induced_means = np.stack(
        [
            _induced_effect_posterior_mean(eta_by_chain[c], lambda_by_chain[c])
            for c in range(eta_by_chain.shape[0])
        ],
        axis=0,
    )
    across_chain_mean = induced_means.mean(axis=0)
    norm_reference = np.linalg.norm(across_chain_mean)
    per_chain = [
        float(np.linalg.norm(induced_means[c] - across_chain_mean) / max(norm_reference, 1e-8))
        for c in range(induced_means.shape[0])
    ]
    max_discrepancy = float(np.max(per_chain))
    eligible = bool(max_discrepancy <= ELIGIBILITY_DISCREPANCY_MAX)
    return {
        "per_chain_relative_discrepancy": per_chain,
        "max_relative_discrepancy": max_discrepancy,
        "eligible": eligible,
    }


def _load_teacher_chains_from_disk(context_seed: int, n_chains: int, run_root: Path):
    eta_chains, lambda_chains, alpha_chains = [], [], []
    for chain_index in range(n_chains):
        posterior_path = run_root / f"context_{context_seed}" / f"chain_{chain_index}" / "posterior.h5"
        fit = HmscFit.from_file(posterior_path)
        eta_chains.append(fit.eta_samples(level=0)[0])  # [draws, n_sites, nf]
        lambda_chains.append(fit.lambda_samples(level=0)[0])  # [draws, nf, n_species]
        alpha_chains.append(fit.alpha_samples(level=0)[0])  # [draws, nf]
    eta_by_chain = np.stack(eta_chains, axis=0)
    lambda_by_chain = np.stack(lambda_chains, axis=0)
    alpha_by_chain = np.stack(alpha_chains, axis=0)
    if eta_by_chain.shape[-1] != N_FACTORS or lambda_by_chain.shape[-2] != N_FACTORS:
        raise RuntimeError(
            f"context {context_seed}: Eta has {eta_by_chain.shape[-1]} factors, Lambda "
            f"has {lambda_by_chain.shape[-2]}, expected N_FACTORS={N_FACTORS} for both. "
            "Refusing to proceed with what would otherwise be a silent pooling/reshape "
            "corruption (see the nf-scope-amendment doc)."
        )
    if alpha_by_chain.shape[-1] != N_FACTORS:
        raise RuntimeError(
            f"context {context_seed}: AlphaInd has {alpha_by_chain.shape[-1]} factors, "
            f"expected N_FACTORS={N_FACTORS}. Refusing to proceed with what would "
            "otherwise be a silent pooling/reshape corruption -- the same failure mode "
            "already caught once for Eta/Lambda, now checked for AlphaInd too since this "
            "script is the first to read it."
        )
    return eta_by_chain, lambda_by_chain, alpha_by_chain


def _cosine_lr(step: int, total_steps: int) -> float:
    progress = min(step / max(total_steps - 1, 1), 1.0)
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return FINAL_LR + (INITIAL_LR - FINAL_LR) * cosine


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True,
                         help="Workdir of the already-completed LUMI production-training run (job 21910928).")
    parser.add_argument("--source-report", type=Path, required=True,
                         help="The (interim, mcmc-complete) report JSON from that run.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-units", type=int, default=12,
                         help="Batch size in (context, factor) training units, not contexts -- "
                              "each eligible context contributes N_FACTORS units.")
    parser.add_argument("--draws-per-step", type=int, default=256)
    parser.add_argument("--hidden-units", type=int, default=HIDDEN_UNITS)
    parser.add_argument("--workdir", type=Path,
                         default=Path("/private/tmp/eta_lambda_joint_proposal_v0_1_per_factor_production_training"))
    parser.add_argument("--report", type=Path,
                         default=Path("docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_per_factor_production_training_2026-09-18.json"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    source = json.loads(args.source_report.read_text())

    assert source["protocol"] == "neural_hmsc_eta_lambda_joint_proposal_v0_1"
    assert source["stage"] == "production_training"
    assert source["n_contexts"] == 72
    assert source["n_contexts_mcmc_completed"] == 72
    assert source["teacher_mcmc"]["transient"] == TEACHER_TRANSIENT
    assert source["teacher_mcmc"]["thin"] == TEACHER_THIN
    assert source["teacher_mcmc"]["chains"] == TEACHER_CHAINS
    assert source["decision"] == "production_training_closed_insufficient_eligible_contexts"

    report: dict = {
        "protocol": "neural_hmsc_eta_lambda_joint_proposal_v0_1",
        "stage": "per_factor_production_training",
        "redesign": "per_factor_block",
        "corpus_source": "existing_lumi_run_21910928_reused_no_mcmc_rerun",
        "source_report_path": str(args.source_report),
        "full_production_n_contexts": source["full_production_n_contexts"],
        "n_contexts_considered": source["n_contexts"],
        "n_factors": N_FACTORS,
        "proposal_nf": PROPOSAL_NF,
        "is_full_scale": args.epochs == 200,
        "teacher_mcmc": source["teacher_mcmc"],
        "eligibility_discrepancy_max": ELIGIBILITY_DISCREPANCY_MAX,
        "draws_per_step": args.draws_per_step,
        "contexts": [],
    }

    args.workdir.mkdir(parents=True, exist_ok=True)
    run_root = args.run_root

    eligible_units = []
    n_eligible_contexts = 0
    for record in source["contexts"]:
        if not record["eligible"]:
            continue
        context_seed = record["context_seed"]
        teacher_seeds = record["teacher_seeds"]

        dataset = simulate_spatial_latent_effect_dataset(
            n_sites=N_SITES, n_species=N_SPECIES, n_factors=SIMULATOR_N_FACTORS,
            distribution="probit", seed=context_seed,
        )
        fingerprint = _array_sha256(dataset.X.to_numpy(), dataset.Y.to_numpy())
        if fingerprint != record["corpus_fingerprint_sha256"]:
            raise RuntimeError(
                f"Context {context_seed}: regenerated dataset fingerprint does not match "
                f"the original run's recorded fingerprint -- refusing to proceed."
            )

        eta_by_chain, lambda_by_chain, alpha_by_chain = _load_teacher_chains_from_disk(
            context_seed, len(teacher_seeds), run_root
        )
        recomputed = _eligibility(eta_by_chain, lambda_by_chain)
        if abs(recomputed["max_relative_discrepancy"] - record["max_relative_discrepancy"]) > ELIGIBILITY_MATCH_TOLERANCE:
            raise RuntimeError(
                f"Context {context_seed}: recomputed eligibility "
                f"({recomputed['max_relative_discrepancy']}) does not match the original "
                f"run's recorded value ({record['max_relative_discrepancy']}) -- refusing "
                f"to proceed."
            )

        report["contexts"].append({
            "context_seed": context_seed,
            "teacher_seeds": teacher_seeds,
            "corpus_fingerprint_sha256": fingerprint,
            "finite": True,
            **recomputed,
        })
        assert eta_by_chain.shape[-1] == N_FACTORS
        assert lambda_by_chain.shape[-2] == N_FACTORS
        assert alpha_by_chain.shape[-1] == N_FACTORS
        pooled_eta = eta_by_chain.reshape(-1, N_SITES, N_FACTORS)
        pooled_lambda = lambda_by_chain.reshape(-1, N_FACTORS, N_SPECIES)
        pooled_alpha = alpha_by_chain.reshape(-1, N_FACTORS)
        n_pooled = pooled_eta.shape[0]
        if pooled_alpha.shape[0] != n_pooled:
            raise RuntimeError(
                f"context {context_seed}: pooled Eta has {n_pooled} draws, pooled AlphaInd "
                f"has {pooled_alpha.shape[0]} -- these must pool 1:1 from the same chains/draws."
            )
        X_tensor = tf.constant(dataset.X.to_numpy()[None, :, :], dtype=tf.float32)
        Y_tensor = tf.constant(dataset.Y.to_numpy()[None, :, :], dtype=tf.float32)

        for h in range(N_FACTORS):
            eligible_units.append({
                "context_seed": context_seed,
                "factor": h,
                "pooled_eta_h": tf.constant(pooled_eta[:, :, h:h + 1], dtype=tf.float32),
                "pooled_lambda_h": tf.constant(pooled_lambda[:, h:h + 1, :], dtype=tf.float32),
                "pooled_alpha_scale_h": tf.constant(
                    (pooled_alpha[:, h:h + 1].astype(np.float32) / ALPHA_GRID_MAX), dtype=tf.float32
                ),
                "n_pooled": n_pooled,
                "X_tensor": X_tensor,
                "Y_tensor": Y_tensor,
            })
        n_eligible_contexts += 1
        print(
            f"loaded context {context_seed}: max_discrepancy={recomputed['max_relative_discrepancy']:.4f} "
            f"(matches original run), contributed {N_FACTORS} training units",
            flush=True,
        )

    report["n_eligible_contexts"] = n_eligible_contexts
    report["n_training_units"] = len(eligible_units)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"wrote interim (pre-training) report to {args.report}; "
          f"{n_eligible_contexts} eligible contexts, {len(eligible_units)} training units loaded", flush=True)

    rng = np.random.default_rng(SHUFFLE_SEED)
    tf.random.set_seed(NETWORK_SEED)
    proposal = EtaLambdaFlowProposal(
        n_sites=N_SITES, n_species=N_SPECIES, nf=PROPOSAL_NF,
        hidden_units=args.hidden_units,
        n_autoregressive_steps=N_AUTOREGRESSIVE_STEPS,
        made_hidden_units=MADE_HIDDEN_UNITS,
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=INITIAL_LR, clipnorm=GRAD_CLIP_NORM)

    @tf.function
    def train_step(Xs, Ys, eta_subs, lambda_subs, alpha_scale_subs):
        with tf.GradientTape() as tape:
            losses = []
            for X, Y, eta_sub, lambda_sub, alpha_scale_sub in zip(Xs, Ys, eta_subs, lambda_subs, alpha_scale_subs):
                n_draws = tf.shape(eta_sub)[0]
                X_tiled = tf.tile(X, [n_draws, 1, 1])
                Y_tiled = tf.tile(Y, [n_draws, 1, 1])
                context_vector = proposal.encode_context(X_tiled, Y_tiled, factor_scale=alpha_scale_sub)
                log_prob = proposal.log_prob_from_context(eta_sub, lambda_sub, context_vector)
                losses.append(-tf.reduce_mean(log_prob))
            loss = tf.reduce_mean(tf.stack(losses))
        grads = tape.gradient(loss, proposal.trainable_variables)
        optimizer.apply_gradients(zip(grads, proposal.trainable_variables))
        return loss

    n_units = len(eligible_units)
    batches_per_epoch = max(1, -(-n_units // args.batch_units))
    total_steps = args.epochs * batches_per_epoch

    loss_history = []
    step = 0
    t_train_start = time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(n_units)
        epoch_losses = []
        for batch_start in range(0, n_units, args.batch_units):
            batch_indices = order[batch_start: batch_start + args.batch_units]
            optimizer.learning_rate.assign(_cosine_lr(step, total_steps))
            batch_units = [eligible_units[idx] for idx in batch_indices]
            batch_Xs = [u["X_tensor"] for u in batch_units]
            batch_Ys = [u["Y_tensor"] for u in batch_units]
            draw_indices = [
                rng.choice(u["n_pooled"], size=min(args.draws_per_step, u["n_pooled"]), replace=False)
                for u in batch_units
            ]
            batch_eta_subs = [
                tf.gather(u["pooled_eta_h"], idx) for u, idx in zip(batch_units, draw_indices)
            ]
            batch_lambda_subs = [
                tf.gather(u["pooled_lambda_h"], idx) for u, idx in zip(batch_units, draw_indices)
            ]
            batch_alpha_scale_subs = [
                tf.gather(u["pooled_alpha_scale_h"], idx) for u, idx in zip(batch_units, draw_indices)
            ]
            loss = train_step(batch_Xs, batch_Ys, batch_eta_subs, batch_lambda_subs, batch_alpha_scale_subs)
            epoch_losses.append(float(loss))
            step += 1
        mean_epoch_loss = float(np.mean(epoch_losses))
        loss_history.append(mean_epoch_loss)
        if epoch % 20 == 0 or epoch == args.epochs - 1:
            print(
                f"epoch {epoch}: loss={mean_epoch_loss:.4f} "
                f"lr={float(optimizer.learning_rate.numpy()):.2e}",
                flush=True,
            )

    report["training"] = {
        "epochs": args.epochs,
        "batch_size_units": args.batch_units,
        "draws_per_step": args.draws_per_step,
        "initial_lr": INITIAL_LR,
        "final_lr": FINAL_LR,
        "grad_clip_norm": GRAD_CLIP_NORM,
        "hidden_units": args.hidden_units,
        "train_wall_clock_seconds": time.time() - t_train_start,
        "loss_history_every_20_epochs": loss_history[::20] + [loss_history[-1]],
        "final_loss": loss_history[-1],
        "finite_final_loss": bool(np.isfinite(loss_history[-1])),
    }

    checkpoint_dir = args.workdir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.train.Checkpoint(proposal=proposal)
    checkpoint_path = checkpoint.save(str(checkpoint_dir / "eta_lambda_joint_proposal_v0_1_per_factor_production"))
    checkpoint_manifest_sha256 = _array_sha256(
        *[variable.numpy() for variable in proposal.trainable_variables]
    )
    report["checkpoint"] = {
        "path": str(checkpoint_path),
        "variable_manifest_sha256": checkpoint_manifest_sha256,
        "network_seed": NETWORK_SEED,
        "shuffle_seed": SHUFFLE_SEED,
    }

    report["decision"] = (
        "per_factor_production_training_complete_final_epoch_selected"
        if report["training"]["finite_final_loss"]
        else "per_factor_production_training_failed_nonfinite_loss"
    )
    report["explicit_non_claims"] = (
        f"Production training fits the shared per-factor encoder and MAF flow "
        f"proposal only, via conditional maximum-likelihood density estimation, "
        f"on the same {n_eligible_contexts} contexts LUMI job 21910928 found "
        f"eligible, re-sliced into {len(eligible_units)} (context, factor) "
        f"training units. It does not itself pass or fail the Fixed Validation "
        f"acceptance/parity/efficiency gates, and it never invokes the "
        f"Metropolis-Hastings machinery -- that is a separate, later evaluation "
        f"(stage 3: M-H acceptance recalibration at the new 130-dimensional "
        f"block size). neural_posterior=false and mh_target_corrected=true "
        f"throughout: this checkpoint is a proposal, never a standalone "
        f"posterior."
    )

    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"\nwrote {args.report}", flush=True)


if __name__ == "__main__":
    main()
