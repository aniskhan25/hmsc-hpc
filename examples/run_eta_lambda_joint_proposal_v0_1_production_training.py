"""Production training for `neural_hmsc_eta_lambda_joint_proposal_v0_1`
Milestone 1.

Opens the sealed production-training block (`840200M`/`840300M`) reserved
in
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_seed_audit_2026-09-07.json.md`,
per the Frozen Training Objective section of
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_preregistration_2026-09-07.md`.
Per that section's role rule, production training fits the frozen
encoder and MAF flow proposal only, via conditional maximum-likelihood
density estimation -- it never invokes the Metropolis-Hastings machinery;
that is evaluated later, at Fixed Validation.

Teacher-chain sweep budget (`transient=60000, thin=120, samples=1000`, `4`
chains) is not assumed -- the single-dataset escalation procedure's own
level-1 setting (`transient=15000, thin=30`, `45000` total sweeps, see
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_teacher_chain_escalation_result_2026-09-09.md`)
was re-tested against the first `4` real production contexts and found
only `1/4` eligible (one severe outlier at `87%` discrepancy). Escalating
to the procedure's own untested level 3 (`180000` total sweeps) on those
same `4` contexts raised eligibility to `4/4`, with tight, consistent
discrepancies (`1.9%`-`3.2%`) -- see
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_production_training_smoketest_diagnosis_2026-09-09.md`
for the full re-calibration record. `180000` sweeps/chain is the
production setting this establishes, not the single-dataset escalation's
own level-1 result.

Per-context **eligibility** is assessed on that same identified quantity,
not naive R-hat/ESS on raw `Eta`/`Lambda`: `Eta`/`Lambda` are only
identified up to a rotation/sign/permutation of factors, so raw-parameter
R-hat can look arbitrarily bad even for a chain that has, in the sense
that actually matters (its contribution to the linear predictor),
converged perfectly. A context is eligible if its `4` teacher chains'
posterior-mean induced effects agree within the same `5%` relative-
discrepancy tolerance the escalation procedure used.

This protocol's frozen model scope has no factorial/diversity dimension
(unlike the fixed-effect-only protocols' covariate-shift x prevalence
grid) -- all `72` production contexts are independent replicates of the
same frozen configuration (100 sites, 30 species, one `spatial_full`
random level, 2 latent factors, probit), differing only by seed.

Training objective: conditional maximum-likelihood density estimation
(the same objective NIS-HMSC's `FixedEffectFlowProposal` used, since this
protocol's corrected architecture -- see
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_milestone_1b_ordinary_fixtures_2026-09-08.md`
-- is the same MAF-bijector family): encode `(X, Y)` once per context,
subsample pooled teacher `(Eta, Lambda)` draws per step, minimize the
negative mean log-density under `log_prob_from_context`. Optimizer
settings (Adam, cosine-decayed learning rate, gradient-norm clipping,
200 epochs, batch size 12 contexts) are carried over unvalidated from
NIS-HMSC/`flow_transport_v0_1` as a starting point -- the disposable gate
already confirmed finite, non-degenerate training mechanics at small
scale (see the module's own local smoke-test path via `--n-contexts`/
`--epochs`).

This is real compute (72 contexts x 4-chain MCMC at the escalation-
confirmed budget, plus 200 epochs of density-estimation training) and
belongs on LUMI (see
`docs/lumi_eta_lambda_joint_proposal_v0_1_production_training_sbatch.sh`),
not a laptop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from pyhmsc import HmscModel
from pyhmsc.neural.eta_lambda_joint_proposal import EtaLambdaFlowProposal
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

N_SITES = 100
N_SPECIES = 30
# SIMULATOR_N_FACTORS is the *true*, ground-truth factor count used to
# generate each dataset's (X, Y) -- unchanged at 2, since the real teacher
# draws already on disk were generated from data simulated at this value;
# changing it would regenerate different (X, Y) for the same seed (the
# simulator draws Eta/Lambda from the same seeded RNG stream before X/Y,
# so changing n_factors shifts everything downstream) and break every
# fingerprint check against the existing real data -- confirmed the hard
# way: an early version of this fix used N_FACTORS for both roles and
# every fingerprint check failed immediately.
#
# N_FACTORS is the *inference* factor count -- classical HMSC's own
# posterior inference, unconstrained, converges to nf=4 at this scope
# regardless of the true generative nf=2 (see
# docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_nf_scope_amendment_2026-09-15.md).
# This is what the classical model's nfMin/nfMax and the neural
# candidate's own architecture dimensionality must match -- amended from
# 2 to 4. nfMin=nfMax=N_FACTORS is pinned explicitly in model
# construction (not left to the compiler's own nfMax=4 default) so a
# future scope value can never again silently drift unnoticed.
SIMULATOR_N_FACTORS = 2
N_FACTORS = 4

FULL_N_CONTEXTS = 72
PRODUCTION_CONTEXT_SEEDS = list(range(840200001, 840200001 + FULL_N_CONTEXTS))
# 4 seeds per context from the reserved 576-seed block (headroom for up to
# 8/context was reserved; the escalation procedure confirmed 4 chains
# already give consistent, stabilized agreement, so only 288 of the 576
# reserved seeds are opened here).
PRODUCTION_TEACHER_SEED_BLOCKS = [
    list(range(840300001 + 4 * i, 840300001 + 4 * i + 4)) for i in range(FULL_N_CONTEXTS)
]

# Re-calibrated teacher-chain budget (not assumed) -- see the module
# docstring: the escalation procedure's own level-1 setting under-covered
# real production contexts; this is level 3, empirically re-confirmed.
TEACHER_SAMPLES = 1000
TEACHER_TRANSIENT = 60000
TEACHER_THIN = 120
TEACHER_CHAINS = 4
ELIGIBILITY_DISCREPANCY_MAX = 0.05  # same tolerance the escalation procedure used

NETWORK_SEED = 840900001
SHUFFLE_SEED = 840900002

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
    """``eta_chain``: ``[draws, n_sites, nf]``; ``lambda_chain``: ``[draws,
    nf, n_species]``. Second-half draws only. Returns ``[n_sites,
    n_species]``."""
    n_draws = eta_chain.shape[0]
    half = n_draws // 2
    induced = np.einsum("dsf,dfk->dsk", eta_chain[half:], lambda_chain[half:])
    return induced.mean(axis=0)


def _generate_production_corpus(n_contexts: int) -> list[dict]:
    if n_contexts <= 0 or n_contexts > FULL_N_CONTEXTS:
        raise ValueError(f"n_contexts must be in (0, {FULL_N_CONTEXTS}]")
    contexts = []
    for index in range(n_contexts):
        context_seed = PRODUCTION_CONTEXT_SEEDS[index]
        teacher_seeds = PRODUCTION_TEACHER_SEED_BLOCKS[index]
        dataset = simulate_spatial_latent_effect_dataset(
            n_sites=N_SITES,
            n_species=N_SPECIES,
            n_factors=SIMULATOR_N_FACTORS,
            distribution="probit",
            seed=context_seed,
        )
        contexts.append(
            {
                "context_seed": context_seed,
                "teacher_seeds": teacher_seeds,
                "dataset": dataset,
                "fingerprint": _array_sha256(
                    dataset.X.to_numpy(), dataset.Y.to_numpy()
                ),
            }
        )
    return contexts


def _run_teacher_chains(
    dataset, teacher_seeds: list[int], workdir: Path,
    teacher_transient: int = TEACHER_TRANSIENT, teacher_thin: int = TEACHER_THIN,
):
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
                "nfMin": N_FACTORS,
                "nfMax": N_FACTORS,
            }
        },
    )
    eta_chains, lambda_chains = [], []
    for chain_index, teacher_seed in enumerate(teacher_seeds):
        fit = model.sample(
            samples=TEACHER_SAMPLES,
            transient=teacher_transient,
            thin=teacher_thin,
            chains=1,
            init="python-native",
            verbose=teacher_transient + teacher_thin * TEACHER_SAMPLES,
            workdir=workdir / f"chain_{chain_index}",
            rng_seed=teacher_seed,
        )
        eta_chains.append(fit.eta_samples()[0])  # [draws, n_sites, nf]
        lambda_chains.append(fit.lambda_samples()[0])  # [draws, nf, n_species]
    eta_by_chain = np.stack(eta_chains, axis=0)
    lambda_by_chain = np.stack(lambda_chains, axis=0)
    # A real bug (see the nf-scope-amendment doc cited above) hid behind a
    # reshape that silently "succeeded" on the wrong factor count instead
    # of erroring -- never trust nf again without checking it directly
    # against the data.
    if eta_by_chain.shape[-1] != N_FACTORS or lambda_by_chain.shape[-2] != N_FACTORS:
        raise RuntimeError(
            f"Teacher chain factor count mismatch: Eta has {eta_by_chain.shape[-1]}, "
            f"Lambda has {lambda_by_chain.shape[-2]}, expected N_FACTORS={N_FACTORS} "
            "for all of them. Refusing to proceed with what would otherwise be a "
            "silent pooling/reshape corruption."
        )
    return eta_by_chain, lambda_by_chain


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


def _cosine_lr(step: int, total_steps: int) -> float:
    progress = min(step / max(total_steps - 1, 1), 1.0)
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return FINAL_LR + (INITIAL_LR - FINAL_LR) * cosine


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-contexts", type=int, default=FULL_N_CONTEXTS)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-contexts", type=int, default=12)
    parser.add_argument("--draws-per-step", type=int, default=256)
    parser.add_argument("--min-eligible-contexts", type=int, default=60)
    parser.add_argument("--hidden-units", type=int, default=HIDDEN_UNITS)
    parser.add_argument(
        "--teacher-transient", type=int, default=TEACHER_TRANSIENT,
        help="Override the escalation-confirmed teacher-chain transient (diagnostic use only).",
    )
    parser.add_argument(
        "--teacher-thin", type=int, default=TEACHER_THIN,
        help="Override the escalation-confirmed teacher-chain thin (diagnostic use only).",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("/private/tmp/eta_lambda_joint_proposal_v0_1_production_training"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_production_training_2026-09-09.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report: dict = {
        "protocol": "neural_hmsc_eta_lambda_joint_proposal_v0_1",
        "stage": "production_training",
        "n_contexts": args.n_contexts,
        "full_production_n_contexts": FULL_N_CONTEXTS,
        "is_full_scale": args.n_contexts == FULL_N_CONTEXTS and args.epochs == 200,
        "teacher_mcmc": {
            "samples": TEACHER_SAMPLES,
            "transient": args.teacher_transient,
            "thin": args.teacher_thin,
            "chains": TEACHER_CHAINS,
        },
        "eligibility_discrepancy_max": ELIGIBILITY_DISCREPANCY_MAX,
        "min_eligible_contexts_required": args.min_eligible_contexts,
        "draws_per_step": args.draws_per_step,
        "contexts": [],
    }

    args.workdir.mkdir(parents=True, exist_ok=True)
    contexts = _generate_production_corpus(args.n_contexts)
    eligible_contexts = []
    t_mcmc_start = time.time()
    for index, context in enumerate(contexts):
        eta_by_chain, lambda_by_chain = _run_teacher_chains(
            context["dataset"], context["teacher_seeds"],
            args.workdir / f"context_{context['context_seed']}",
            teacher_transient=args.teacher_transient, teacher_thin=args.teacher_thin,
        )
        finite = bool(np.isfinite(eta_by_chain).all() and np.isfinite(lambda_by_chain).all())
        eligibility = (
            _eligibility(eta_by_chain, lambda_by_chain)
            if finite
            else {"per_chain_relative_discrepancy": None, "max_relative_discrepancy": None, "eligible": False}
        )
        record = {
            "context_seed": context["context_seed"],
            "teacher_seeds": context["teacher_seeds"],
            "corpus_fingerprint_sha256": context["fingerprint"],
            "finite": finite,
            **eligibility,
        }
        report["contexts"].append(record)
        print(
            f"[{index + 1}/{args.n_contexts}] context {context['context_seed']}: "
            f"finite={finite} eligible={eligibility['eligible']} "
            f"max_discrepancy={eligibility['max_relative_discrepancy']}",
            flush=True,
        )
        if eligibility["eligible"]:
            eligible_contexts.append(
                {**context, "eta_by_chain": eta_by_chain, "lambda_by_chain": lambda_by_chain}
            )
        # Written after every context, not just once at the end: a job that
        # is killed mid-MCMC (e.g. a SLURM timeout) still leaves every
        # context computed so far on disk, instead of losing the whole run.
        report["n_contexts_mcmc_completed"] = index + 1
        report["mcmc_wall_clock_seconds_so_far"] = time.time() - t_mcmc_start
        report["mcmc_in_progress"] = (index + 1) < args.n_contexts
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    report["mcmc_wall_clock_seconds"] = time.time() - t_mcmc_start
    report["n_eligible_contexts"] = len(eligible_contexts)
    report["mcmc_in_progress"] = False

    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"wrote interim (pre-training) report to {args.report}", flush=True)

    if len(eligible_contexts) < args.min_eligible_contexts:
        report["decision"] = "production_training_closed_insufficient_eligible_contexts"
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(json.dumps(report, indent=2, sort_keys=True))
        print(f"\nwrote {args.report}", flush=True)
        return

    rng = np.random.default_rng(SHUFFLE_SEED)
    for context in eligible_contexts:
        # Derive the pooling shape from the data's own actual dimensions,
        # not a separately-maintained constant -- reshape() does not
        # error on a wrong-but-evenly-dividing target shape, it silently
        # scrambles the data instead (this exact bug already happened
        # once here with a hardcoded N_FACTORS; see the nf-scope-amendment
        # doc). eta_by_chain/lambda_by_chain shapes were already verified
        # against N_FACTORS in _run_teacher_chains, so this is now a
        # true no-op assertion, not a silent trust.
        assert context["eta_by_chain"].shape[-1] == N_FACTORS
        assert context["lambda_by_chain"].shape[-2] == N_FACTORS
        pooled_eta = context["eta_by_chain"].reshape(-1, N_SITES, N_FACTORS)
        pooled_lambda = context["lambda_by_chain"].reshape(-1, N_FACTORS, N_SPECIES)
        context["pooled_eta"] = tf.constant(pooled_eta, dtype=tf.float32)
        context["pooled_lambda"] = tf.constant(pooled_lambda, dtype=tf.float32)
        context["n_pooled"] = pooled_eta.shape[0]
        context["X_tensor"] = tf.constant(
            context["dataset"].X.to_numpy()[None, :, :], dtype=tf.float32
        )
        context["Y_tensor"] = tf.constant(
            context["dataset"].Y.to_numpy()[None, :, :], dtype=tf.float32
        )

    tf.random.set_seed(NETWORK_SEED)
    proposal = EtaLambdaFlowProposal(
        n_sites=N_SITES,
        n_species=N_SPECIES,
        nf=N_FACTORS,
        hidden_units=args.hidden_units,
        n_autoregressive_steps=N_AUTOREGRESSIVE_STEPS,
        made_hidden_units=MADE_HIDDEN_UNITS,
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=INITIAL_LR, clipnorm=GRAD_CLIP_NORM)

    @tf.function
    def train_step(Xs, Ys, eta_subs, lambda_subs):
        with tf.GradientTape() as tape:
            losses = []
            for X, Y, eta_sub, lambda_sub in zip(Xs, Ys, eta_subs, lambda_subs):
                context_vector = proposal.encode_context(X, Y)
                log_prob = proposal.log_prob_from_context(eta_sub, lambda_sub, context_vector)
                losses.append(-tf.reduce_mean(log_prob))
            loss = tf.reduce_mean(tf.stack(losses))
        grads = tape.gradient(loss, proposal.trainable_variables)
        optimizer.apply_gradients(zip(grads, proposal.trainable_variables))
        return loss

    n_eligible = len(eligible_contexts)
    batches_per_epoch = max(1, -(-n_eligible // args.batch_contexts))
    total_steps = args.epochs * batches_per_epoch

    loss_history = []
    step = 0
    t_train_start = time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(n_eligible)
        epoch_losses = []
        for batch_start in range(0, n_eligible, args.batch_contexts):
            batch_indices = order[batch_start : batch_start + args.batch_contexts]
            optimizer.learning_rate.assign(_cosine_lr(step, total_steps))
            batch_contexts = [eligible_contexts[idx] for idx in batch_indices]
            batch_Xs = [c["X_tensor"] for c in batch_contexts]
            batch_Ys = [c["Y_tensor"] for c in batch_contexts]
            draw_indices = [
                rng.choice(c["n_pooled"], size=min(args.draws_per_step, c["n_pooled"]), replace=False)
                for c in batch_contexts
            ]
            batch_eta_subs = [
                tf.gather(c["pooled_eta"], idx) for c, idx in zip(batch_contexts, draw_indices)
            ]
            batch_lambda_subs = [
                tf.gather(c["pooled_lambda"], idx) for c, idx in zip(batch_contexts, draw_indices)
            ]
            loss = train_step(batch_Xs, batch_Ys, batch_eta_subs, batch_lambda_subs)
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
        "batch_size_contexts": args.batch_contexts,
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
    checkpoint_path = checkpoint.save(str(checkpoint_dir / "eta_lambda_joint_proposal_v0_1_production"))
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
        "production_training_complete_final_epoch_selected"
        if report["training"]["finite_final_loss"]
        else "production_training_failed_nonfinite_loss"
    )
    report["explicit_non_claims"] = (
        "Production training fits the encoder and MAF flow proposal only, "
        "via conditional maximum-likelihood density estimation. It does "
        "not itself pass or fail the Fixed Validation acceptance/parity/"
        "efficiency gates, and it never invokes the Metropolis-Hastings "
        "machinery -- that is a separate, later evaluation, not run by "
        "this script. neural_posterior=false and mh_target_corrected=true "
        "throughout: this checkpoint is a proposal, never a standalone "
        "posterior."
    )

    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"\nwrote {args.report}", flush=True)


if __name__ == "__main__":
    main()
