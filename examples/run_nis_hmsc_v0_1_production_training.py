"""Production training for Neural Importance Sampling HMSC (NIS-HMSC) M1.

Opens the sealed production-training block (`811M`) reserved in
``docs/neural_hmsc_importance_sampling_v0_1_seed_audit_2026-08-01.json.md``,
per the Frozen Training Objective section of
``docs/neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md``.

This script is meant to run at full scale on LUMI (see
``docs/lumi_nis_hmsc_v0_1_production_training_sbatch.sh``), not on a laptop:
72 contexts x 4-chain MCMC plus 200 epochs of flow training is real compute.
For local smoke-testing before submitting to LUMI, override the scale with
``--n-contexts``/``--epochs``/``--min-eligible-contexts`` to a small value
(e.g. ``--n-contexts 9 --epochs 3 --min-eligible-contexts 1``); the CLI
defaults are the full frozen production settings.

The training step encodes each context's ``(X, Y)`` once per step (via
``FixedEffectFlowProposal.encode_context``) and reuses that context across a
*subsample* of its pooled teacher draws (``--draws-per-step``, default 256
of the up to 2000 pooled per context), rather than replaying the encoder once
per teacher draw. The first version of this script recomputed the encoder
once per draw and was killed by the OOM killer on a 12-context batch;
subsampling plus context reuse are the fix, not a workaround (see
``tests/test_neural_hmsc_importance_sampling_flow.py::test_log_prob_from_context_matches_log_prob_but_avoids_reencoding``
for the parity proof that this reuse is exact, not approximate).

Two gaps in the preregistration are fixed here for the first time, exactly
as the disposable-gate script fixed the factorial's concrete values (see
that script's docstring for the same pattern):

1. The factorial's concrete ``covariate_mean``/``covariate_scale``/
   ``intercept_mean`` values, reused unchanged from the disposable gate.
2. A minimum-eligible-context count. The preregistration named the
   per-context eligibility bar (split R-hat <= 1.05, bulk ESS >= 200 for
   every coefficient) but did not set a required minimum count, unlike the
   neural-transport protocol's explicit "at least 90 of 108". This script
   adopts the same ratio (90/108 ~= 0.833) applied to 72 contexts, giving a
   default minimum of 60 eligible contexts, and reports a training-closing
   decision rather than a qualified result if that bar is not met.

Teacher MCMC settings (500 retained draws/chain via thin=80, transient=40000,
4 chains) were recalibrated after the first full production run (see the
`TEACHER_TRANSIENT`/`TEACHER_THIN` comment below) by escalating on the
single worst-conditioned context from that run until it cleared the
eligibility bar: ~59s wall-clock on a laptop CPU at this setting, vs ~20s at
the original (insufficient) setting -- per-sweep cost is cheap, fixed
TF/graph overhead dominates. 72 contexts is still real time regardless of
hardware, which is exactly why this belongs on LUMI, not local.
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
from pyhmsc.neural.generative_iid_mcmc import bulk_ess_values, split_rhat_values
from pyhmsc.neural.importance_sampling import FixedEffectFlowProposal
from pyhmsc.neural.simulator import simulate_fixed_effect_dataset

N_SITES = 40
N_SPECIES = 75
N_COVARIATES = 3
BETA_SCALE = 0.75

# Reused unchanged from examples/run_nis_hmsc_v0_1_disposable_gate.py.
COVARIATE_SHIFT_LEVELS = {
    "none": {"covariate_mean": 0.0, "covariate_scale": 1.0},
    "moderate": {"covariate_mean": 1.0, "covariate_scale": 1.25},
    "strong": {"covariate_mean": 2.0, "covariate_scale": 1.5},
}
PREVALENCE_LEVELS = {
    "rare": -1.5,
    "moderate": 0.0,
    "common": 1.5,
}
CELLS = [
    (shift, prevalence)
    for shift in COVARIATE_SHIFT_LEVELS
    for prevalence in PREVALENCE_LEVELS
]
assert len(CELLS) == 9

FULL_N_CONTEXTS = 72  # 8 per cell
PRODUCTION_CONTEXT_SEEDS = list(range(811000001, 811000001 + FULL_N_CONTEXTS))
# One seed per context from the reserved 288-seed teacher block, matching the
# disposable gate's pattern; the remaining reserved seeds are unused headroom.
PRODUCTION_TEACHER_SEEDS = list(
    range(811100001, 811100001 + 4 * FULL_N_CONTEXTS, 4)
)

TEACHER_SAMPLES = 500
# transient=1000, thin=4 (checked only on one easy none-shift context) was
# not representative of the full factorial: the first full production run
# (LUMI job 20575991, 2026-08-02) got only 19/72 eligible contexts -- every
# moderate/strong covariate-shift cell failed on all 8 contexts (max R-hat up
# to 1.865), traced to partial data separation under strong covariate shift
# (up to 23% of species per context all-0 or all-1). Recalibrated by
# escalating transient/thin on the single worst-conditioned context
# (context_seed 811000065, strong/common, originally max R-hat 1.865, min
# ESS 19.1): transient=15000/thin=30 got moderate cells passing but strong
# cells still short (R-hat 1.068, ESS 97.5); transient=40000/thin=80 cleared
# even that worst context (R-hat 1.020, ESS 325.0) at ~59s wall-clock (vs
# ~20s at the original setting) -- per-sweep cost is cheap; the fixed ~20s
# TF/graph overhead dominates at this scale, not sweep count. See
# docs/neural_hmsc_importance_sampling_v0_1_production_training_811m_2026-08-02.md
# for the full diagnosis.
TEACHER_TRANSIENT = 40000
TEACHER_THIN = 80
TEACHER_CHAINS = 4
RHAT_MAX = 1.05
ESS_MIN = 200.0

NETWORK_SEED = 810900001
SHUFFLE_SEED = 810900002

INITIAL_LR = 1e-3
FINAL_LR = 1e-5
GRAD_CLIP_NORM = 5.0


def _array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _design_matrix(dataset) -> np.ndarray:
    raw = dataset.X.to_numpy()
    return np.column_stack([np.ones(raw.shape[0]), raw])


def _generate_production_corpus(n_contexts: int) -> list[dict]:
    if n_contexts <= 0 or n_contexts > FULL_N_CONTEXTS:
        raise ValueError(f"n_contexts must be in (0, {FULL_N_CONTEXTS}]")
    contexts_per_cell = FULL_N_CONTEXTS // len(CELLS)
    cell_order = [cell for cell in CELLS for _ in range(contexts_per_cell)]
    contexts = []
    for index in range(n_contexts):
        shift, prevalence = cell_order[index]
        shift_params = COVARIATE_SHIFT_LEVELS[shift]
        context_seed = PRODUCTION_CONTEXT_SEEDS[index]
        teacher_seed = PRODUCTION_TEACHER_SEEDS[index]
        dataset = simulate_fixed_effect_dataset(
            n_sites=N_SITES,
            n_species=N_SPECIES,
            distribution="probit",
            seed=context_seed,
            beta_scale=BETA_SCALE,
            covariate_mean=shift_params["covariate_mean"],
            covariate_scale=shift_params["covariate_scale"],
            intercept_mean=PREVALENCE_LEVELS[prevalence],
        )
        contexts.append(
            {
                "cell": {"covariate_shift": shift, "prevalence": prevalence},
                "context_seed": context_seed,
                "teacher_seed": teacher_seed,
                "dataset": dataset,
                "design": _design_matrix(dataset),
                "fingerprint": _array_sha256(
                    dataset.X.to_numpy(), dataset.Y.to_numpy(), dataset.truth_beta.to_numpy()
                ),
            }
        )
    return contexts


def _run_teacher_chains(dataset, teacher_seed: int, workdir: Path) -> np.ndarray:
    model = HmscModel(Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit")
    fit = model.sample(
        samples=TEACHER_SAMPLES,
        transient=TEACHER_TRANSIENT,
        thin=TEACHER_THIN,
        chains=TEACHER_CHAINS,
        init="python-native",
        verbose=TEACHER_SAMPLES * TEACHER_THIN + TEACHER_TRANSIENT,
        workdir=workdir,
        rng_seed=teacher_seed,
    )
    return fit.beta_samples()


def _eligibility(draws: np.ndarray) -> dict:
    flat = draws.reshape(draws.shape[0], draws.shape[1], -1)
    rhat = split_rhat_values(flat)
    ess = bulk_ess_values(flat)
    max_rhat = float(np.max(rhat))
    min_ess = float(np.min(ess))
    eligible = bool(max_rhat <= RHAT_MAX and min_ess >= ESS_MIN)
    return {"max_split_rhat": max_rhat, "min_bulk_ess": min_ess, "eligible": eligible}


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
    parser.add_argument(
        "--hidden-units", type=int, default=64, help="flow/encoder hidden width"
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("/private/tmp/nis_hmsc_v0_1_production_training"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "docs/neural_hmsc_importance_sampling_v0_1_production_training_2026-08-02.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report: dict = {
        "protocol": "neural_hmsc_importance_sampling_v0_1",
        "stage": "production_training",
        "n_contexts": args.n_contexts,
        "full_production_n_contexts": FULL_N_CONTEXTS,
        "is_full_scale": args.n_contexts == FULL_N_CONTEXTS and args.epochs == 200,
        "teacher_mcmc": {
            "samples": TEACHER_SAMPLES,
            "transient": TEACHER_TRANSIENT,
            "thin": TEACHER_THIN,
            "chains": TEACHER_CHAINS,
        },
        "eligibility_bar": {"max_split_rhat": RHAT_MAX, "min_bulk_ess": ESS_MIN},
        "min_eligible_contexts_required": args.min_eligible_contexts,
        "draws_per_step": args.draws_per_step,
        "contexts": [],
    }

    args.workdir.mkdir(parents=True, exist_ok=True)

    contexts = _generate_production_corpus(args.n_contexts)
    eligible_contexts = []
    t_mcmc_start = time.time()
    for index, context in enumerate(contexts):
        draws = _run_teacher_chains(
            context["dataset"],
            context["teacher_seed"],
            args.workdir / f"context_{context['context_seed']}",
        )
        finite = bool(np.isfinite(draws).all())
        eligibility = _eligibility(draws) if finite else {
            "max_split_rhat": None,
            "min_bulk_ess": None,
            "eligible": False,
        }
        record = {
            "cell": context["cell"],
            "context_seed": context["context_seed"],
            "teacher_seed": context["teacher_seed"],
            "corpus_fingerprint_sha256": context["fingerprint"],
            "finite": finite,
            **eligibility,
        }
        report["contexts"].append(record)
        print(
            f"[{index + 1}/{args.n_contexts}] context {context['context_seed']} "
            f"({context['cell']}): finite={finite} eligible={eligibility['eligible']} "
            f"max_rhat={eligibility['max_split_rhat']} min_ess={eligibility['min_bulk_ess']}",
            flush=True,
        )
        if eligibility["eligible"]:
            eligible_contexts.append({**context, "teacher_draws": draws})

    report["mcmc_wall_clock_seconds"] = time.time() - t_mcmc_start
    report["n_eligible_contexts"] = len(eligible_contexts)

    # Written now, before training starts, so the eligibility breakdown is
    # not lost if training is later killed by a wall-clock timeout -- a
    # previous run (LUMI job 20587723) completed all 72 contexts' MCMC but
    # timed out during training, and stdout buffering (fixed below) meant
    # even the eligibility counts were never flushed to the log.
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
        pooled = context["teacher_draws"].reshape(-1, N_COVARIATES, N_SPECIES)
        context["pooled_draws"] = tf.constant(pooled, dtype=tf.float32)
        context["n_pooled"] = pooled.shape[0]
        context["X_tensor"] = tf.constant(
            context["design"][None, :, :], dtype=tf.float32
        )
        context["Y_tensor"] = tf.constant(
            context["dataset"].Y.to_numpy()[None, :, :], dtype=tf.float32
        )

    tf.random.set_seed(NETWORK_SEED)
    proposal = FixedEffectFlowProposal(
        n_covariates=N_COVARIATES,
        hidden_units=args.hidden_units,
        made_hidden_units=(args.hidden_units, args.hidden_units),
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=INITIAL_LR, clipnorm=GRAD_CLIP_NORM)

    # Compiled, not eager: an eager per-context Python loop measured ~3.3s per
    # 12-context batch locally, versus ~0.77s compiled (4.3x) -- the
    # difference between the training phase finishing in ~13 minutes versus
    # not finishing at all. A previous run (LUMI job 20587723) completed all
    # 72 contexts' MCMC (~69 minutes) but still hit the 2-hour wall-clock
    # limit during training. Batch size is fixed at `args.batch_contexts`
    # (the last, possibly-smaller batch of an epoch triggers one additional
    # retrace, not a retrace every step).
    @tf.function
    def train_step(Xs, Ys, subsamples):
        with tf.GradientTape() as tape:
            losses = []
            for X, Y, subsample in zip(Xs, Ys, subsamples):
                context_vector = proposal.encode_context(X, Y)
                log_prob = proposal.log_prob_from_context(subsample, context_vector)
                losses.append(-tf.reduce_mean(log_prob))
            loss = tf.reduce_mean(tf.stack(losses))
        grads = tape.gradient(loss, proposal.trainable_variables)
        optimizer.apply_gradients(zip(grads, proposal.trainable_variables))
        return loss

    n_eligible = len(eligible_contexts)
    batches_per_epoch = max(1, -(-n_eligible // args.batch_contexts))  # ceil division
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
            batch_subsamples = [
                tf.gather(
                    c["pooled_draws"],
                    rng.choice(
                        c["n_pooled"],
                        size=min(args.draws_per_step, c["n_pooled"]),
                        replace=False,
                    ),
                )
                for c in batch_contexts
            ]
            loss = train_step(batch_Xs, batch_Ys, batch_subsamples)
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
        "train_wall_clock_seconds": time.time() - t_train_start,
        "loss_history_every_20_epochs": loss_history[::20] + [loss_history[-1]],
        "final_loss": loss_history[-1],
        "finite_final_loss": bool(np.isfinite(loss_history[-1])),
    }

    checkpoint_dir = args.workdir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.train.Checkpoint(proposal=proposal)
    checkpoint_path = checkpoint.save(str(checkpoint_dir / "nis_hmsc_v0_1_production"))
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
        "Production training fits the flow only. It does not itself pass or "
        "fail the fixed-validation ESS/Pareto-k-hat/posterior-parity/"
        "efficiency gates -- those are a separate, later evaluation, not "
        "run by this script."
    )

    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"\nwrote {args.report}", flush=True)


if __name__ == "__main__":
    main()
