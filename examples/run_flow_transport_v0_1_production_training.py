"""Production training for the flow-matching transport-HMC candidate
(``neural_hmsc_flow_transport_v0_1``).

Opens the sealed production-training block (``821M``) reserved in
``docs/neural_hmsc_flow_transport_v0_1_seed_audit_2026-08-04.json.md``, per
the Frozen Training Objective section of
``docs/neural_hmsc_flow_transport_v0_1_preregistration_2026-08-04.md``. Per
that section's role rule, production training "fit[s] the frozen encoder and
flow-matching vector field by conditional flow matching only" -- it never
invokes HMC or the RK4 forward map; only ``FlowTransport.encode_context`` and
``flow_matching_loss`` are exercised here. The full transport-HMC pipeline
(including ``native_gibbs``/``identity_hmc``/``warm_start_only`` controls) is
evaluated later, at Fixed Validation, not by this script.

This script is meant to run at full scale on LUMI (see
``docs/lumi_flow_transport_v0_1_production_training_sbatch.sh``), not on a
laptop: 72 contexts x 4-chain MCMC plus 200 epochs of flow-matching training
is real compute, on the same scale that forced
``examples/run_nis_hmsc_v0_1_production_training.py`` onto LUMI. For local
smoke-testing before submitting to LUMI, override the scale with
``--n-contexts``/``--epochs``/``--min-eligible-contexts`` to a small value
(e.g. ``--n-contexts 9 --epochs 3 --min-eligible-contexts 1``); the CLI
defaults are the full frozen production settings.

Reused unchanged from ``neural_hmsc_importance_sampling_v0_1``'s already
disposable-gate-and-production-confirmed settings, per the preregistration's
Frozen Training Objective section ("Reuses the same production-training
corpus scale and teacher-MCMC settings ... already proven to reach the
eligibility bar (72/72) across this exact factorial"):

- the 9-cell covariate-shift x prevalence factorial and its concrete values;
- the teacher MCMC settings (``transient=40000, thin=80, samples=500,
  chains=4``) and the ``max_split_rhat <= 1.05`` / ``min_bulk_ess >= 200``
  eligibility bar;
- the Adam optimizer schedule (200 epochs, batch size 12 contexts, initial
  learning rate ``1e-3`` cosine-decayed to ``1e-5``, global gradient-norm
  clip ``5.0``).

One gap the preregistration leaves open, fixed here for the first time
exactly as ``run_nis_hmsc_v0_1_production_training.py`` fixed it: a required
minimum eligible-context count. Adopting that same script's ratio (60/72,
i.e. the same ~0.833 bar applied at this scope's 72-context scale) rather
than re-deriving a new number, since the underlying MCMC settings and
factorial are identical and already demonstrated 72/72 eligibility under M1.

Training-step design: each context's ``(X, Y)`` is encoded once per step (via
``FlowTransport.encode_context``), then a random subsample of its pooled
teacher draws (``--draws-per-step``, default 256 of the up to 2000 pooled per
context) is flattened across species (mirroring
``FlowTransport._flatten``'s convention: one row per species per draw) into
the ``(x1, context)`` pairs ``flow_matching_loss`` regresses against. This
reuses the same encode-once-per-context-per-step discipline that fixed
NIS-HMSC's OOM (see that script's module docstring), applied here to a
regression loss instead of a density loss.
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
from pyhmsc.neural.flow_transport import FlowTransport, flow_matching_loss
from pyhmsc.neural.generative_iid_mcmc import bulk_ess_values, split_rhat_values
from pyhmsc.neural.simulator import simulate_fixed_effect_dataset

N_SITES = 40
N_SPECIES = 75
N_COVARIATES = 3
BETA_SCALE = 0.75

# Reused unchanged from examples/run_flow_transport_v0_1_disposable_gate.py,
# which itself reused these unchanged from the closed NIS-HMSC protocol (see
# the preregistration's Frozen Generative Law section).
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
PRODUCTION_CONTEXT_SEEDS = list(range(821000001, 821000001 + FULL_N_CONTEXTS))
# One seed per context from the reserved 288-seed teacher block (4 chains x
# 72 contexts), matching the disposable gate's one-`sample()`-call-per-chain
# pattern; the remaining reserved seeds within each context's group of 4 are
# consumed here (unlike the disposable gate, which used only 4 of 4 per
# context already), so nothing here is unused headroom.
PRODUCTION_TEACHER_SEED_BLOCKS = [
    list(range(821100001 + 4 * i, 821100001 + 4 * i + 4)) for i in range(FULL_N_CONTEXTS)
]

TEACHER_SAMPLES = 500
# Identical to the closed NIS-HMSC protocol's recalibrated setting (see
# run_nis_hmsc_v0_1_production_training.py's TEACHER_TRANSIENT/TEACHER_THIN
# comment for the full diagnosis): transient=40000, thin=80 cleared even the
# worst-conditioned context (strong covariate shift, common prevalence) at
# ~59s/context on a laptop CPU. Reused verbatim per this protocol's Frozen
# Training Objective section, since the simulator, factorial, and teacher
# sampler are all unchanged from M1.
TEACHER_TRANSIENT = 40000
TEACHER_THIN = 80
TEACHER_CHAINS = 4
RHAT_MAX = 1.05
ESS_MIN = 200.0

# Same protocol-wide seeds as the disposable gate (not a new pair for this
# stage): see docs/neural_hmsc_flow_transport_v0_1_seed_audit_2026-08-04.json.md,
# which reserves one flow-network/shuffle pair for the whole protocol, mirroring
# NIS-HMSC's identical reuse of its own 810900001/002 pair across disposable
# and production.
NETWORK_SEED = 820900001
SHUFFLE_SEED = 820900002

INITIAL_LR = 1e-3
FINAL_LR = 1e-5
GRAD_CLIP_NORM = 5.0
HIDDEN_UNITS = 64
NUM_HEADS = 4
N_BLOCKS = 2
N_ODE_STEPS = 16  # unused during training (flow_matching_loss never calls RK4)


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
        teacher_seeds = PRODUCTION_TEACHER_SEED_BLOCKS[index]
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
                "teacher_seeds": teacher_seeds,
                "dataset": dataset,
                "design": _design_matrix(dataset),
                "fingerprint": _array_sha256(
                    dataset.X.to_numpy(), dataset.Y.to_numpy(), dataset.truth_beta.to_numpy()
                ),
            }
        )
    return contexts


def _run_teacher_chains(dataset, teacher_seeds: list[int], workdir: Path) -> np.ndarray:
    """Runs ``len(teacher_seeds)`` independently seeded single-chain teacher
    runs and stacks them into one ``[chains, draws, n_covariates, n_species]``
    array -- the same pattern
    ``examples/run_flow_transport_v0_1_disposable_gate.py`` uses, since
    ``HmscModel.sample``'s ``rng_seed`` sets one global seed per call (see
    that script's module docstring for why the reserved teacher-seed block
    has 4 distinct seeds per context rather than one)."""
    chain_draws = []
    for chain_index, teacher_seed in enumerate(teacher_seeds):
        model = HmscModel(Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit")
        fit = model.sample(
            samples=TEACHER_SAMPLES,
            transient=TEACHER_TRANSIENT,
            thin=TEACHER_THIN,
            chains=1,
            init="python-native",
            verbose=TEACHER_SAMPLES * TEACHER_THIN + TEACHER_TRANSIENT,
            workdir=workdir / f"chain_{chain_index}",
            rng_seed=teacher_seed,
        )
        chain_draws.append(fit.beta_samples())  # [1, draws, n_covariates, n_species]
    return np.concatenate(chain_draws, axis=0)  # [chains, draws, n_covariates, n_species]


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


def _flatten_teacher_draws(draws: tf.Tensor, context: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """``draws``: ``[K, n_covariates, n_species]``; ``context``:
    ``[n_species, context_dim]``. Returns ``(flat_x1, flat_context)`` of
    shape ``[K * n_species, ...]`` each -- the same flattening convention as
    ``FlowTransport._flatten``, reproduced here (rather than reused directly)
    since that method is keyed to HMC's ``[batch, n_covariates, n_species]``
    state layout while this is keyed to a pooled-draws layout of the same
    shape; the flattening itself is identical."""
    n_draws = tf.shape(draws)[0]
    n_species = tf.shape(draws)[2]
    flat_x1 = tf.reshape(tf.transpose(draws, [0, 2, 1]), [n_draws * n_species, N_COVARIATES])
    context_dim = context.shape[-1]
    flat_context = tf.reshape(
        tf.tile(context[None, :, :], [n_draws, 1, 1]), [n_draws * n_species, context_dim]
    )
    return flat_x1, flat_context


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-contexts", type=int, default=FULL_N_CONTEXTS)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-contexts", type=int, default=12)
    parser.add_argument("--draws-per-step", type=int, default=256)
    parser.add_argument("--min-eligible-contexts", type=int, default=60)
    parser.add_argument(
        "--hidden-units", type=int, default=HIDDEN_UNITS, help="encoder/flow hidden width"
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("/private/tmp/flow_transport_v0_1_production_training"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "docs/neural_hmsc_flow_transport_v0_1_production_training_2026-09-05.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report: dict = {
        "protocol": "neural_hmsc_flow_transport_v0_1",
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
            context["teacher_seeds"],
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
            "teacher_seeds": context["teacher_seeds"],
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
    # not lost if training is later killed by a wall-clock timeout -- the
    # same silent-timeout-data-loss failure mode NIS-HMSC's production
    # training hit (LUMI job 20587723) before this fix was adopted there.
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
    transport = FlowTransport(
        n_covariates=N_COVARIATES,
        hidden_units=args.hidden_units,
        num_heads=NUM_HEADS,
        n_blocks=N_BLOCKS,
        n_ode_steps=N_ODE_STEPS,
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=INITIAL_LR, clipnorm=GRAD_CLIP_NORM)

    # Compiled, not eager: NIS-HMSC's identical-scale training measured a
    # 4.3x speedup from compiling this same per-context-loop training step
    # (see run_nis_hmsc_v0_1_production_training.py's train_step comment);
    # reused here for the same reason, on a structurally similar loop.
    @tf.function
    def train_step(Xs, Ys, subsamples):
        with tf.GradientTape() as tape:
            losses = []
            for X, Y, subsample in zip(Xs, Ys, subsamples):
                context_vector = transport.encode_context(X, Y)
                flat_x1, flat_context = _flatten_teacher_draws(subsample, context_vector)
                loss = flow_matching_loss(transport.vector_field, flat_x1, flat_context)
                losses.append(loss)
            loss = tf.reduce_mean(tf.stack(losses))
        grads = tape.gradient(loss, transport.trainable_variables)
        optimizer.apply_gradients(zip(grads, transport.trainable_variables))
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
        "hidden_units": args.hidden_units,
        "train_wall_clock_seconds": time.time() - t_train_start,
        "loss_history_every_20_epochs": loss_history[::20] + [loss_history[-1]],
        "final_loss": loss_history[-1],
        "finite_final_loss": bool(np.isfinite(loss_history[-1])),
    }

    checkpoint_dir = args.workdir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.train.Checkpoint(transport=transport)
    checkpoint_path = checkpoint.save(str(checkpoint_dir / "flow_transport_v0_1_production"))
    checkpoint_manifest_sha256 = _array_sha256(
        *[variable.numpy() for variable in transport.trainable_variables]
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
        "Production training fits the encoder and flow-matching vector field "
        "only, via conditional flow matching. It does not itself pass or "
        "fail the fixed-validation acceptance/parity/efficiency gates -- "
        "those are a separate, later evaluation (against the identity_hmc, "
        "warm_start_only, and native_gibbs controls, none of which are "
        "trained), not run by this script. neural_posterior=false and "
        "mcmc_target_corrected=true throughout: this checkpoint is a "
        "transport, never a standalone posterior."
    )

    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"\nwrote {args.report}", flush=True)


if __name__ == "__main__":
    main()
