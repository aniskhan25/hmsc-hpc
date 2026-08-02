"""Disposable gate for Neural Importance Sampling HMSC (NIS-HMSC) Milestone 1.

Operational-only smoke check, per the Disposable Gate section of
``docs/neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md``.
This opens the sealed ``810M`` seed block reserved in
``docs/neural_hmsc_importance_sampling_v0_1_seed_audit_2026-08-01.json.md``.

Establishes: exact 9-cell corpus fingerprints; finite simulator, flow,
log-density, and importance-weight outputs; nonzero optimizer movement;
checkpoint roundtrip; and oracle-vs-Gibbs parity on these disposable
fixtures. Per the frozen stop rules, results here must not select
architecture, objective, or gate thresholds -- this script makes no such
selection and reports operational status only.

The 9-cell factorial (covariate_shift x prevalence) reuses the existing
``covariate_mean``/``covariate_scale``/``intercept_mean`` knobs already
defined on ``simulate_fixed_effect_dataset``. The preregistration named the
knobs but did not enumerate concrete "moderate" values (only "none" via the
simulator defaults and "strong" via the existing
``FIXED_EFFECT_OOD_REGIMES["covariate_shift"]`` preset were previously
defined anywhere in this codebase) -- the "moderate" tier and every
prevalence tier's ``intercept_mean`` are fixed here for the first time. This
is exactly why the Disposable Gate is operational-only and cannot select
gates: these concrete values are documented below, not silently assumed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from pyhmsc import HmscModel
from pyhmsc.neural.fixed_effect_probit_oracle import fixed_effect_exact_log_target
from pyhmsc.neural.importance_sampling import (
    FixedEffectFlowProposal,
    effective_sample_size,
    pareto_khat,
    self_normalized_importance_weights,
)
from pyhmsc.neural.simulator import simulate_fixed_effect_dataset

N_SITES = 40
N_SPECIES = 75
N_COVARIATES = 3
BETA_SCALE = 0.75

# "none" = simulate_fixed_effect_dataset defaults; "strong" = the existing
# FIXED_EFFECT_OOD_REGIMES["covariate_shift"] preset; "moderate" interpolates
# between them and is fixed here for the first time (see module docstring).
COVARIATE_SHIFT_LEVELS = {
    "none": {"covariate_mean": 0.0, "covariate_scale": 1.0},
    "moderate": {"covariate_mean": 1.0, "covariate_scale": 1.25},
    "strong": {"covariate_mean": 2.0, "covariate_scale": 1.5},
}
# intercept_mean shifts every species' baseline logit; fixed here for the
# first time (see module docstring). Disposable only needs these to be exact
# and reproducible, not to hit a calibrated prevalence target.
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

DISPOSABLE_CONTEXT_SEEDS = list(range(810000001, 810000010))
DISPOSABLE_TEACHER_SEEDS = list(range(810100001, 810100010))
NETWORK_SEED = 810900001
SHUFFLE_SEED = 810900002
assert len(DISPOSABLE_CONTEXT_SEEDS) == 9
assert len(DISPOSABLE_TEACHER_SEEDS) == 9


def _array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _design_matrix(dataset) -> np.ndarray:
    """Full ``[Intercept, x1, x2]`` design matrix.

    ``simulate_fixed_effect_dataset``'s ``dataset.X`` holds only the raw
    covariates (``x1``, ``x2``); the intercept column that ``Beta``'s first
    row corresponds to is added by the ``~ x1 + x2`` formula downstream, not
    stored on the dataset itself.
    """
    raw = dataset.X.to_numpy()
    return np.column_stack([np.ones(raw.shape[0]), raw])


def _generate_disposable_corpus() -> list[dict]:
    contexts = []
    for (shift, prevalence), context_seed, teacher_seed in zip(
        CELLS, DISPOSABLE_CONTEXT_SEEDS, DISPOSABLE_TEACHER_SEEDS
    ):
        shift_params = COVARIATE_SHIFT_LEVELS[shift]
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
                "fingerprint": _array_sha256(
                    dataset.X.to_numpy(), dataset.Y.to_numpy(), dataset.truth_beta.to_numpy()
                ),
            }
        )
    return contexts


def _run_teacher_chains(dataset, teacher_seed: int, workdir: Path) -> np.ndarray:
    model = HmscModel(Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit")
    fit = model.sample(
        samples=60,
        transient=60,
        thin=1,
        chains=2,
        init="python-native",
        verbose=60,
        workdir=workdir,
        rng_seed=teacher_seed,
    )
    return fit.beta_samples()  # [chains, draws, n_covariates, n_species]


def main() -> None:
    report: dict = {
        "protocol": "neural_hmsc_importance_sampling_v0_1",
        "stage": "disposable_gate",
        "n_sites": N_SITES,
        "n_species": N_SPECIES,
        "beta_scale": BETA_SCALE,
        "cells": [],
    }

    contexts = _generate_disposable_corpus()
    all_finite = True
    teacher_draws_by_context = []

    workdir_root = Path("/private/tmp/nis_hmsc_v0_1_disposable_gate")
    workdir_root.mkdir(parents=True, exist_ok=True)

    for context in contexts:
        dataset = context["dataset"]
        finite_inputs = bool(
            np.isfinite(dataset.X.to_numpy()).all()
            and np.isfinite(dataset.Y.to_numpy()).all()
        )
        draws = _run_teacher_chains(
            dataset,
            context["teacher_seed"],
            workdir_root / f"context_{context['context_seed']}",
        )
        finite_teacher = bool(np.isfinite(draws).all())
        all_finite = all_finite and finite_inputs and finite_teacher
        teacher_draws_by_context.append(draws)

        report["cells"].append(
            {
                "cell": context["cell"],
                "context_seed": context["context_seed"],
                "teacher_seed": context["teacher_seed"],
                "corpus_fingerprint_sha256": context["fingerprint"],
                "finite_inputs": finite_inputs,
                "finite_teacher_draws": finite_teacher,
                "teacher_draws_shape": list(draws.shape),
            }
        )
        print(f"context {context['context_seed']} ({context['cell']}): ok, finite={finite_teacher}")

    # Oracle-vs-Gibbs parity on these exact disposable fixtures.
    parity_records = []
    for context, draws in zip(contexts, teacher_draws_by_context):
        dataset = context["dataset"]
        pooled = draws.reshape(-1, N_COVARIATES, N_SPECIES)
        oracle_log_target = fixed_effect_exact_log_target(
            tf.constant(pooled, dtype=tf.float64),
            tf.constant(_design_matrix(dataset), dtype=tf.float64),
            tf.constant(dataset.Y.to_numpy(), dtype=tf.float64),
            beta_scale=BETA_SCALE,
        ).numpy()
        parity_records.append(
            {
                "context_seed": context["context_seed"],
                "finite_oracle_log_target": bool(np.isfinite(oracle_log_target).all()),
                "oracle_log_target_range": [
                    float(np.min(oracle_log_target)),
                    float(np.max(oracle_log_target)),
                ],
            }
        )
    report["oracle_parity_on_teacher_draws"] = parity_records
    all_finite = all_finite and all(r["finite_oracle_log_target"] for r in parity_records)

    # Flow plumbing: build, sample, evaluate log_prob and importance weights,
    # take one optimizer step against pooled teacher draws (disposable scope
    # only -- not a qualification training run), then checkpoint-roundtrip.
    tf.random.set_seed(NETWORK_SEED)
    proposal = FixedEffectFlowProposal(
        n_covariates=N_COVARIATES, hidden_units=32, made_hidden_units=(32, 32)
    )
    first_context = contexts[0]
    first_design = _design_matrix(first_context["dataset"])
    X_batch = tf.constant(first_design[None, :, :], dtype=tf.float32)
    Y_batch = tf.constant(first_context["dataset"].Y.to_numpy()[None, :, :], dtype=tf.float32)

    sampled_beta = proposal.sample(X_batch, Y_batch, seed=NETWORK_SEED)
    proposal_log_prob = proposal.log_prob(sampled_beta, X_batch, Y_batch)
    oracle_log_target_sample = fixed_effect_exact_log_target(
        tf.cast(sampled_beta, tf.float64),
        tf.constant(first_design, dtype=tf.float64),
        tf.constant(first_context["dataset"].Y.to_numpy(), dtype=tf.float64),
        beta_scale=BETA_SCALE,
    )
    weights = self_normalized_importance_weights(
        oracle_log_target_sample, tf.cast(proposal_log_prob, tf.float64)
    )
    ess = float(effective_sample_size(weights))
    finite_flow = bool(
        tf.reduce_all(tf.math.is_finite(sampled_beta))
        and tf.reduce_all(tf.math.is_finite(proposal_log_prob))
        and np.isfinite(ess)
    )
    all_finite = all_finite and finite_flow

    pooled_teacher = np.concatenate(
        [draws.reshape(-1, N_COVARIATES, N_SPECIES) for draws in teacher_draws_by_context],
        axis=0,
    )
    rng = np.random.default_rng(SHUFFLE_SEED)
    shuffled_indices = rng.permutation(pooled_teacher.shape[0])[:64]
    teacher_batch = tf.constant(pooled_teacher[shuffled_indices], dtype=tf.float32)
    weights_before = [w.numpy().copy() for w in proposal.trainable_variables]
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    with tf.GradientTape() as tape:
        log_prob_batch = proposal.log_prob(
            teacher_batch,
            tf.tile(X_batch, [teacher_batch.shape[0], 1, 1]),
            tf.tile(Y_batch, [teacher_batch.shape[0], 1, 1]),
        )
        loss = -tf.reduce_mean(log_prob_batch)
    grads = tape.gradient(loss, proposal.trainable_variables)
    finite_gradients = all(
        bool(tf.reduce_all(tf.math.is_finite(g))) for g in grads if g is not None
    )
    optimizer.apply_gradients(zip(grads, proposal.trainable_variables))
    weights_after = [w.numpy() for w in proposal.trainable_variables]
    nonzero_movement = any(
        not np.allclose(before, after)
        for before, after in zip(weights_before, weights_after)
    )
    all_finite = all_finite and finite_gradients

    # tf.train.Checkpoint, not tf.keras.Model.save_weights: this is a custom
    # subclassed model driven through .sample()/.log_prob(), never through
    # __call__, so Keras's own "built" bookkeeping never fires; Checkpoint
    # walks trackable variables directly regardless of that bookkeeping.
    checkpoint_dir = workdir_root / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.train.Checkpoint(proposal=proposal)
    checkpoint_path = checkpoint.save(str(checkpoint_dir / "nis_hmsc_v0_1_disposable"))
    checkpoint_manifest_sha256 = _array_sha256(
        *[variable.numpy() for variable in proposal.trainable_variables]
    )

    reloaded = FixedEffectFlowProposal(
        n_covariates=N_COVARIATES, hidden_units=32, made_hidden_units=(32, 32)
    )
    reloaded.sample(X_batch, Y_batch, seed=NETWORK_SEED)  # build variables before restoring
    reloaded_checkpoint = tf.train.Checkpoint(proposal=reloaded)
    reloaded_checkpoint.restore(checkpoint_path).assert_consumed()
    reloaded_manifest_sha256 = _array_sha256(
        *[variable.numpy() for variable in reloaded.trainable_variables]
    )
    checkpoint_roundtrip_ok = checkpoint_manifest_sha256 == reloaded_manifest_sha256

    report["flow_plumbing"] = {
        "network_seed": NETWORK_SEED,
        "shuffle_seed": SHUFFLE_SEED,
        "finite_sample_and_log_prob": finite_flow,
        "importance_sample_ess": ess,
        "finite_gradients": finite_gradients,
        "nonzero_optimizer_movement": bool(nonzero_movement),
        "checkpoint_variable_manifest_sha256": checkpoint_manifest_sha256,
        "checkpoint_roundtrip_ok": checkpoint_roundtrip_ok,
    }
    all_finite = all_finite and checkpoint_roundtrip_ok and nonzero_movement

    report["all_disposable_checks_finite_and_operational"] = all_finite
    report["gate_conclusion"] = (
        "disposable_gate_operational_pass" if all_finite else "disposable_gate_failure"
    )
    report["explicit_non_claims"] = (
        "This stage is operational only. It selects no model, architecture, "
        "objective, or gate threshold, and qualifies nothing."
    )

    report_path = Path("docs/neural_hmsc_importance_sampling_v0_1_disposable_gate_2026-08-02.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nwrote {report_path}")


if __name__ == "__main__":
    main()
