"""Catalog entry H7 (docs/neural_hmsc_alternatives_exploration_2026-12-06.md):
"was the project's one genuinely encouraging diffusion result (step 1 of
the closed eta_lambda-diffusion-SBI line, 0.996 association-truth
correlation, NON-AMORTIZED -- trained on real HMC samples from ONE fixed
context) ever tested as an actual MH-style proposal, or via log-density
proximity to the true target?"

Archive check first (2026-12-06): confirmed by reading
docs/eta_lambda_diffusion_sbi_go_no_go_review_2026-09-29.md and the
scripts it references that this was NEVER tested. Step 7
(examples/run_eta_lambda_diffusion_go_no_go_step7.py) DID run exactly this
kind of log-density-gap check -- but against the AMORTIZED model (step
4's config, a ContextEncoder trained across many simulated contexts),
confirmed by its own code: "training amortized diffusion model (step 4's
config)...". It never touched the non-amortized, single-context model
that is the one documented positive result in the whole line. No model
checkpoint survives from step 1 (searched the repo; none exist), so this
re-trains step 1's EXACT config (same seed, same tiny architecture, same
fixture) rather than reusing a saved artifact.

Method: reproduces step 1 exactly (sanity-checks against its reported
0.996 association-truth correlation), then applies step 7's own
already-established log-density-gap methodology
(`oracle_hmc_target_log_prob_fn`, diffusion draws vs. a FRESH independent
gold-standard HMC chain vs. a naive prior-scale baseline) to this
non-amortized model instead of the amortized one step 7 actually used.

A true Metropolis-Hastings acceptance rate is NOT computed here -- that
needs the diffusion model's own sample density, which the original review
already flagged as intractable for a standard ancestral DDPM sampler
without additional machinery (probability-flow-ODE + Hutchinson trace
estimation) that was never built. The log-density gap is the same honest,
already-validated proxy this project's own step 7 used for exactly this
question, not a new invention.

No production file touched; no preregistration (matches the rest of this
closed review line's own discipline).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from pyhmsc.neural.eta_lambda_diffusion import (
    DiffusionSchedule,
    MlpScoreNetwork,
    ancestral_sample,
    denoising_score_matching_loss,
)
from pyhmsc.neural.eta_lambda_hmc import oracle_hmc_target_log_prob_fn, run_oracle_hmc
from pyhmsc.neural.eta_lambda_joint_proposal import eta_lambda_dim, flatten_eta_lambda, unflatten_eta_lambda

# Exactly step 1's config/seed, reproduced faithfully.
SEED = 91000001
N_SITES = 16
N_SPECIES = 10
NF = 2
DTYPE = tf.float64

GOLD_CHAINS = 8
GOLD_BURNIN = 2000
GOLD_RESULTS = 4000

DIFFUSION_STEPS = 200
TRAIN_STEPS = 4000
BATCH_SIZE = 256
LEARNING_RATE = 2e-4

# New: a fresh, independent gold-standard chain for the log-density-gap
# reference (step 7's method), separate from the chain used for training,
# so a "close to training points" artifact can't masquerade as "close to
# the target's typical set".
EVAL_GOLD_CHAINS = 4
EVAL_GOLD_BURNIN = 1000
EVAL_GOLD_RESULTS = 1000
DIFFUSION_EVAL_DRAWS = 500
BASELINE_DRAWS = 500


def _build_fixture_with_known_truth(rng: np.random.Generator):
    Beta = tf.constant(rng.normal(size=(3, N_SPECIES)), dtype=DTYPE)
    iD = tf.ones([N_SITES, N_SPECIES], dtype=DTYPE)
    X = tf.constant(
        np.column_stack([np.ones(N_SITES), rng.normal(size=N_SITES), rng.normal(size=N_SITES)]),
        dtype=DTYPE,
    )
    iWg_at_alpha = tf.constant(np.stack([np.eye(N_SITES) for _ in range(NF)], axis=0), dtype=DTYPE)
    detWg_at_alpha = tf.zeros([NF], dtype=DTYPE)
    nu, a1, a2 = 3.0, 2.0, 3.0
    Psi = tf.constant(rng.gamma(nu / 2.0, 1.0 / (nu / 2.0), size=(NF, N_SPECIES)), dtype=DTYPE)
    delta0 = rng.gamma(a1, 1.0, size=(1,))
    delta_rest = rng.gamma(a2, 1.0, size=(NF - 1,))
    Delta = tf.constant(np.concatenate([delta0, delta_rest])[:, None], dtype=DTYPE)
    tau = tf.math.cumprod(tf.reshape(Delta, [-1]))

    Eta_true = tf.constant(rng.normal(size=(N_SITES, NF)), dtype=DTYPE)
    lambda_sd = np.asarray(1.0 / tf.sqrt(Psi * tau[:, None]))
    Lambda_true = tf.constant(rng.normal(size=(NF, N_SPECIES)) * lambda_sd, dtype=DTYPE)

    LFix = tf.matmul(X, Beta)
    random_effect_true = tf.matmul(Eta_true, Lambda_true)
    noise = tf.constant(rng.normal(size=(N_SITES, N_SPECIES)), dtype=DTYPE)
    Z = LFix + random_effect_true + noise

    fixture = dict(
        Beta=Beta, Z=Z, iD=iD, X=X, iWg_at_alpha=iWg_at_alpha,
        detWg_at_alpha=detWg_at_alpha, Psi=Psi, Delta=Delta,
    )
    return fixture, Eta_true, Lambda_true


def _association(Lambda: np.ndarray) -> np.ndarray:
    return np.einsum("...hs,...ht->...st", Lambda, Lambda)


def _run_gold_hmc(target_log_prob_fn, dim, *, n_chains, burnin, results, seed):
    init_rng = np.random.default_rng(seed)
    initial_eta = init_rng.normal(size=(n_chains, N_SITES, NF))
    initial_lambda = init_rng.normal(size=(n_chains, NF, N_SPECIES))
    initial_state = flatten_eta_lambda(
        tf.constant(initial_eta, dtype=DTYPE), tf.constant(initial_lambda, dtype=DTYPE),
        n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
    )
    samples, acceptance = run_oracle_hmc(
        target_log_prob_fn, initial_state,
        num_results=results, num_burnin_steps=burnin,
        num_leapfrog_steps=10, step_size=0.01, target_accept_prob=0.80, seed=seed + 1,
    )
    flat = np.asarray(samples).reshape(-1, dim)
    mean_accept = float(np.mean(np.minimum(1.0, np.exp(np.asarray(acceptance)))))
    return flat, mean_accept


def main() -> None:
    rng = np.random.default_rng(SEED)
    fixture, Eta_true, Lambda_true = _build_fixture_with_known_truth(rng)
    dim = eta_lambda_dim(N_SITES, N_SPECIES, NF)
    truth_association = _association(Lambda_true.numpy())

    target_log_prob_fn = oracle_hmc_target_log_prob_fn(n_sites=N_SITES, n_species=N_SPECIES, nf=NF, **fixture)

    print("=== Step 1 reproduction (training set) ===", flush=True)
    print("generating gold-standard HMC samples (training set)...", flush=True)
    train_gold_flat, train_accept = _run_gold_hmc(
        target_log_prob_fn, dim, n_chains=GOLD_CHAINS, burnin=GOLD_BURNIN, results=GOLD_RESULTS, seed=SEED + 1)
    print(f"  training-set gold samples: {train_gold_flat.shape}, mean acceptance={train_accept:.3f}", flush=True)

    train_gold_eta, train_gold_lambda = unflatten_eta_lambda(
        tf.constant(train_gold_flat, dtype=DTYPE), n_sites=N_SITES, n_species=N_SPECIES, nf=NF)
    train_gold_assoc_mean = _association(train_gold_lambda.numpy()).mean(axis=0)
    train_gold_corr = np.corrcoef(train_gold_assoc_mean.ravel(), truth_association.ravel())[0, 1]
    print(f"  gold-standard association-truth correlation (sanity check): {train_gold_corr:.4f}", flush=True)

    print("training non-amortized diffusion model via denoising score matching "
          "(step 1's exact config)...", flush=True)
    train_gold_flat_f32 = tf.constant(train_gold_flat, dtype=tf.float32)
    schedule = DiffusionSchedule(DIFFUSION_STEPS, dtype=tf.float32)
    score_network = MlpScoreNetwork(dim=dim, hidden_width=256, depth=4)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    n_gold = train_gold_flat_f32.shape[0]
    train_rng = np.random.default_rng(SEED + 3)
    for step in range(TRAIN_STEPS):
        idx = train_rng.integers(0, n_gold, size=BATCH_SIZE)
        batch = tf.gather(train_gold_flat_f32, idx)
        with tf.GradientTape() as tape:
            loss = denoising_score_matching_loss(score_network, schedule, batch, seed=None)
        grads = tape.gradient(loss, score_network.trainable_variables)
        optimizer.apply_gradients(zip(grads, score_network.trainable_variables))
        if step % 1000 == 0 or step == TRAIN_STEPS - 1:
            print(f"  step {step}: loss={float(loss):.4f}", flush=True)

    diffusion_samples_assoc = ancestral_sample(
        score_network, schedule, num_samples=4000, dim=dim, seed=SEED + 4, dtype=tf.float32
    ).numpy()
    _, diffusion_lambda_assoc = unflatten_eta_lambda(
        tf.constant(diffusion_samples_assoc, dtype=tf.float32), n_sites=N_SITES, n_species=N_SPECIES, nf=NF)
    diffusion_assoc_mean = _association(diffusion_lambda_assoc.numpy()).mean(axis=0)
    diffusion_assoc_corr = np.corrcoef(diffusion_assoc_mean.ravel(), truth_association.ravel())[0, 1]
    print(f"  diffusion-samples association-truth correlation (should reproduce ~0.996): "
          f"{diffusion_assoc_corr:.4f}", flush=True)

    print("\n=== NEW: log-target-density gap check (step 7's method, applied to the "
          "non-amortized model step 7 never touched) ===", flush=True)
    print("generating a FRESH, independent gold-standard HMC chain (not used for training)...", flush=True)
    eval_gold_flat, eval_accept = _run_gold_hmc(
        target_log_prob_fn, dim, n_chains=EVAL_GOLD_CHAINS, burnin=EVAL_GOLD_BURNIN,
        results=EVAL_GOLD_RESULTS, seed=SEED + 500000)
    gold_log_prob = target_log_prob_fn(tf.constant(eval_gold_flat, dtype=DTYPE)).numpy()
    print(f"  eval gold samples: {eval_gold_flat.shape}, mean acceptance={eval_accept:.3f}", flush=True)

    diffusion_eval_samples = ancestral_sample(
        score_network, schedule, num_samples=DIFFUSION_EVAL_DRAWS, dim=dim, seed=SEED + 600000, dtype=tf.float32
    ).numpy()
    diffusion_log_prob = target_log_prob_fn(tf.constant(diffusion_eval_samples, dtype=DTYPE)).numpy()

    baseline_rng = np.random.default_rng(SEED + 700000)
    baseline_state = flatten_eta_lambda(
        tf.constant(baseline_rng.normal(size=(BASELINE_DRAWS, N_SITES, NF)), dtype=DTYPE),
        tf.constant(baseline_rng.normal(size=(BASELINE_DRAWS, NF, N_SPECIES)), dtype=DTYPE),
        n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
    )
    baseline_log_prob = target_log_prob_fn(baseline_state).numpy()

    gold_median = float(np.median(gold_log_prob))
    diffusion_gap = float(np.median(diffusion_log_prob)) - gold_median
    baseline_gap = float(np.median(baseline_log_prob)) - gold_median

    print(f"\n=== SUMMARY (dim={dim}) ===")
    print(f"gold-standard (fresh chain) median log-prob: {gold_median:.1f}")
    print(f"non-amortized diffusion draws: median log-prob={float(np.median(diffusion_log_prob)):.1f}  "
          f"gap vs gold={diffusion_gap:+.2f} nats")
    print(f"naive prior baseline:          median log-prob={float(np.median(baseline_log_prob)):.1f}  "
          f"gap vs gold={baseline_gap:+.2f} nats")
    print(f"diffusion is {diffusion_gap - baseline_gap:+.2f} nats closer to (or further from, if negative) "
          f"the gold standard than the naive baseline, at median")
    if diffusion_gap > baseline_gap + 10:
        print("-> diffusion draws sit meaningfully closer to the target's typical set than random noise "
              "-- worth a real MH-acceptance follow-up.")
    else:
        print("-> diffusion draws are NOT meaningfully closer to the target's typical set than random noise "
              "-- same curse-of-dimensionality signature as the amortized model (step 7) and the closed "
              "independence-MH attempts, now confirmed for the non-amortized case too.")


if __name__ == "__main__":
    main()
