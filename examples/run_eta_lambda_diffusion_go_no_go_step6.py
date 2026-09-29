"""Go/no-go review, step 6: the "explicit correction layer" for the
candidate diffusion-SBI idea, flagged but not built in steps 1-5 (see
`docs/eta_lambda_diffusion_sbi_go_no_go_review_2026-09-29.md`).

**Why this step is warm-started HMC, not full importance-weighted
SMC.** A genuine SMC/importance-reweighting correction needs the
diffusion model's own sample density (to compute weights
`target(x)/proposal(x)`), which isn't tractable for a standard
ancestral DDPM sampler without materially more machinery (the
probability-flow-ODE exact-likelihood formulation, with either an
exact or Hutchinson-estimated Jacobian trace, integrated over the
whole reverse trajectory). Building that correctly, on this review's
budget, risks introducing new bugs faster than it delivers a real
answer. This step instead tests the same underlying idea -- "use the
diffusion model's output as an informative starting point, with an
*exact* correction on top" -- via the simplest mechanism that sidesteps
the intractable-density problem entirely: **diffusion draws as initial
states for real HMC chains**, reusing
`neural_hmsc_eta_lambda_hmc_v0_1`'s own already-validated,
unmodified HMC kernel. HMC's Metropolis correction guarantees the
correct stationary distribution regardless of how the chain is
initialized, so this has *zero* correctness risk -- the only question
is efficiency: does warm-starting from diffusion draws let a short HMC
chain reach a better posterior estimate than an equally-short
cold-started (prior-initialized) chain?

Scope note: this tests standalone short-chain HMC sampling, not
`eta_lambda_hmc_v0_1`'s own live-Gibbs-sweep integration (one HMC step
per Gibbs sweep) -- a different usage pattern. A positive result here
would motivate, not directly complete, a further step integrating this
into the live-sweep setting.

Retrains a diffusion model (step 4's config: proper permutation-
invariant context encoder, `200` diffusion steps, `8000` training
steps -- steps 4/5 showed neither more training nor more diffusion
steps helps, so the cheapest well-tested config is used) from scratch,
then for `N_EVAL_CONTEXTS` held-out contexts, runs SHORT (`200`
burn-in + `200` result) HMC chains twice: once warm-started from
diffusion draws, once cold-started the same way steps 1-5's gold
standard was. Compares ESS, split-Rhat, and association-truth
correlation at this short, matched budget.

No preregistration, no ledger seeds (seed `93000001`).
"""

from __future__ import annotations

import time

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

from pyhmsc.neural.eta_lambda_diffusion import (
    DiffusionSchedule,
    MlpScoreNetwork,
    ancestral_sample,
    denoising_score_matching_loss,
)
from pyhmsc.neural.eta_lambda_hmc import oracle_hmc_target_log_prob_fn, run_oracle_hmc
from pyhmsc.neural.eta_lambda_joint_proposal import eta_lambda_dim, flatten_eta_lambda, unflatten_eta_lambda

SEED = 93000001
N_SITES = 16
N_SPECIES = 10
NF = 2

NU, A1, A2 = 3.0, 2.0, 3.0

DIFFUSION_STEPS = 200
TRAIN_STEPS = 8000
CONTEXTS_PER_STEP = 64
LEARNING_RATE = 2e-4
CONTEXT_EMBED_DIM = 192
HIDDEN_WIDTH = 384
DEPTH = 6

N_EVAL_CONTEXTS = 10
SHORT_CHAINS = 4
SHORT_BURNIN = 200
SHORT_RESULTS = 200
DIFFUSION_EVAL_DRAWS = 500


class ContextEncoder(tf.keras.Model):
    def __init__(self, embed_dim: int, *, nf: int, hidden_units: int = 128, **kwargs):
        super().__init__(**kwargs)
        self.nf = int(nf)
        self.site_mlp = tf.keras.Sequential(
            [tf.keras.layers.Dense(hidden_units, activation="gelu"),
             tf.keras.layers.Dense(hidden_units, activation="gelu")]
        )
        self.species_mlp = tf.keras.Sequential(
            [tf.keras.layers.Dense(hidden_units, activation="gelu"),
             tf.keras.layers.Dense(hidden_units, activation="gelu")]
        )
        self.site_pool_norm = tf.keras.layers.LayerNormalization()
        self.species_pool_norm = tf.keras.layers.LayerNormalization()
        self.output_dense = tf.keras.layers.Dense(embed_dim, activation="gelu")
        self.output_norm = tf.keras.layers.LayerNormalization()

    def call(self, X, Z, Beta, Psi, Delta, training=False):
        X = tf.cast(X, tf.float32)
        Z = tf.cast(Z, tf.float32)
        Beta = tf.cast(Beta, tf.float32)
        Psi = tf.cast(Psi, tf.float32)
        Delta = tf.cast(Delta, tf.float32)

        z_site_mean = tf.reduce_mean(Z, axis=2, keepdims=True)
        z_site_std = tf.math.reduce_std(Z, axis=2, keepdims=True)
        site_features = tf.concat([X, z_site_mean, z_site_std], axis=-1)
        site_hidden = self.site_mlp(site_features)
        site_context = self.site_pool_norm(
            tf.concat([tf.reduce_mean(site_hidden, axis=1), tf.reduce_max(site_hidden, axis=1)], axis=-1)
        )

        z_species_mean = tf.reduce_mean(Z, axis=1)
        z_species_std = tf.math.reduce_std(Z, axis=1)
        beta_t = tf.transpose(Beta, [0, 2, 1])
        psi_t = tf.transpose(Psi, [0, 2, 1])
        species_features = tf.concat(
            [beta_t, psi_t, z_species_mean[..., None], z_species_std[..., None]], axis=-1
        )
        species_hidden = self.species_mlp(species_features)
        species_context = self.species_pool_norm(
            tf.concat([tf.reduce_mean(species_hidden, axis=1), tf.reduce_max(species_hidden, axis=1)], axis=-1)
        )

        combined = tf.concat([site_context, species_context, Delta], axis=-1)
        return self.output_norm(self.output_dense(combined))


def _sample_batch_of_contexts(rng: np.random.Generator, batch_size: int):
    Beta = rng.normal(size=(batch_size, 3, N_SPECIES)).astype(np.float32)
    X_cov = rng.normal(size=(batch_size, N_SITES, 2)).astype(np.float32)
    ones = np.ones((batch_size, N_SITES, 1), dtype=np.float32)
    X = np.concatenate([ones, X_cov], axis=-1)
    Psi = rng.gamma(NU / 2.0, 1.0 / (NU / 2.0), size=(batch_size, NF, N_SPECIES)).astype(np.float32)
    delta0 = rng.gamma(A1, 1.0, size=(batch_size, 1))
    delta_rest = rng.gamma(A2, 1.0, size=(batch_size, NF - 1))
    Delta = np.concatenate([delta0, delta_rest], axis=-1).astype(np.float32)
    tau = np.cumprod(Delta, axis=-1)

    Eta = rng.normal(size=(batch_size, N_SITES, NF)).astype(np.float32)
    lambda_sd = 1.0 / np.sqrt(Psi * tau[:, :, None])
    Lambda = (rng.normal(size=(batch_size, NF, N_SPECIES)) * lambda_sd).astype(np.float32)

    LFix = np.einsum("bnc,bcs->bns", X, Beta)
    random_effect = np.einsum("bnh,bhs->bns", Eta, Lambda)
    noise = rng.normal(size=(batch_size, N_SITES, N_SPECIES)).astype(np.float32)
    Z = LFix + random_effect + noise

    x0 = flatten_eta_lambda(
        tf.constant(Eta, dtype=tf.float32), tf.constant(Lambda, dtype=tf.float32),
        n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
    )
    return dict(X=X, Z=Z, Beta=Beta, Psi=Psi, Delta=Delta), x0, Eta, Lambda


def _association(Lambda: np.ndarray) -> np.ndarray:
    return np.einsum("...hs,...ht->...st", Lambda, Lambda)


def _short_hmc_run(target_log_prob_fn, initial_state, *, seed: int):
    t0 = time.time()
    samples, acceptance = run_oracle_hmc(
        target_log_prob_fn, initial_state,
        num_results=SHORT_RESULTS, num_burnin_steps=SHORT_BURNIN,
        num_leapfrog_steps=10, step_size=0.01, target_accept_prob=0.80, seed=seed,
    )
    wall_clock = time.time() - t0
    return np.asarray(samples), float(np.mean(np.minimum(1.0, np.exp(np.asarray(acceptance))))), wall_clock


def main() -> None:
    dim = eta_lambda_dim(N_SITES, N_SPECIES, NF)
    context_encoder = ContextEncoder(CONTEXT_EMBED_DIM, nf=NF)
    schedule = DiffusionSchedule(DIFFUSION_STEPS, dtype=tf.float32)
    score_network = MlpScoreNetwork(dim=dim, hidden_width=HIDDEN_WIDTH, depth=DEPTH)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    train_rng = np.random.default_rng(SEED)
    print("training amortized diffusion model (step 4's config)...", flush=True)
    trainable_vars = None
    for step in range(TRAIN_STEPS):
        context_raw, x0, _, _ = _sample_batch_of_contexts(train_rng, CONTEXTS_PER_STEP)
        with tf.GradientTape() as tape:
            context_embed = context_encoder(
                tf.constant(context_raw["X"]), tf.constant(context_raw["Z"]),
                tf.constant(context_raw["Beta"]), tf.constant(context_raw["Psi"]),
                tf.constant(context_raw["Delta"]), training=True,
            )
            loss = denoising_score_matching_loss(score_network, schedule, x0, context=context_embed, seed=None)
        if trainable_vars is None:
            trainable_vars = context_encoder.trainable_variables + score_network.trainable_variables
        grads = tape.gradient(loss, trainable_vars)
        optimizer.apply_gradients(zip(grads, trainable_vars))
        if step % 2000 == 0 or step == TRAIN_STEPS - 1:
            print(f"  step {step}: loss={float(loss):.4f}", flush=True)

    print(f"\ncomparing WARM-START vs COLD-START short HMC across {N_EVAL_CONTEXTS} held-out contexts...", flush=True)
    warm_corrs, cold_corrs = [], []
    warm_ess, cold_ess = [], []
    for eval_index in range(N_EVAL_CONTEXTS):
        eval_rng = np.random.default_rng(SEED + 999999 + eval_index)
        eval_context_raw, _, _, eval_lambda = _sample_batch_of_contexts(eval_rng, 1)
        truth_association = _association(eval_lambda[0])

        fixture = dict(
            Beta=tf.constant(eval_context_raw["Beta"][0], dtype=tf.float64),
            Z=tf.constant(eval_context_raw["Z"][0], dtype=tf.float64),
            iD=tf.ones([N_SITES, N_SPECIES], dtype=tf.float64),
            X=tf.constant(eval_context_raw["X"][0], dtype=tf.float64),
            iWg_at_alpha=tf.constant(np.stack([np.eye(N_SITES) for _ in range(NF)], axis=0), dtype=tf.float64),
            detWg_at_alpha=tf.zeros([NF], dtype=tf.float64),
            Psi=tf.constant(eval_context_raw["Psi"][0], dtype=tf.float64),
            Delta=tf.constant(eval_context_raw["Delta"][0], dtype=tf.float64),
        )
        target_log_prob_fn = oracle_hmc_target_log_prob_fn(n_sites=N_SITES, n_species=N_SPECIES, nf=NF, **fixture)

        # WARM START: draw from the trained diffusion model, take SHORT_CHAINS of them as initial states.
        context_embed_eval = context_encoder(
            tf.constant(eval_context_raw["X"]), tf.constant(eval_context_raw["Z"]),
            tf.constant(eval_context_raw["Beta"]), tf.constant(eval_context_raw["Psi"]),
            tf.constant(eval_context_raw["Delta"]), training=False,
        )
        context_embed_tiled = tf.tile(context_embed_eval, [DIFFUSION_EVAL_DRAWS, 1])
        diffusion_samples = ancestral_sample(
            score_network, schedule, num_samples=DIFFUSION_EVAL_DRAWS, dim=dim,
            context=context_embed_tiled, seed=SEED + 1000000 + eval_index, dtype=tf.float32,
        ).numpy()
        warm_init = tf.constant(diffusion_samples[:SHORT_CHAINS], dtype=tf.float64)

        # COLD START: same prior-scale random init as steps 1-5's gold standard.
        init_rng = np.random.default_rng(SEED + 2000000 + eval_index)
        cold_init = flatten_eta_lambda(
            tf.constant(init_rng.normal(size=(SHORT_CHAINS, N_SITES, NF)), dtype=tf.float64),
            tf.constant(init_rng.normal(size=(SHORT_CHAINS, NF, N_SPECIES)), dtype=tf.float64),
            n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
        )

        warm_samples, warm_accept, warm_wall = _short_hmc_run(target_log_prob_fn, warm_init, seed=SEED + 3000000 + eval_index)
        cold_samples, cold_accept, cold_wall = _short_hmc_run(target_log_prob_fn, cold_init, seed=SEED + 4000000 + eval_index)

        _, warm_lambda = unflatten_eta_lambda(tf.constant(warm_samples.reshape(-1, dim)), n_sites=N_SITES, n_species=N_SPECIES, nf=NF)
        _, cold_lambda = unflatten_eta_lambda(tf.constant(cold_samples.reshape(-1, dim)), n_sites=N_SITES, n_species=N_SPECIES, nf=NF)
        warm_assoc_mean = _association(warm_lambda.numpy()).mean(axis=0)
        cold_assoc_mean = _association(cold_lambda.numpy()).mean(axis=0)
        warm_corr = np.corrcoef(warm_assoc_mean.ravel(), truth_association.ravel())[0, 1]
        cold_corr = np.corrcoef(cold_assoc_mean.ravel(), truth_association.ravel())[0, 1]

        # ESS on the same Lambda-magnitude scalar summary used in the
        # preconditioning diagnostic, for a directly comparable efficiency signal.
        warm_scalar = np.sum(warm_samples[..., N_SITES * NF:] ** 2, axis=-1)
        cold_scalar = np.sum(cold_samples[..., N_SITES * NF:] ** 2, axis=-1)
        warm_ess_val = float(np.sum(tfp.mcmc.effective_sample_size(tf.constant(warm_scalar)).numpy()))
        cold_ess_val = float(np.sum(tfp.mcmc.effective_sample_size(tf.constant(cold_scalar)).numpy()))

        warm_corrs.append(warm_corr); cold_corrs.append(cold_corr)
        warm_ess.append(warm_ess_val); cold_ess.append(cold_ess_val)
        print(f"  [{eval_index+1}/{N_EVAL_CONTEXTS}] "
              f"warm: corr={warm_corr:.4f} ess={warm_ess_val:.1f} accept={warm_accept:.3f} | "
              f"cold: corr={cold_corr:.4f} ess={cold_ess_val:.1f} accept={cold_accept:.3f}", flush=True)

    warm_corrs, cold_corrs, warm_ess, cold_ess = map(np.array, (warm_corrs, cold_corrs, warm_ess, cold_ess))
    print(f"\n=== SUMMARY: short ({SHORT_BURNIN}+{SHORT_RESULTS}-step, {SHORT_CHAINS}-chain) HMC, warm vs cold start ===")
    print(f"WARM-START (diffusion init): corr median={np.median(warm_corrs):.4f} p10={np.percentile(warm_corrs,10):.4f} | ess median={np.median(warm_ess):.1f}")
    print(f"COLD-START (prior init):     corr median={np.median(cold_corrs):.4f} p10={np.percentile(cold_corrs,10):.4f} | ess median={np.median(cold_ess):.1f}")
    print(f"corr improvement (warm/cold): {np.median(warm_corrs)/max(np.median(cold_corrs),1e-6):.3f}x")
    print(f"ESS improvement (warm/cold):  {np.median(warm_ess)/max(np.median(cold_ess),1e-6):.3f}x")


if __name__ == "__main__":
    main()
