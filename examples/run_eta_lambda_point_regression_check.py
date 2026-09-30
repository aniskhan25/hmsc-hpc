"""Cheap premise check for a new candidate technique: **direct
amortized point regression** for the species association matrix,
instead of full posterior sampling -- motivated directly by a finding
from the closed diffusion-SBI review
(`docs/eta_lambda_diffusion_sbi_go_no_go_review_2026-09-29.md`): the
diffusion model's central tendency (posterior mean) showed a real,
consistent, reproducible correlation with truth (~0.35, steps 2-5)
even though its individual *draws* sat nowhere near the target's
typical set (step 7, log-density gap). That's a real signal buried
inside a method that failed at its actual (sampling) goal.

Every one of the seven closed neural-HMSC attempts tried to produce
full posterior *samples* -- matching a complex joint density via
accept/reject, exact dynamics, or a generative model. All seven failed
in the same underlying way: aggregate/marginal signal doesn't survive
into the full joint-density closeness sampling-based methods need. This
check tests a fundamentally different objective: skip distributional
modeling entirely, train a network via **direct supervised regression**
against simulated ground truth to predict a *point estimate* of the
species association matrix -- a much better-posed learning problem than
density estimation, with an honest, upfront limitation (no calibrated
uncertainty, cannot replace MCMC's actual role) but no need to solve
the density-matching problem that has sunk every previous attempt.

**Identifiability, handled the same way as every other candidate in
this line.** `Lambda` itself is only identified up to a per-factor sign
flip (`Eta[:,h] -> -Eta[:,h]`, `Lambda[h,:] -> -Lambda[h,:]` leaves
`Eta @ Lambda` unchanged and both priors are symmetric) -- regressing
raw `Lambda` directly against one arbitrary simulator sign convention
would silently reintroduce the exact non-identifiability collapse that
killed v1. Instead the network predicts a raw factor matrix `L_hat`
purely as an intermediate; the loss is computed only on the *induced*,
sign-invariant association matrix `L_hat^T @ L_hat` against the true
`Lambda_true^T @ Lambda_true` -- `L_hat`'s own sign never matters to
the gradient.

Same context distribution, same permutation-invariant context encoder
architecture as the diffusion review's steps 4/6/7 (reused for a direct
apples-to-apples comparison against that review's `0.353` median /
`0.318` p10 association-truth correlation). No preregistration, no
ledger seeds (seed `95000001`).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from pyhmsc.neural.eta_lambda_hmc import oracle_hmc_target_log_prob_fn, run_oracle_hmc
from pyhmsc.neural.eta_lambda_joint_proposal import flatten_eta_lambda, unflatten_eta_lambda

SEED = 95000001
N_SITES = 16
N_SPECIES = 10
NF = 2

NU, A1, A2 = 3.0, 2.0, 3.0

TRAIN_STEPS = 8000
CONTEXTS_PER_STEP = 64
LEARNING_RATE = 2e-4
CONTEXT_EMBED_DIM = 192
HIDDEN_WIDTH = 384
DEPTH = 4

N_EVAL_CONTEXTS = 20
GOLD_CHAINS = 4
GOLD_BURNIN = 1000
GOLD_RESULTS = 1000


class ContextEncoder(tf.keras.Model):
    """Unchanged from the diffusion review's steps 4/6/7."""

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


class AssociationRegressor(tf.keras.Model):
    """Context embedding -> raw factor matrix `L_hat` [nf, n_species]
    (an intermediate only, never directly supervised or evaluated --
    see module docstring on identifiability)."""

    def __init__(self, *, nf: int, n_species: int, hidden_width: int = 384, depth: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.nf = int(nf)
        self.n_species = int(n_species)
        self.blocks = [tf.keras.layers.Dense(hidden_width, activation="gelu") for _ in range(depth)]
        self.output_dense = tf.keras.layers.Dense(nf * n_species)

    def call(self, context_embed, training=False):
        h = context_embed
        for block in self.blocks:
            h = block(h)
        raw = self.output_dense(h)
        return tf.reshape(raw, [-1, self.nf, self.n_species])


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

    return dict(X=X, Z=Z, Beta=Beta, Psi=Psi, Delta=Delta), Eta, Lambda


def _association_np(Lambda: np.ndarray) -> np.ndarray:
    return np.einsum("...hs,...ht->...st", Lambda, Lambda)


def _association_tf(L: tf.Tensor) -> tf.Tensor:
    return tf.einsum("bhs,bht->bst", L, L)


def _gold_standard_run(target_log_prob_fn, initial_state, *, seed: int):
    samples, acceptance = run_oracle_hmc(
        target_log_prob_fn, initial_state,
        num_results=GOLD_RESULTS, num_burnin_steps=GOLD_BURNIN,
        num_leapfrog_steps=10, step_size=0.01, target_accept_prob=0.80, seed=seed,
    )
    return np.asarray(samples), float(np.mean(np.minimum(1.0, np.exp(np.asarray(acceptance)))))


def _correlation_loss(predicted_association: tf.Tensor, true_association: tf.Tensor) -> tf.Tensor:
    """1 - mean Pearson correlation between flattened predicted/true
    association matrices, per context. Scale-invariant by construction
    (unlike raw MSE, which is dominated by whichever batch happens to
    contain a low-shrinkage/large-magnitude context) and directly
    targets the same metric this whole comparison is evaluated on."""
    batch = tf.shape(predicted_association)[0]
    pred_flat = tf.reshape(predicted_association, [batch, -1])
    true_flat = tf.reshape(true_association, [batch, -1])
    pred_centered = pred_flat - tf.reduce_mean(pred_flat, axis=-1, keepdims=True)
    true_centered = true_flat - tf.reduce_mean(true_flat, axis=-1, keepdims=True)
    pred_norm = tf.norm(pred_centered, axis=-1) + 1e-6
    true_norm = tf.norm(true_centered, axis=-1) + 1e-6
    correlation = tf.reduce_sum(pred_centered * true_centered, axis=-1) / (pred_norm * true_norm)
    return 1.0 - tf.reduce_mean(correlation)


def main() -> None:
    context_encoder = ContextEncoder(CONTEXT_EMBED_DIM, nf=NF)
    regressor = AssociationRegressor(nf=NF, n_species=N_SPECIES, hidden_width=HIDDEN_WIDTH, depth=DEPTH)
    # Gradient clipping added after the first run showed a real
    # instability (loss spiked from ~44 to ~2790 at step 7000) --
    # raw MSE on unbounded, hugely-variable-scale association-matrix
    # values (driven by the random shrinkage draw per context) produced
    # occasional destabilizing gradients. Combined with the
    # scale-invariant correlation loss below (which replaces raw MSE
    # entirely), not just a band-aid on top of it.
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE, clipnorm=5.0)

    train_rng = np.random.default_rng(SEED)
    print("training amortized point-regression network (direct supervised regression, no sampling)...", flush=True)
    trainable_vars = None
    for step in range(TRAIN_STEPS):
        context_raw, _, Lambda_true = _sample_batch_of_contexts(train_rng, CONTEXTS_PER_STEP)
        true_association = tf.constant(_association_np(Lambda_true), dtype=tf.float32)
        with tf.GradientTape() as tape:
            context_embed = context_encoder(
                tf.constant(context_raw["X"]), tf.constant(context_raw["Z"]),
                tf.constant(context_raw["Beta"]), tf.constant(context_raw["Psi"]),
                tf.constant(context_raw["Delta"]), training=True,
            )
            L_hat = regressor(context_embed, training=True)
            predicted_association = _association_tf(L_hat)
            loss = _correlation_loss(predicted_association, true_association)
        if trainable_vars is None:
            trainable_vars = context_encoder.trainable_variables + regressor.trainable_variables
        grads = tape.gradient(loss, trainable_vars)
        optimizer.apply_gradients(zip(grads, trainable_vars))
        if step % 1000 == 0 or step == TRAIN_STEPS - 1:
            print(f"  step {step}: loss={float(loss):.4f}", flush=True)

    print(f"\nevaluating point-regression association-truth correlation across {N_EVAL_CONTEXTS} "
          f"held-out contexts (also comparing against real gold-standard HMC on the first few, for reference)...",
          flush=True)
    regression_corrs = []
    gold_corrs = []
    for eval_index in range(N_EVAL_CONTEXTS):
        eval_rng = np.random.default_rng(SEED + 999999 + eval_index)
        eval_context_raw, _, eval_lambda = _sample_batch_of_contexts(eval_rng, 1)
        truth_association = _association_np(eval_lambda[0])

        context_embed_eval = context_encoder(
            tf.constant(eval_context_raw["X"]), tf.constant(eval_context_raw["Z"]),
            tf.constant(eval_context_raw["Beta"]), tf.constant(eval_context_raw["Psi"]),
            tf.constant(eval_context_raw["Delta"]), training=False,
        )
        L_hat = regressor(context_embed_eval, training=False).numpy()
        predicted_association = _association_np(L_hat)[0]
        regression_corr = np.corrcoef(predicted_association.ravel(), truth_association.ravel())[0, 1]
        regression_corrs.append(regression_corr)

        gold_note = ""
        if eval_index < 5:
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
            init_rng = np.random.default_rng(SEED + 1000000 + eval_index)
            gold_init = flatten_eta_lambda(
                tf.constant(init_rng.normal(size=(GOLD_CHAINS, N_SITES, NF)), dtype=tf.float64),
                tf.constant(init_rng.normal(size=(GOLD_CHAINS, NF, N_SPECIES)), dtype=tf.float64),
                n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
            )
            gold_samples, gold_accept = _gold_standard_run(target_log_prob_fn, gold_init, seed=SEED + 2000000 + eval_index)
            _, gold_lambda = unflatten_eta_lambda(
                tf.constant(gold_samples.reshape(-1, N_SITES * NF + NF * N_SPECIES), dtype=tf.float64),
                n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
            )
            gold_assoc_mean = _association_np(gold_lambda.numpy()).mean(axis=0)
            gold_corr = np.corrcoef(gold_assoc_mean.ravel(), truth_association.ravel())[0, 1]
            gold_corrs.append(gold_corr)
            gold_note = f" | gold-standard HMC corr={gold_corr:.4f} (accept={gold_accept:.3f})"

        print(f"  [{eval_index+1}/{N_EVAL_CONTEXTS}] regression corr={regression_corr:.4f}{gold_note}", flush=True)

    regression_corrs = np.array(regression_corrs)
    print(f"\n=== SUMMARY across {N_EVAL_CONTEXTS} held-out contexts ===")
    print(f"POINT REGRESSION: median={np.median(regression_corrs):.4f} p10={np.percentile(regression_corrs,10):.4f} "
          f"mean={regression_corrs.mean():.4f}")
    print(f"(reference) gold-standard HMC on first 5 contexts: median={np.median(gold_corrs):.4f}")
    print(f"(reference) diffusion-SBI amortized result (steps 2-5, same problem): median=0.353 p10=0.318")
    print(f"\n(established gate thresholds for comparison: median >= 0.65, p10 >= 0.25)")


if __name__ == "__main__":
    main()
