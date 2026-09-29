"""Go/no-go review, step 3, for the candidate diffusion-SBI idea (see
`pyhmsc/neural/eta_lambda_diffusion.py`, step 1
`run_eta_lambda_diffusion_go_no_go_step1.py` -- diffusion can represent
this target's shape when trained on real samples from it, correlation
0.996 -- and step 2 `run_eta_lambda_diffusion_go_no_go_step2.py`, which
found the amortized (SBI-trained, no-MCMC-at-train-time) version showed
real but partial generalization on ONE held-out context: 0.41 vs the
0.92 gold-standard HMC got on that same context.

One context is not a distribution. This step reuses step 2's exact
training procedure unchanged, but evaluates across `20` independent
held-out contexts (never seen during training) instead of one, and
reports median/p10 association-truth correlation -- directly comparable
to the actual thresholds this whole research line's preregistrations
have used throughout (median `>=0.65`, p10 `>=0.25`, e.g.
`docs/generative_neural_hmsc_iid_v3_preregistration_2026-09-25.md`).
This is the real go/no-go signal: does step 2's single-context result
generalize as a *pattern*, and if so, is it anywhere near those
thresholds?

Same simplifications as step 2 (fixed shape, plain flatten-and-MLP
context encoder -- see that module's docstring). No preregistration, no
ledger seeds (seed `92000001`, same as step 2 for the training phase).
Reuses `neural_hmsc_eta_lambda_hmc_v0_1`'s unmodified
`oracle_hmc_target_log_prob_fn`/`run_oracle_hmc` only for the held-out
contexts' gold-standard comparison samples -- never for training.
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

SEED = 92000001
N_SITES = 16
N_SPECIES = 10
NF = 2
DTYPE = tf.float32  # simulated training data is cheap/plentiful; float32 throughout for speed

NU, A1, A2 = 3.0, 2.0, 3.0

DIFFUSION_STEPS = 200
TRAIN_STEPS = 8000
CONTEXTS_PER_STEP = 64
LEARNING_RATE = 2e-4
CONTEXT_EMBED_DIM = 128

GOLD_CHAINS = 4
GOLD_BURNIN = 1000
GOLD_RESULTS = 1000
N_EVAL_CONTEXTS = 20
DIFFUSION_EVAL_DRAWS = 2000


class ContextEncoder(tf.keras.Model):
    """Plain flatten-and-MLP encoder of `(X, Z, Beta, Psi, Delta)` --
    see module docstring for why this step deliberately doesn't use a
    permutation/shape-invariant encoder."""

    def __init__(self, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.dense1 = tf.keras.layers.Dense(256, activation="gelu")
        self.norm1 = tf.keras.layers.LayerNormalization()
        self.dense2 = tf.keras.layers.Dense(embed_dim, activation="gelu")
        self.norm2 = tf.keras.layers.LayerNormalization()

    def call(self, X, Z, Beta, Psi, Delta, training=False):
        batch = tf.shape(X)[0]
        flat = tf.concat(
            [
                tf.reshape(X, [batch, -1]), tf.reshape(Z, [batch, -1]),
                tf.reshape(Beta, [batch, -1]), tf.reshape(Psi, [batch, -1]),
                tf.reshape(Delta, [batch, -1]),
            ],
            axis=-1,
        )
        h = self.norm1(self.dense1(flat))
        return self.norm2(self.dense2(h))


def _sample_batch_of_contexts(rng: np.random.Generator, batch_size: int):
    """Simulate `batch_size` independent (context, Eta, Lambda, Z)
    tuples from the prior generative process -- no MCMC, no fixed
    dataset, fresh draws every call."""
    Beta = rng.normal(size=(batch_size, 3, N_SPECIES)).astype(np.float32)
    X_cov = rng.normal(size=(batch_size, N_SITES, 2)).astype(np.float32)
    ones = np.ones((batch_size, N_SITES, 1), dtype=np.float32)
    X = np.concatenate([ones, X_cov], axis=-1)
    Psi = rng.gamma(NU / 2.0, 1.0 / (NU / 2.0), size=(batch_size, NF, N_SPECIES)).astype(np.float32)
    delta0 = rng.gamma(A1, 1.0, size=(batch_size, 1))
    delta_rest = rng.gamma(A2, 1.0, size=(batch_size, NF - 1))
    Delta = np.concatenate([delta0, delta_rest], axis=-1).astype(np.float32)
    tau = np.cumprod(Delta, axis=-1)  # [batch, nf]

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


def main() -> None:
    dim = eta_lambda_dim(N_SITES, N_SPECIES, NF)
    context_encoder = ContextEncoder(CONTEXT_EMBED_DIM)
    schedule = DiffusionSchedule(DIFFUSION_STEPS, dtype=tf.float32)
    score_network = MlpScoreNetwork(dim=dim, hidden_width=256, depth=4)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    train_rng = np.random.default_rng(SEED)

    print("training amortized diffusion model on simulated (context, Eta, Lambda) triples...", flush=True)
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
        if step % 1000 == 0 or step == TRAIN_STEPS - 1:
            print(f"  step {step}: loss={float(loss):.4f}", flush=True)

    print(f"\nevaluating {N_EVAL_CONTEXTS} held-out contexts (never seen during training)...", flush=True)
    gold_corrs, diffusion_corrs, diffusion_vs_gold_corrs = [], [], []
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
        init_rng = np.random.default_rng(SEED + 1000000 + eval_index)
        initial_state = flatten_eta_lambda(
            tf.constant(init_rng.normal(size=(GOLD_CHAINS, N_SITES, NF)), dtype=tf.float64),
            tf.constant(init_rng.normal(size=(GOLD_CHAINS, NF, N_SPECIES)), dtype=tf.float64),
            n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
        )
        gold_samples, gold_acceptance = run_oracle_hmc(
            target_log_prob_fn, initial_state,
            num_results=GOLD_RESULTS, num_burnin_steps=GOLD_BURNIN,
            num_leapfrog_steps=10, step_size=0.01, target_accept_prob=0.80, seed=SEED + 2000000 + eval_index,
        )
        gold_flat = np.asarray(gold_samples).reshape(-1, dim)
        _, gold_lambda = unflatten_eta_lambda(tf.constant(gold_flat, dtype=tf.float64), n_sites=N_SITES, n_species=N_SPECIES, nf=NF)
        gold_assoc_mean = _association(gold_lambda.numpy()).mean(axis=0)
        gold_corr = np.corrcoef(gold_assoc_mean.ravel(), truth_association.ravel())[0, 1]

        context_embed_eval = context_encoder(
            tf.constant(eval_context_raw["X"]), tf.constant(eval_context_raw["Z"]),
            tf.constant(eval_context_raw["Beta"]), tf.constant(eval_context_raw["Psi"]),
            tf.constant(eval_context_raw["Delta"]), training=False,
        )
        context_embed_tiled = tf.tile(context_embed_eval, [DIFFUSION_EVAL_DRAWS, 1])
        diffusion_samples = ancestral_sample(
            score_network, schedule, num_samples=DIFFUSION_EVAL_DRAWS, dim=dim,
            context=context_embed_tiled, seed=SEED + 3000000 + eval_index, dtype=tf.float32,
        ).numpy()
        _, diffusion_lambda = unflatten_eta_lambda(tf.constant(diffusion_samples), n_sites=N_SITES, n_species=N_SPECIES, nf=NF)
        diffusion_assoc_mean = _association(diffusion_lambda.numpy()).mean(axis=0)
        diffusion_corr = np.corrcoef(diffusion_assoc_mean.ravel(), truth_association.ravel())[0, 1]
        diffusion_vs_gold_corr = np.corrcoef(diffusion_assoc_mean.ravel(), gold_assoc_mean.ravel())[0, 1]

        gold_corrs.append(gold_corr)
        diffusion_corrs.append(diffusion_corr)
        diffusion_vs_gold_corrs.append(diffusion_vs_gold_corr)
        print(f"  [{eval_index+1}/{N_EVAL_CONTEXTS}] gold_corr={gold_corr:.4f} diffusion_corr={diffusion_corr:.4f} diffusion_vs_gold={diffusion_vs_gold_corr:.4f}", flush=True)

    gold_corrs, diffusion_corrs, diffusion_vs_gold_corrs = map(np.array, (gold_corrs, diffusion_corrs, diffusion_vs_gold_corrs))
    print("\n=== SUMMARY across", N_EVAL_CONTEXTS, "held-out contexts ===")
    print(f"gold-standard (real HMC):        median={np.median(gold_corrs):.4f} p10={np.percentile(gold_corrs,10):.4f} mean={gold_corrs.mean():.4f}")
    print(f"AMORTIZED diffusion vs truth:    median={np.median(diffusion_corrs):.4f} p10={np.percentile(diffusion_corrs,10):.4f} mean={diffusion_corrs.mean():.4f}")
    print(f"AMORTIZED diffusion vs gold:     median={np.median(diffusion_vs_gold_corrs):.4f} p10={np.percentile(diffusion_vs_gold_corrs,10):.4f} mean={diffusion_vs_gold_corrs.mean():.4f}")
    print(f"\n(established gate thresholds for comparison: median >= 0.65, p10 >= 0.25)")


if __name__ == "__main__":
    main()
