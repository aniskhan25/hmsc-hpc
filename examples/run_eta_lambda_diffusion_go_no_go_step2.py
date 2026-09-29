"""Go/no-go review, step 2, for the candidate diffusion-SBI idea (see
`pyhmsc/neural/eta_lambda_diffusion.py` and step 1,
`run_eta_lambda_diffusion_go_no_go_step1.py`, which confirmed diffusion
models can represent this target's shape when trained on real samples
from it).

The question this step answers: **trained the standard simulation-based-
inference way -- on simulated (context, Eta, Lambda) triples drawn from
the prior generative process, with NO MCMC at train time at all -- does
the resulting *amortized*, context-conditioned diffusion model
generalize to a context it never saw during training?** This is the
actual bar a useful method has to clear (step 1 only proved diffusion
can fit samples it's handed; a method that needs a full HMC run for
every new dataset before it can even train isn't useful).

Deliberately simplified relative to a real preregistered protocol:
`n_sites`/`n_species`/`nf` are held FIXED across all training and
evaluation contexts (only `Beta`/`X`/`Psi`/`Delta` vary), and context
conditioning is a plain flatten-and-MLP-encode of
`(X, Z, Beta, Psi, Delta)` rather than a permutation/shape-invariant
encoder like `EtaLambdaContextEncoder`. A real protocol would need
both; this step only checks whether conditional score-matching training
can generalize across *datasets* at all, with the simplest possible
conditioning mechanism, before investing in that additional complexity.

No preregistration, no ledger seeds (seed `92000001`). Reuses
`neural_hmsc_eta_lambda_hmc_v0_1`'s unmodified `oracle_hmc_target_log_prob_fn`/
`run_oracle_hmc` only for generating the held-out evaluation context's
gold-standard comparison samples -- never for training.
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

GOLD_CHAINS = 8
GOLD_BURNIN = 2000
GOLD_RESULTS = 4000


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

    # Held-out evaluation context -- a fresh seed disjoint from every
    # training draw (training used the stateful train_rng continuously;
    # this uses an independently-seeded generator).
    print("\nbuilding held-out evaluation context (never seen during training)...", flush=True)
    eval_rng = np.random.default_rng(SEED + 999999)
    eval_context_raw, _, eval_eta, eval_lambda = _sample_batch_of_contexts(eval_rng, 1)
    truth_association = _association(eval_lambda[0])

    print("generating HMC gold-standard for the held-out context...", flush=True)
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
    init_rng = np.random.default_rng(SEED + 1000000)
    initial_state = flatten_eta_lambda(
        tf.constant(init_rng.normal(size=(GOLD_CHAINS, N_SITES, NF)), dtype=tf.float64),
        tf.constant(init_rng.normal(size=(GOLD_CHAINS, NF, N_SPECIES)), dtype=tf.float64),
        n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
    )
    gold_samples, gold_acceptance = run_oracle_hmc(
        target_log_prob_fn, initial_state,
        num_results=GOLD_RESULTS, num_burnin_steps=GOLD_BURNIN,
        num_leapfrog_steps=10, step_size=0.01, target_accept_prob=0.80, seed=SEED + 1000001,
    )
    gold_flat = np.asarray(gold_samples).reshape(-1, dim)
    print(f"  gold samples: {gold_flat.shape}, mean acceptance={float(np.mean(np.minimum(1.0, np.exp(np.asarray(gold_acceptance))))):.3f}", flush=True)
    _, gold_lambda = unflatten_eta_lambda(tf.constant(gold_flat, dtype=tf.float64), n_sites=N_SITES, n_species=N_SPECIES, nf=NF)
    gold_association = _association(gold_lambda.numpy())
    gold_assoc_mean = gold_association.mean(axis=0)
    gold_assoc_corr = np.corrcoef(gold_assoc_mean.ravel(), truth_association.ravel())[0, 1]

    print("sampling the AMORTIZED diffusion model, conditioned on the held-out context...", flush=True)
    context_embed_eval = context_encoder(
        tf.constant(eval_context_raw["X"]), tf.constant(eval_context_raw["Z"]),
        tf.constant(eval_context_raw["Beta"]), tf.constant(eval_context_raw["Psi"]),
        tf.constant(eval_context_raw["Delta"]), training=False,
    )
    context_embed_tiled = tf.tile(context_embed_eval, [4000, 1])
    diffusion_samples = ancestral_sample(
        score_network, schedule, num_samples=4000, dim=dim,
        context=context_embed_tiled, seed=SEED + 2000000, dtype=tf.float32,
    ).numpy()
    _, diffusion_lambda = unflatten_eta_lambda(tf.constant(diffusion_samples), n_sites=N_SITES, n_species=N_SPECIES, nf=NF)
    diffusion_association = _association(diffusion_lambda.numpy())
    diffusion_assoc_mean = diffusion_association.mean(axis=0)
    diffusion_assoc_corr = np.corrcoef(diffusion_assoc_mean.ravel(), truth_association.ravel())[0, 1]
    diffusion_vs_gold_corr = np.corrcoef(diffusion_assoc_mean.ravel(), gold_assoc_mean.ravel())[0, 1]

    print("\n=== SUMMARY (held-out context, never seen during training) ===")
    print(f"gold-standard (real HMC) association-truth correlation:      {gold_assoc_corr:.4f}")
    print(f"AMORTIZED diffusion association-truth correlation:           {diffusion_assoc_corr:.4f}")
    print(f"AMORTIZED diffusion vs gold-standard association correlation: {diffusion_vs_gold_corr:.4f}")


if __name__ == "__main__":
    main()
