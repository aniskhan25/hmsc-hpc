"""Go/no-go review, step 4, for the candidate diffusion-SBI idea. Step 3
(`run_eta_lambda_diffusion_go_no_go_step3.py`) found the amortized
model showed real, consistent, but moderate generalization across 20
held-out contexts: association-truth correlation median `0.353`, p10
`0.318` (gold-standard HMC: median `0.913`, p10 `0.824`; established
gate thresholds: median `>=0.65`, p10 `>=0.25`) -- clears p10, misses
median by a wide margin.

Step 3 used two known-weak simplifications: (1) a plain flatten-and-MLP
context encoder, not a permutation-invariant one, so the network had no
architectural reason to generalize across different site/species
*orderings* at all, let alone counts; (2) only `8000` training steps on
a fairly small network, with loss still visibly decreasing at the end.
This step fixes both before concluding anything about the idea's
ceiling: a proper site/species-permutation-invariant context encoder
(same DeepSets-mean/max-pool-then-LayerNorm pattern as
`eta_lambda_joint_proposal.EtaLambdaContextEncoder`, extended to also
pool the continuous `Z`/`Beta`/`Psi` inputs this diffusion model needs
that encoder doesn't provide -- and applying that class's own
already-learned lesson, LayerNorm after every pooling stage, to avoid
repeating its exact signal-shrinkage bug in a new encoder), a bigger
score network, and `2.5x` more training steps.

Same non-ledger seed convention (`92000001`), same held-out multi-
context evaluation as step 3. Reuses `neural_hmsc_eta_lambda_hmc_v0_1`'s
unmodified `oracle_hmc_target_log_prob_fn`/`run_oracle_hmc` only for
the held-out contexts' gold-standard comparison samples.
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
TRAIN_STEPS = 20000
CONTEXTS_PER_STEP = 64
LEARNING_RATE = 2e-4
CONTEXT_EMBED_DIM = 192
HIDDEN_WIDTH = 384
DEPTH = 6

GOLD_CHAINS = 4
GOLD_BURNIN = 1000
GOLD_RESULTS = 1000
N_EVAL_CONTEXTS = 20
DIFFUSION_EVAL_DRAWS = 2000


class ContextEncoder(tf.keras.Model):
    """Site/species-permutation-invariant encoder of `(X, Z, Beta, Psi,
    Delta)`. `nf` (factors) is treated as a fixed, ordered dimension,
    not pooled -- unlike sites/species, factors are not exchangeable in
    this model's own convention (Delta[0] ~ Gamma(a1,.), Delta[h>0] ~
    Gamma(a2,.), an explicitly asymmetric, ordered shrinkage chain; see
    `eta_lambda_oracle.py`'s docstring). Same mean/max-pool-then-
    LayerNorm pattern as `eta_lambda_joint_proposal.EtaLambdaContextEncoder`
    (LayerNorm after every pooling stage specifically to avoid repeating
    that class's own already-diagnosed signal-shrinkage bug, see its
    docstring), extended to the continuous `Z`/`Beta`/`Psi` inputs this
    diffusion model needs that it doesn't provide.
    """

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

        # Site tower: X plus per-site Z summary (mean/std pooled over species).
        z_site_mean = tf.reduce_mean(Z, axis=2, keepdims=True)
        z_site_std = tf.math.reduce_std(Z, axis=2, keepdims=True)
        site_features = tf.concat([X, z_site_mean, z_site_std], axis=-1)
        site_hidden = self.site_mlp(site_features)
        site_context = self.site_pool_norm(
            tf.concat([tf.reduce_mean(site_hidden, axis=1), tf.reduce_max(site_hidden, axis=1)], axis=-1)
        )

        # Species tower: Beta, per-factor Psi, per-species Z summary
        # (mean/std pooled over sites) -- all indexed by species, the
        # axis this tower pools over; nf stays a fixed trailing block.
        z_species_mean = tf.reduce_mean(Z, axis=1)  # [batch, n_species]
        z_species_std = tf.math.reduce_std(Z, axis=1)
        beta_t = tf.transpose(Beta, [0, 2, 1])  # [batch, n_species, 3]
        psi_t = tf.transpose(Psi, [0, 2, 1])  # [batch, n_species, nf]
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
    context_encoder = ContextEncoder(CONTEXT_EMBED_DIM, nf=NF)
    schedule = DiffusionSchedule(DIFFUSION_STEPS, dtype=tf.float32)
    score_network = MlpScoreNetwork(dim=dim, hidden_width=HIDDEN_WIDTH, depth=DEPTH)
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
