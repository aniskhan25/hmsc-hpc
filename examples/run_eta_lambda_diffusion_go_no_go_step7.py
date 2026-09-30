"""Go/no-go review, step 7: a cheap sanity check before committing to a
production-scale warm-start test (step 6 was inconclusive: both warm-
and cold-started short HMC chains already hit ~96% truth correlation
at the diagnostic's small test scale, giving the comparison no power to
detect a difference either way).

**Why this check, before spending real compute on a bigger warm-start
test.** `eta_lambda_hmc_v0_1`'s real 193x efficiency gap was diagnosed
as a *steady-state mixing-rate* problem, sustained over `360000`-sweep
chains -- not an initial burn-in transient. Warm-starting only ever
saves burn-in cost; even at production scale, a one-time head start is
negligible against hundreds of thousands of sweeps of persistently slow
mixing. Before spending real (likely LUMI-scale) compute re-running
step 6 bigger, this step asks a more fundamental question directly:
**are diffusion-generated draws even sitting in high-density regions of
the true target**, in the sense that matters for *any* correction
mechanism (warm-start, importance weighting, or periodic jump-moves) --
or does the ~0.35 aggregate association-correlation from steps 2-5
mask a much larger gap in the full-joint-density sense (exactly what
doomed the closed independence-M-H attempts, which also looked
"reasonable" in some diagnostics yet had 0% acceptance)?

Compares `eta_lambda_exact_conditional_log_target`, evaluated directly
on (a) diffusion draws, (b) real gold-standard HMC samples, and (c) a
naive prior-scale random baseline, for `N_EVAL_CONTEXTS` held-out
contexts. No new training infrastructure, no HMC chains beyond the
already-established gold-standard generation -- this is a pure
log-density comparison, the cheapest and most direct read on whether
the correction-layer premise is worth further investment at all.

Retrains a diffusion model (step 4/6's config: proper permutation-
invariant context encoder, `200` diffusion steps, `8000` training
steps). No preregistration, no ledger seeds (seed `94000001`).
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
from pyhmsc.neural.eta_lambda_joint_proposal import eta_lambda_dim, flatten_eta_lambda

SEED = 94000001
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
GOLD_CHAINS = 4
GOLD_BURNIN = 1000
GOLD_RESULTS = 1000
DIFFUSION_EVAL_DRAWS = 500
BASELINE_DRAWS = 500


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


def _gold_standard_run(target_log_prob_fn, initial_state, *, seed: int):
    samples, acceptance = run_oracle_hmc(
        target_log_prob_fn, initial_state,
        num_results=GOLD_RESULTS, num_burnin_steps=GOLD_BURNIN,
        num_leapfrog_steps=10, step_size=0.01, target_accept_prob=0.80, seed=seed,
    )
    return np.asarray(samples), float(np.mean(np.minimum(1.0, np.exp(np.asarray(acceptance)))))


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

    print(f"\ncomparing target log-density: diffusion draws vs gold-standard HMC vs naive prior baseline, "
          f"across {N_EVAL_CONTEXTS} held-out contexts...", flush=True)
    diffusion_gaps, baseline_gaps = [], []
    for eval_index in range(N_EVAL_CONTEXTS):
        eval_rng = np.random.default_rng(SEED + 999999 + eval_index)
        eval_context_raw, _, _, eval_lambda = _sample_batch_of_contexts(eval_rng, 1)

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

        # Gold-standard HMC samples -- the reference for "actually in the target's typical set".
        init_rng = np.random.default_rng(SEED + 1000000 + eval_index)
        gold_init = flatten_eta_lambda(
            tf.constant(init_rng.normal(size=(GOLD_CHAINS, N_SITES, NF)), dtype=tf.float64),
            tf.constant(init_rng.normal(size=(GOLD_CHAINS, NF, N_SPECIES)), dtype=tf.float64),
            n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
        )
        gold_samples, gold_accept = _gold_standard_run(target_log_prob_fn, gold_init, seed=SEED + 2000000 + eval_index)
        gold_flat = gold_samples.reshape(-1, dim)
        gold_log_prob = target_log_prob_fn(tf.constant(gold_flat, dtype=tf.float64)).numpy()

        # Diffusion draws.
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
        diffusion_log_prob = target_log_prob_fn(tf.constant(diffusion_samples, dtype=tf.float64)).numpy()

        # Naive prior-scale random baseline -- the "uninformed guess" floor.
        baseline_rng = np.random.default_rng(SEED + 4000000 + eval_index)
        baseline_state = flatten_eta_lambda(
            tf.constant(baseline_rng.normal(size=(BASELINE_DRAWS, N_SITES, NF)), dtype=tf.float64),
            tf.constant(baseline_rng.normal(size=(BASELINE_DRAWS, NF, N_SPECIES)), dtype=tf.float64),
            n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
        )
        baseline_log_prob = target_log_prob_fn(baseline_state).numpy()

        # Gap: how many nats below the gold standard's own typical log-density
        # (median) is each set -- 0 would mean "indistinguishable from the
        # target's typical set"; large negative means "far outside it".
        gold_median = float(np.median(gold_log_prob))
        diffusion_gap = float(np.median(diffusion_log_prob)) - gold_median
        baseline_gap = float(np.median(baseline_log_prob)) - gold_median
        diffusion_gaps.append(diffusion_gap)
        baseline_gaps.append(baseline_gap)
        print(f"  [{eval_index+1}/{N_EVAL_CONTEXTS}] gold_median_log_prob={gold_median:.1f} (accept={gold_accept:.3f}) "
              f"| diffusion_gap={diffusion_gap:+.2f} nats | prior_baseline_gap={baseline_gap:+.2f} nats", flush=True)

    diffusion_gaps, baseline_gaps = np.array(diffusion_gaps), np.array(baseline_gaps)
    print(f"\n=== SUMMARY: log-target-density gap vs gold-standard median (nats, higher/closer-to-0 is better) ===")
    print(f"diffusion draws:      median gap={np.median(diffusion_gaps):.2f}  mean gap={diffusion_gaps.mean():.2f}")
    print(f"naive prior baseline: median gap={np.median(baseline_gaps):.2f}  mean gap={baseline_gaps.mean():.2f}")
    print(f"diffusion is {np.median(diffusion_gaps) - np.median(baseline_gaps):.2f} nats closer to gold-standard "
          f"than the naive baseline, at median (dim={dim})")


if __name__ == "__main__":
    main()
