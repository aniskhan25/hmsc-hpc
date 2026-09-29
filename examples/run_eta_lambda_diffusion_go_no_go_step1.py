"""Go/no-go review, step 1, for a candidate new idea (score-based
diffusion posterior estimation for the `(Eta, Lambda)` block, with a
later planned explicit asymptotic-correction layer) -- see
`pyhmsc/neural/eta_lambda_diffusion.py`'s module docstring for the
full motivation.

The single, cheapest, most fundamental question this step answers,
before touching amortization/SBI-style training or any correction
layer at all: **can a diffusion model, trained via denoising score
matching directly on real gold-standard HMC samples from one fixed
`(Eta, Lambda)` conditional target, learn to generate new samples that
recover that target's own association structure?**

This isolates diffusion's raw expressiveness on this specific kind of
shrinkage-prior-shaped target from the much harder question of whether
it can be trained to *generalize* to unseen data (that is step 2, only
attempted if this step passes). If a diffusion model can't even fit
samples drawn directly from the target it's given, no amount of
simulation-based-inference training or asymptotic correction could
rescue the idea.

No preregistration, no ledger seeds (seed `91000001`, well below any
real seed-ledger prefix). Reuses `neural_hmsc_eta_lambda_hmc_v0_1`'s
own already-validated, unmodified `oracle_hmc_target_log_prob_fn`/
`run_oracle_hmc` (that protocol is closed; nothing in `eta_lambda_hmc.py`
or `eta_lambda_oracle.py` is modified) to generate the gold-standard
samples this step trains and validates against.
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

SEED = 91000001
N_SITES = 16
N_SPECIES = 10
NF = 2
DTYPE = tf.float64

GOLD_CHAINS = 8
GOLD_BURNIN = 2000
GOLD_RESULTS = 4000  # 8*4000=32000 gold-standard draws after burn-in

DIFFUSION_STEPS = 200
TRAIN_STEPS = 4000
BATCH_SIZE = 256
LEARNING_RATE = 2e-4


def _build_fixture_with_known_truth(rng: np.random.Generator):
    """Synthetic non-ledger context matching eta_lambda_oracle's exact
    conditional structure, with KNOWN true (Eta, Lambda) used to
    generate Z -- so recovery can be checked against ground truth, not
    just self-consistency."""
    Beta = tf.constant(rng.normal(size=(3, N_SPECIES)), dtype=DTYPE)
    iD = tf.ones([N_SITES, N_SPECIES], dtype=DTYPE)
    X = tf.constant(
        np.column_stack([np.ones(N_SITES), rng.normal(size=N_SITES), rng.normal(size=N_SITES)]),
        dtype=DTYPE,
    )
    iWg_at_alpha = tf.constant(np.stack([np.eye(N_SITES) for _ in range(NF)], axis=0), dtype=DTYPE)
    detWg_at_alpha = tf.zeros([NF], dtype=DTYPE)
    # Real HMSC default shrinkage hyperparameters (hmsc/utils/export_native_utils.py).
    nu, a1, a2 = 3.0, 2.0, 3.0
    Psi = tf.constant(rng.gamma(nu / 2.0, 1.0 / (nu / 2.0), size=(NF, N_SPECIES)), dtype=DTYPE)
    delta0 = rng.gamma(a1, 1.0, size=(1,))
    delta_rest = rng.gamma(a2, 1.0, size=(NF - 1,))
    Delta = tf.constant(np.concatenate([delta0, delta_rest])[:, None], dtype=DTYPE)
    tau = tf.math.cumprod(tf.reshape(Delta, [-1]))

    # Sample the TRUE (Eta, Lambda) from their own prior.
    Eta_true = tf.constant(rng.normal(size=(N_SITES, NF)), dtype=DTYPE)  # iWg=I -> unit prior
    lambda_sd = np.asarray(1.0 / tf.sqrt(Psi * tau[:, None]))
    Lambda_true = tf.constant(rng.normal(size=(NF, N_SPECIES)) * lambda_sd, dtype=DTYPE)

    LFix = tf.matmul(X, Beta)
    random_effect_true = tf.matmul(Eta_true, Lambda_true)
    noise = tf.constant(rng.normal(size=(N_SITES, N_SPECIES)), dtype=DTYPE)  # iD=1 -> unit noise
    Z = LFix + random_effect_true + noise

    fixture = dict(
        Beta=Beta, Z=Z, iD=iD, X=X, iWg_at_alpha=iWg_at_alpha,
        detWg_at_alpha=detWg_at_alpha, Psi=Psi, Delta=Delta,
    )
    return fixture, Eta_true, Lambda_true


def _association(Lambda: np.ndarray) -> np.ndarray:
    """``[..., nf, n_species] -> [..., n_species, n_species]``."""
    return np.einsum("...hs,...ht->...st", Lambda, Lambda)


def main() -> None:
    rng = np.random.default_rng(SEED)
    fixture, Eta_true, Lambda_true = _build_fixture_with_known_truth(rng)
    dim = eta_lambda_dim(N_SITES, N_SPECIES, NF)
    truth_association = _association(Lambda_true.numpy())

    target_log_prob_fn = oracle_hmc_target_log_prob_fn(
        n_sites=N_SITES, n_species=N_SPECIES, nf=NF, **fixture
    )

    print("generating gold-standard HMC samples...", flush=True)
    init_rng = np.random.default_rng(SEED + 1)
    initial_eta = init_rng.normal(size=(GOLD_CHAINS, N_SITES, NF))
    initial_lambda = init_rng.normal(size=(GOLD_CHAINS, NF, N_SPECIES))
    initial_state = flatten_eta_lambda(
        tf.constant(initial_eta, dtype=DTYPE), tf.constant(initial_lambda, dtype=DTYPE),
        n_sites=N_SITES, n_species=N_SPECIES, nf=NF,
    )
    gold_samples, gold_acceptance = run_oracle_hmc(
        target_log_prob_fn, initial_state,
        num_results=GOLD_RESULTS, num_burnin_steps=GOLD_BURNIN,
        num_leapfrog_steps=10, step_size=0.01, target_accept_prob=0.80, seed=SEED + 2,
    )
    gold_flat = np.asarray(gold_samples).reshape(-1, dim)  # [GOLD_RESULTS*GOLD_CHAINS, dim]
    print(f"  gold samples: {gold_flat.shape}, mean acceptance={float(np.mean(np.minimum(1.0, np.exp(np.asarray(gold_acceptance))))):.3f}", flush=True)

    gold_eta, gold_lambda = unflatten_eta_lambda(
        tf.constant(gold_flat, dtype=DTYPE), n_sites=N_SITES, n_species=N_SPECIES, nf=NF
    )
    gold_association = _association(gold_lambda.numpy())
    gold_assoc_mean = gold_association.mean(axis=0)
    gold_assoc_corr = np.corrcoef(gold_assoc_mean.ravel(), truth_association.ravel())[0, 1]
    print(f"  gold-standard association-truth correlation (sanity check, should be high): {gold_assoc_corr:.4f}", flush=True)

    print("training diffusion model via denoising score matching on gold-standard samples...", flush=True)
    gold_flat_f32 = tf.constant(gold_flat, dtype=tf.float32)
    schedule = DiffusionSchedule(DIFFUSION_STEPS, dtype=tf.float32)
    score_network = MlpScoreNetwork(dim=dim, hidden_width=256, depth=4)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    n_gold = gold_flat_f32.shape[0]
    train_rng = np.random.default_rng(SEED + 3)
    for step in range(TRAIN_STEPS):
        idx = train_rng.integers(0, n_gold, size=BATCH_SIZE)
        batch = tf.gather(gold_flat_f32, idx)
        with tf.GradientTape() as tape:
            loss = denoising_score_matching_loss(score_network, schedule, batch, seed=None)
        grads = tape.gradient(loss, score_network.trainable_variables)
        optimizer.apply_gradients(zip(grads, score_network.trainable_variables))
        if step % 500 == 0 or step == TRAIN_STEPS - 1:
            print(f"  step {step}: loss={float(loss):.4f}", flush=True)

    print("sampling from the trained diffusion model...", flush=True)
    diffusion_samples = ancestral_sample(
        score_network, schedule, num_samples=4000, dim=dim, seed=SEED + 4, dtype=tf.float32
    ).numpy()
    diffusion_eta, diffusion_lambda = unflatten_eta_lambda(
        tf.constant(diffusion_samples, dtype=tf.float32), n_sites=N_SITES, n_species=N_SPECIES, nf=NF
    )
    diffusion_association = _association(diffusion_lambda.numpy())
    diffusion_assoc_mean = diffusion_association.mean(axis=0)
    diffusion_assoc_corr = np.corrcoef(diffusion_assoc_mean.ravel(), truth_association.ravel())[0, 1]

    # Compare diffusion samples' own moments against the gold standard's
    # (the actual target this step measures fit against -- truth
    # correlation is a secondary cross-check, since a finite HMC chain
    # is itself an imperfect estimate of truth).
    gold_assoc_vs_diffusion_corr = np.corrcoef(gold_assoc_mean.ravel(), diffusion_assoc_mean.ravel())[0, 1]
    marginal_std_ratio = float(np.mean(diffusion_samples.std(axis=0) / (gold_flat.std(axis=0) + 1e-8)))

    print("\n=== SUMMARY ===")
    print(f"gold-standard association-truth correlation:      {gold_assoc_corr:.4f}")
    print(f"diffusion-samples association-truth correlation:  {diffusion_assoc_corr:.4f}")
    print(f"diffusion-vs-gold-standard association correlation: {gold_assoc_vs_diffusion_corr:.4f}")
    print(f"mean per-coordinate std ratio (diffusion/gold):    {marginal_std_ratio:.4f}")


if __name__ == "__main__":
    main()
