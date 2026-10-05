import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from hmsc.utils.tf_named_func import tf_named_func
tfm, tfr, tfd = tf.math, tf.random, tfp.distributions

ROTATION_JITTER_SCALE = 0.3
SCALING_JITTER_SCALE = 0.1


@tf_named_func("lieJump")
def updateLieJump(params, modelDims, rLHyperparams, n, dtype=np.float64):
    """Apply the validated Lie-Jump composite move (matched-pair rotation +
    closed-form-optimal-scale cycling-factor move) to each eligible random
    level, exploiting the exact GL(nf) invariance of Eta @ Lambda.

    Only applied to random levels with a "Full" spatial covariance
    (rLPar["sDim"] > 0, rLPar["spatialMethod"] == "Full") and no random-slope
    structure (rLPar["xDim"] == 0) -- exactly the configuration this move was
    empirically validated against (2.5x-3.8x ESS/sec gain over plain
    classical Gibbs, see docs/lie_jump_mcmc_efficiency_test_CORRECTION_2026-10-02.md).
    Other levels pass through unchanged.

    Both arms are exact Metropolis-Hastings moves against the unmodified
    joint density -- correctness (stationary distribution unchanged) does not
    depend on the pair/factor SELECTION heuristic, only on the accept/reject
    step being computed correctly for whatever pair/factor was proposed.

    Parameters
    ----------
    params : dict
        Current parameter state (Eta, Lambda, Delta, Psi, AlphaInd lists).
    modelDims : dict
        modelDims["ns"] is the SPECIES count; modelDims["np"] is a list of
        per-level SITE counts (opposite convention from the species/sites
        local-variable naming used in this move's original eager-mode
        validation scripts -- do not reuse bare "ns" here).
    rLHyperparams : list of dict
        Per-level hyperparameters, including "iWg" (spatial precision per
        alpha-grid point) for "Full"-method spatial levels.
    n : tf.Tensor
        The current sampling sweep index (used for the scaling arm's
        cycling-factor schedule).
    """
    EtaList = params["Eta"]
    LambdaList = params["Lambda"]
    DeltaList = params["Delta"]
    PsiList = params["Psi"]
    AlphaIndList = params["AlphaInd"]

    n_species = modelDims["ns"]
    npVec = modelDims["np"]

    nr = len(EtaList)
    EtaListNew, LambdaListNew = [None] * nr, [None] * nr
    for r, (Eta, Lambda, Delta, Psi, AlphaInd, rLPar) in enumerate(
        zip(EtaList, LambdaList, DeltaList, PsiList, AlphaIndList, rLHyperparams)
    ):
        if rLPar["sDim"] > 0 and rLPar["spatialMethod"] == "Full" and rLPar["xDim"] == 0:
            EtaListNew[r], LambdaListNew[r] = _lie_jump_one_level(
                Eta, Lambda, Delta, Psi, AlphaInd, rLPar["iWg"],
                npVec[r], n_species, n, dtype,
            )
        else:
            EtaListNew[r], LambdaListNew[r] = Eta, Lambda

    return EtaListNew, LambdaListNew


def _lie_jump_one_level(Eta, Lambda, Delta, Psi, AlphaInd, iWg, n_sites, n_species, n, dtype):
    nf = tf.shape(Eta)[1]
    tau = tf.reshape(tfm.cumprod(Delta, 0), [-1])

    if nf >= 2:
        Eta_out, Lambda_out = _rotation_arm(Eta, Lambda, Delta, Psi, AlphaInd, iWg, tau, nf, dtype)
    else:
        Eta_out, Lambda_out = Eta, Lambda

    Eta_out, Lambda_out = _scaling_arm(
        Eta_out, Lambda_out, Delta, Psi, AlphaInd, iWg, tau, nf, n_sites, n_species, n, dtype
    )
    return Eta_out, Lambda_out


def _matched_pair(AlphaInd, tau, nf, dtype):
    same_alpha = tf.equal(AlphaInd[:, None], AlphaInd[None, :])
    tau_dist = tf.abs(tau[:, None] - tau[None, :])
    penalty = tf.reduce_max(tau_dist) + tf.constant(1.0, dtype)
    score = tf.where(same_alpha, tau_dist, tau_dist + penalty)
    # Mask the diagonal AND lower triangle so only i<j cells are eligible --
    # makes h1<h2 a structural guarantee of the index arithmetic below,
    # rather than relying on tf.argmin's tie-break behavior (which is not
    # guaranteed consistent across backends/devices).
    row_idx = tf.range(nf)[:, None]
    col_idx = tf.range(nf)[None, :]
    mask_diag_and_lower = row_idx >= col_idx
    score = tf.where(mask_diag_and_lower, tf.constant(np.inf, dtype), score)
    flat_idx = tf.argmin(tf.reshape(score, [-1]), output_type=tf.int32)
    h1 = flat_idx // nf
    h2 = flat_idx % nf
    return h1, h2


def _rotation_arm(Eta, Lambda, Delta, Psi, AlphaInd, iWg, tau, nf, dtype):
    h1, h2 = _matched_pair(AlphaInd, tau, nf, dtype)
    h_pair = tf.stack([h1, h2])

    theta = tfr.normal([], tf.constant(0.0, dtype), tf.constant(ROTATION_JITTER_SCALE, dtype), dtype=dtype)
    c, s = tfm.cos(theta), tfm.sin(theta)

    Eta_pair = tf.gather(Eta, h_pair, axis=1)          # [n_sites, 2]
    Lambda_pair = tf.gather(Lambda, h_pair, axis=0)    # [2, n_species]
    e_h1, e_h2 = Eta_pair[:, 0], Eta_pair[:, 1]
    l_h1, l_h2 = Lambda_pair[0, :], Lambda_pair[1, :]

    Eta_r_h1 = c * e_h1 - s * e_h2
    Eta_r_h2 = s * e_h1 + c * e_h2
    Eta_r_pair = tf.stack([Eta_r_h1, Eta_r_h2], axis=1)
    Lambda_r_h1 = c * l_h1 - s * l_h2
    Lambda_r_h2 = s * l_h1 + c * l_h2
    Lambda_r_pair = tf.stack([Lambda_r_h1, Lambda_r_h2], axis=0)

    alpha_pair = tf.gather(AlphaInd, h_pair)
    iWg_pair = tf.gather(iWg, alpha_pair)              # [2, n_sites, n_sites]
    tau_pair = tf.gather(tau, h_pair)
    Psi_pair = tf.gather(Psi, h_pair, axis=0)          # [2, n_species]

    log_ratio = _rotation_log_ratio(Eta_pair, Lambda_pair, Eta_r_pair, Lambda_r_pair, iWg_pair, tau_pair, Psi_pair, dtype)
    accept = tfm.exp(tfm.minimum(tf.constant(0.0, dtype), log_ratio)) > tfr.uniform([], dtype=dtype)

    onehot = tf.one_hot(h_pair, nf, dtype=dtype)                                # [2, nf]
    delta_eta = tf.where(accept, Eta_r_pair, Eta_pair) - Eta_pair               # [n_sites, 2], exactly 0 if rejected
    Eta_out = Eta + tf.matmul(delta_eta, onehot)
    delta_lambda = tf.where(accept, Lambda_r_pair, Lambda_pair) - Lambda_pair   # [2, n_species]
    Lambda_out = Lambda + tf.matmul(onehot, delta_lambda, transpose_a=True)

    return Eta_out, Lambda_out


def _rotation_log_ratio(Eta_pair, Lambda_pair, Eta_r_pair, Lambda_r_pair, iWg_pair, tau_pair, Psi_pair, dtype):
    """Pure (RNG-free) log acceptance-ratio for the rotation arm, given the
    proposed rotated pair -- separated out from `_rotation_arm` purely so it
    is directly unit-testable against a hand-computed numpy reference,
    independent of the random theta draw."""
    old_q = tf.reduce_sum(tf.einsum("ah,hab,bh->h", Eta_pair, iWg_pair, Eta_pair))
    new_q = tf.reduce_sum(tf.einsum("ah,hab,bh->h", Eta_r_pair, iWg_pair, Eta_r_pair))
    old_l = tf.reduce_sum(Psi_pair * tau_pair[:, None] * Lambda_pair ** 2)
    new_l = tf.reduce_sum(Psi_pair * tau_pair[:, None] * Lambda_r_pair ** 2)
    return tf.constant(-0.5, dtype) * (new_q - old_q) + tf.constant(-0.5, dtype) * (new_l - old_l)


def _solve_c_star(A_h, B_h, n_sites, n_species, dtype):
    exponent = tf.cast(n_sites - n_species, dtype)
    disc = exponent ** 2 + tf.constant(4.0, dtype) * A_h * B_h
    u_star = (exponent + tfm.sqrt(disc)) / (tf.constant(2.0, dtype) * A_h)
    return tf.constant(0.5, dtype) * tfm.log(u_star)


def _scaling_log_alpha(A_h, B_h, t, n_sites, n_species, dtype):
    """Pure (RNG-free) log acceptance-ratio for the scaling arm, given the
    proposed scale shift t -- separated out so it is directly unit-testable
    against a hand-computed numpy reference, independent of the random t
    draw. Includes the exact closed-form Jacobian correction (the
    `exponent*t` term) and the asymmetric-proposal q-correction."""
    exponent = tf.cast(n_sites - n_species, dtype)
    log_target_ratio = (
        tf.constant(-0.5, dtype) * (tfm.exp(tf.constant(2.0, dtype) * t) - 1) * A_h
        - tf.constant(0.5, dtype) * (tfm.exp(tf.constant(-2.0, dtype) * t) - 1) * B_h
        + exponent * t
    )
    A_h_new = tfm.exp(tf.constant(2.0, dtype) * t) * A_h
    B_h_new = tfm.exp(tf.constant(-2.0, dtype) * t) * B_h
    t_star_old = _solve_c_star(A_h, B_h, n_sites, n_species, dtype)
    t_star_new = _solve_c_star(A_h_new, B_h_new, n_sites, n_species, dtype)

    scale = tf.constant(SCALING_JITTER_SCALE, dtype)
    log_q_reverse = tfd.Normal(t_star_new, scale).log_prob(-t)
    log_q_forward = tfd.Normal(t_star_old, scale).log_prob(t)
    return tfm.minimum(tf.constant(0.0, dtype), log_target_ratio + log_q_reverse - log_q_forward)


def _scaling_arm(Eta, Lambda, Delta, Psi, AlphaInd, iWg, tau, nf, n_sites, n_species, n, dtype):
    h = tfm.floormod(tf.cast(n, tf.int32), nf)

    iWg_h = tf.gather(iWg, tf.gather(AlphaInd, h))     # [n_sites, n_sites]
    Eta_h = Eta[:, h]
    Lambda_h = Lambda[h, :]
    Psi_h = Psi[h, :]
    tau_h = tau[h]

    A_h = tfm.maximum(tf.einsum("a,ab,b->", Eta_h, iWg_h, Eta_h), tf.constant(1e-8, dtype))
    B_h = tfm.maximum(tau_h * tf.reduce_sum(Psi_h * Lambda_h ** 2), tf.constant(1e-8, dtype))
    t_star_old = _solve_c_star(A_h, B_h, n_sites, n_species, dtype)
    t = tfr.normal([], t_star_old, tf.constant(SCALING_JITTER_SCALE, dtype), dtype=dtype)

    log_alpha = _scaling_log_alpha(A_h, B_h, t, n_sites, n_species, dtype)
    accept = tfm.exp(log_alpha) > tfr.uniform([], dtype=dtype)

    Eta_h_scaled = Eta_h * tfm.exp(t)
    Lambda_h_scaled = Lambda_h * tfm.exp(-t)

    onehot = tf.one_hot(h, nf, dtype=dtype)[None, :]                              # [1, nf]
    delta_eta = (tf.where(accept, Eta_h_scaled, Eta_h) - Eta_h)[:, None]          # [n_sites, 1]
    Eta_out = Eta + tf.matmul(delta_eta, onehot)
    delta_lambda = (tf.where(accept, Lambda_h_scaled, Lambda_h) - Lambda_h)[None, :]  # [1, n_species]
    Lambda_out = Lambda + tf.matmul(onehot, delta_lambda, transpose_a=True)

    return Eta_out, Lambda_out
