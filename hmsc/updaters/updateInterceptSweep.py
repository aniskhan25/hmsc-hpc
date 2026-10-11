import numpy as np
import tensorflow as tf
from hmsc.utils.tf_named_func import tf_named_func
tfm, tfr = tf.math, tf.random


@tf_named_func("interceptSweep")
def updateInterceptSweep(params, modelData, rLHyperparams, dtype=np.float64):
    """Apply the validated Intercept-Sweep Gibbs move (Eta-Beta recentering)
    to each eligible random level, exploiting the exact additive/translation
    invariance of Eta_r[:,h] @ Lambda_r[h,:] against Beta[0,:] (the fixed-
    effect intercept), i.e. the classical spatial-confounding / centering-
    parameterization degeneracy.

    For every factor h in an eligible level, sequentially, this is an EXACT
    closed-form Gibbs draw (not an MH accept/reject -- it always applies) of
    the scalar shift v in:

        Eta_r[:,h] -> Eta_r[:,h] - v*1,   Beta[0,:] -> Beta[0,:] + v*Lambda_r[h,:]

    which leaves the linear predictor X@Beta + sum_r Eta_r@Lambda_r exactly
    unchanged for any v, whenever X's column 0 is a genuine all-ones
    intercept column. Both priors (Eta's spatial-GP prior, Beta[0,:]'s
    conjugate-normal prior) are exactly quadratic in v, giving a closed-form
    Gaussian full conditional.

    Only applied to random levels with "Full" spatial covariance
    (rLPar["sDim"] > 0, rLPar["spatialMethod"] == "Full") and no random-slope
    structure (rLPar["xDim"] == 0) -- exactly the configuration this move was
    empirically validated against (real 2.57x-2.84x ESS/sec gain on 3 of 4
    tracked quantities, see
    docs/intercept_sweep_mcmc_efficiency_CONFIRMATION_2026-10-11.md).
    Other levels pass through unchanged. Eligibility (including the
    all-ones-intercept-column assumption and BetaSel-free requirement) is
    enforced eagerly, before tracing, in hmsc/run_gibbs_sampler.py's
    validate_intercept_sweep_supported_params -- this function assumes it
    has already been validated.

    Parameters
    ----------
    params : dict
        Current parameter state (Eta, Lambda, AlphaInd lists; Beta, iV,
        Gamma -- single shared tensors, not per-level).
    modelData : dict
        modelData["T"] is the species trait design matrix, [n_species, nt],
        used (with Gamma) to reconstruct Beta's prior mean Mu.
    rLHyperparams : list of dict
        Per-level hyperparameters, including "iWg" (spatial precision per
        alpha-grid point) for "Full"-method spatial levels.
    """
    EtaList = params["Eta"]
    LambdaList = params["Lambda"]
    AlphaIndList = params["AlphaInd"]
    iV = params["iV"]
    Gamma = params["Gamma"]
    Beta = params["Beta"]
    T = modelData["T"]

    # Computed ONCE per call: Gamma/T don't change within a sweep's
    # remaining updaters (Gamma was already finalized earlier in this same
    # sweep by updateGammaV; T is a model-data constant).
    Mu = tf.matmul(Gamma, T, transpose_b=True)

    nr = len(EtaList)
    EtaListNew = [None] * nr
    for r, (Eta, Lambda, AlphaInd, rLPar) in enumerate(
        zip(EtaList, LambdaList, AlphaIndList, rLHyperparams)
    ):
        if rLPar["sDim"] > 0 and rLPar["spatialMethod"] == "Full" and rLPar["xDim"] == 0:
            Eta, Beta = _intercept_sweep_one_level(Eta, Beta, Lambda, AlphaInd, rLPar["iWg"], Mu, iV, dtype)
            EtaListNew[r] = Eta
        else:
            EtaListNew[r] = Eta

    return EtaListNew, Beta


def _intercept_sweep_one_level(Eta, Beta, Lambda, AlphaInd, iWg, Mu, iV, dtype):
    nf = tf.shape(Eta)[1]
    n_sites = tf.shape(Eta)[0]
    ones = tf.ones([n_sites], dtype)
    iV00 = iV[0, 0]
    iV_rest = iV[0, 1:]

    # P_eta = 1^T iWg_h 1 depends only on alpha_h, which takes at most gN
    # (grid-point count) distinct values -- precompute once per level
    # instead of an O(n_sites^2) contraction every factor, every sweep.
    P_eta_all = tf.einsum("a,gab,b->g", ones, iWg, ones)

    for h in tf.range(nf):
        alpha_h = tf.gather(AlphaInd, h)
        iWg_h = tf.gather(iWg, alpha_h)
        Eta_h = Eta[:, h]
        Lambda_h = Lambda[h, :]

        P_eta = tf.gather(P_eta_all, alpha_h)
        Q_eta = tf.einsum("a,ab,b->", ones, iWg_h, Eta_h)

        w = Beta[1:, :] - Mu[1:, :]
        u = Beta[0, :] - Mu[0, :]
        P_beta = iV00 * tf.reduce_sum(Lambda_h ** 2)
        Q_beta = tf.reduce_sum(Lambda_h * (iV00 * u + tf.einsum("k,kj->j", iV_rest, w)))

        precision = P_eta + P_beta
        mean_v = (Q_eta - Q_beta) / precision
        v = tfr.normal([], mean_v, tfm.rsqrt(precision), dtype=dtype)

        # tensor_scatter_nd_update (rather than a one-hot broadcast subtract)
        # guarantees Eta's output shape is structurally identical to its
        # input shape -- a broadcast-based update loses static shape info
        # under AutoGraph whenever nf==1, tripping a while_loop
        # shape-invariant error on retrace with a different nf.
        site_idx = tf.range(n_sites)
        scatter_idx = tf.stack([site_idx, tf.fill([n_sites], h)], axis=1)
        Eta = tf.tensor_scatter_nd_update(Eta, scatter_idx, Eta_h - v)
        Beta = tf.tensor_scatter_nd_update(Beta, [[0]], (Beta[0, :] + v * Lambda_h)[None, :])

    return Eta, Beta
