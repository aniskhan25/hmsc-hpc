"""Exact conditional log-target oracle for HMSC's ``(Eta, Lambda)``
random-effect block.

Implements Milestone 1a of
``docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_preregistration_2026-09-07.md``,
frozen to that protocol's scope (fixed effects ``~ x1 + x2``, one
``spatial_full`` random level, probit response). Purely classical/
mathematical -- no neural network -- and is a prerequisite for every later
stage of that protocol.

Evaluates the *unnormalized* joint conditional log-density::

    log p(Eta, Lambda | Beta, Z, AlphaInd, Psi, Delta, X, Y)
        = log_likelihood(Z | Beta, Eta, Lambda, X)
        + log_prior_Eta(Eta | AlphaInd, iWg, detWg)
        + log_prior_Lambda(Lambda | Psi, Delta)

derived directly from the same generative structure HMSC's own classical
conjugate Gibbs updates are built from, not independently guessed:

- Given ``Z`` (the Albert-Chib probit latent variable), the model reduces
  to a Gaussian regression: ``Z = X @ Beta + Eta @ Lambda + noise``,
  ``noise ~ N(0, 1/iD)`` elementwise, with ``iD = Yo * sigma**-2``
  (``hmsc/updaters/updateZ.py``). ``sigma`` is fixed at ``1`` for probit
  (``hmsc/updaters/updateSigma.py``'s ``indVarSigma`` flag never varies it
  under a probit response), so ``iD == Yo`` for this scope's fully-observed
  data.
- ``Eta``'s prior is independent per factor column ``h``:
  ``Eta[:, h] ~ N(0, Wg[AlphaInd[h]])``, the spatial covariance at the
  ``AlphaInd[h]``-th grid point, with ``iWg``/``detWg`` its precision and
  log-determinant -- exactly the convention
  ``hmsc/updaters/updateAlpha.py``'s ``"Full"`` branch itself uses for its
  own categorical log-likelihood over the alpha grid
  (``log(alphapw[:, 1]) - 0.5 * detWg - 0.5 * EtaTiWEta``).
- ``Lambda``'s prior is the Dunson/Legramanti multiplicative-gamma-process
  shrinkage prior: ``Lambda[h, j] ~ N(0, 1 / (Psi[h, j] *
  cumprod(Delta)[h]))``, matching ``hmsc/updaters/updateBetaLambda.py``'s
  ``LambdaPriorPrec`` construction exactly.
"""

from __future__ import annotations

import tensorflow as tf


def eta_lambda_exact_conditional_log_target(
    Eta: tf.Tensor,
    Lambda: tf.Tensor,
    *,
    Beta: tf.Tensor,
    Z: tf.Tensor,
    iD: tf.Tensor,
    X: tf.Tensor,
    iWg_at_alpha: tf.Tensor,
    detWg_at_alpha: tf.Tensor,
    Psi: tf.Tensor,
    Delta: tf.Tensor,
) -> tf.Tensor:
    """Exact unnormalized ``log p(Eta, Lambda | Beta, Z, AlphaInd, Psi, Delta, X, Y)``.

    Parameters
    ----------
    Eta:
        ``[batch, n_sites, nf]``.
    Lambda:
        ``[batch, nf, n_species]``.
    Beta:
        ``[n_covariates, n_species]`` (given, not batched).
    Z:
        ``[n_sites, n_species]`` (given).
    iD:
        ``[n_sites, n_species]`` observation precision (given); equals
        ``Yo`` for this scope's fixed ``sigma=1`` probit response.
    X:
        ``[n_sites, n_covariates]`` design matrix, already compiler-scaled
        exactly as the classical updaters see it (``Xeff``/``data["X"]``
        from ``hmsc.utils.export_native_utils.load_native_params``, not a
        freshly-constructed raw design matrix).
    iWg_at_alpha:
        ``[nf, n_sites, n_sites]``, ``iWg[AlphaInd[h]]`` for each factor
        ``h`` (already gathered at the current ``AlphaInd``).
    detWg_at_alpha:
        ``[nf]``, ``detWg[AlphaInd[h]]`` for each factor ``h``.
    Psi:
        ``[nf, n_species]`` (given).
    Delta:
        ``[nf]`` or ``[nf, 1]`` (given).

    Returns
    -------
    ``[batch]`` log-target values.
    """
    Eta = tf.convert_to_tensor(Eta)
    Lambda = tf.convert_to_tensor(Lambda)
    dtype = Eta.dtype

    Beta = tf.cast(Beta, dtype)
    Z = tf.cast(Z, dtype)
    iD = tf.cast(iD, dtype)
    X = tf.cast(X, dtype)
    iWg_at_alpha = tf.cast(iWg_at_alpha, dtype)
    detWg_at_alpha = tf.cast(detWg_at_alpha, dtype)
    Psi = tf.cast(Psi, dtype)
    Delta = tf.reshape(tf.cast(Delta, dtype), [-1])

    LFix = tf.matmul(X, Beta)  # [n_sites, n_species]
    random_effect = tf.matmul(Eta, Lambda)  # [batch, n_sites, n_species]
    resid = Z[None, :, :] - LFix[None, :, :] - random_effect
    log_lik = -0.5 * tf.reduce_sum(iD[None, :, :] * resid**2, axis=[1, 2])
    # 0.5*sum(log(iD)) term omitted: constant w.r.t. (Eta, Lambda), cancels
    # in any Metropolis-Hastings ratio and in every gate this oracle feeds.

    tau = tf.math.cumprod(Delta)  # [nf]
    lambda_prec = Psi * tau[:, None]  # [nf, n_species]
    log_prior_lambda = -0.5 * tf.reduce_sum(
        lambda_prec[None, :, :] * Lambda**2, axis=[1, 2]
    ) + 0.5 * tf.reduce_sum(tf.math.log(lambda_prec))

    # Eta[:, :, h]^T @ iWg_at_alpha[h] @ Eta[:, :, h], per factor h, summed.
    quad = tf.einsum("bih,hij,bjh->bh", Eta, iWg_at_alpha, Eta)
    log_prior_eta = -0.5 * tf.reduce_sum(quad, axis=1) - 0.5 * tf.reduce_sum(
        detWg_at_alpha
    )

    return log_lik + log_prior_lambda + log_prior_eta
