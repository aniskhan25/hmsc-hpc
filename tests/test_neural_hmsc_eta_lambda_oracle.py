"""Ordinary-fixture validation for the ``(Eta, Lambda)`` exact conditional
oracle (Milestone 1a of
``docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_preregistration_2026-09-07.md``).

Validates ``pyhmsc.neural.eta_lambda_oracle.eta_lambda_exact_conditional_log_target``
against HMSC's own classical conjugate Gibbs updates
(``hmsc/updaters/updateEta.py``, ``hmsc/updaters/updateBetaLambda.py``) via
an empirical closed-form comparison, independent of the oracle's own
derivation: repeatedly call the *real* classical updater (holding every
other block fixed at some concrete value) to get many draws, take their
empirical mean/covariance, and separately derive the Gaussian implied by
the oracle's own log-target via a finite-difference gradient/Hessian at
that same fixed point -- then compare. This never reimplements or copies
the updaters' own posterior-mean/precision formulas into the test, so a
match is real evidence the oracle's log-density is correct, not circular
confirmation of a shared bug.

Uses only non-ledger, below-one-million seeds, per this protocol's
Disposable Gate section -- no seed from the sealed ``840M`` block is
opened here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from pyhmsc import HmscModel
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateEta import updateEta
from hmsc.utils.export_native_utils import load_native_params
from pyhmsc.neural.eta_lambda_oracle import eta_lambda_exact_conditional_log_target

N_SITES = 6
N_SPECIES = 3
N_FACTORS = 2
N_DRAWS = 3000
FD_EPS = 1e-4


def _compile_tiny_spatial_model(seed: int):
    rng = np.random.default_rng(seed)
    site_names = [f"s{i}" for i in range(N_SITES)]
    species_names = [f"sp{j}" for j in range(N_SPECIES)]
    Y = pd.DataFrame(
        (rng.uniform(size=(N_SITES, N_SPECIES)) < 0.5).astype(int),
        index=site_names,
        columns=species_names,
    )
    X = pd.DataFrame(
        {"x1": rng.normal(size=N_SITES), "x2": rng.normal(size=N_SITES)}, index=site_names
    )
    study_design = pd.DataFrame(
        {
            "plot": site_names,
            "xcoord": rng.uniform(size=N_SITES),
            "ycoord": rng.uniform(size=N_SITES),
        },
        index=site_names,
    )
    model = HmscModel(
        Y=Y,
        X=X,
        x_formula="~ x1 + x2",
        distr="probit",
        study_design=study_design,
        random_levels={
            "plot": {
                "column": "plot",
                "type": "spatial_full",
                "coords": ["xcoord", "ycoord"],
                "nf": N_FACTORS,
                "nfMin": N_FACTORS,
                "nfMax": N_FACTORS,
            }
        },
    )
    return model, rng


def _finite_difference_gradient_and_hessian(fn, dim: int, eps: float = FD_EPS):
    x0 = np.zeros(dim)
    grad = np.zeros(dim)
    for i in range(dim):
        xp, xm = x0.copy(), x0.copy()
        xp[i] += eps
        xm[i] -= eps
        grad[i] = (fn(xp) - fn(xm)) / (2 * eps)

    hessian = np.zeros((dim, dim))
    for i in range(dim):
        for j in range(i, dim):
            xpp, xpm, xmp, xmm = x0.copy(), x0.copy(), x0.copy(), x0.copy()
            xpp[i] += eps; xpp[j] += eps
            xpm[i] += eps; xpm[j] -= eps
            xmp[i] -= eps; xmp[j] += eps
            xmm[i] -= eps; xmm[j] -= eps
            value = (fn(xpp) - fn(xpm) - fn(xmp) + fn(xmm)) / (4 * eps * eps)
            hessian[i, j] = value
            hessian[j, i] = value
    return grad, hessian


def test_eta_given_lambda_matches_classical_conjugate_update(tmp_path):
    """The oracle's Eta-conditional (Lambda held fixed) must match
    ``updateEta``'s own conjugate draws: same implied mean and covariance,
    up to Monte Carlo noise, with no shared code between the two."""
    model, rng = _compile_tiny_spatial_model(seed=1001)
    compiled = model.compile(tmp_path / "compiled", chains=1)
    dims, data, priors, _model_hyper, random_hyper, init_list, _n_chains = load_native_params(
        compiled.init_json
    )
    dtype = np.float64
    rLPar = random_hyper[0]
    init0 = init_list[0]
    nf = N_FACTORS

    Beta = tf.constant(rng.normal(size=(dims["nc"], dims["ns"])), dtype=dtype)
    Z = tf.constant(rng.normal(size=(dims["ny"], dims["ns"])), dtype=dtype)
    iD = tf.constant(data["Yo"], dtype=dtype)
    Xeff = tf.constant(init0["Xeff"], dtype=dtype)
    alpha_ind = np.array([10, 20], dtype=np.int64)
    Psi = tf.constant(rng.uniform(0.5, 2.0, size=(nf, dims["ns"])), dtype=dtype)
    Delta = tf.constant(rng.uniform(1.5, 3.0, size=(nf, 1)), dtype=dtype)
    Lambda_fixed = tf.constant(rng.normal(scale=0.3, size=(nf, dims["ns"])), dtype=dtype)

    iWg_full = tf.constant(rLPar["iWg"], dtype=dtype)
    detWg_full = tf.constant(rLPar["detWg"], dtype=dtype)
    iWg_at_alpha = tf.gather(iWg_full, alpha_ind)
    detWg_at_alpha = tf.gather(detWg_full, alpha_ind)

    tf.random.set_seed(4242)
    modelDims = {"ny": dims["ny"], "ns": dims["ns"], "nr": 1, "np": [N_SITES]}
    data_local = {"Pi": tf.constant(data["Pi"], dtype=tf.int64)}
    rLHyperparams = [
        {
            "sDim": int(rLPar["sDim"]),
            "spatialMethod": str(rLPar["spatialMethod"]),
            "iWg": iWg_full,
            "xDim": 0,
        }
    ]
    params = {
        "Z": Z,
        "iD": iD,
        "Beta": Beta,
        "Lambda": [Lambda_fixed],
        "Eta": [tf.zeros([N_SITES, nf], dtype=dtype)],
        "AlphaInd": [tf.constant(alpha_ind)],
        "Xeff": Xeff,
    }
    draws = np.stack(
        [
            updateEta(params, modelDims, data_local, rLHyperparams, dtype=dtype)[0].numpy()
            for _ in range(N_DRAWS)
        ],
        axis=0,
    )
    assert bool(np.isfinite(draws).all())
    flat_draws = draws.reshape(N_DRAWS, -1)
    empirical_mean = flat_draws.mean(axis=0)
    empirical_cov = np.cov(flat_draws, rowvar=False)

    def logt_fn(eta_flat: np.ndarray) -> float:
        eta_t = tf.constant(eta_flat.reshape(1, N_SITES, nf), dtype=dtype)
        value = eta_lambda_exact_conditional_log_target(
            eta_t,
            Lambda_fixed[None, :, :],
            Beta=Beta,
            Z=Z,
            iD=iD,
            X=Xeff,
            iWg_at_alpha=iWg_at_alpha,
            detWg_at_alpha=detWg_at_alpha,
            Psi=Psi,
            Delta=Delta,
        )
        return float(value.numpy()[0])

    grad, hessian = _finite_difference_gradient_and_hessian(logt_fn, N_SITES * nf)
    oracle_precision = -hessian
    oracle_cov = np.linalg.inv(oracle_precision)
    oracle_mean = oracle_cov @ grad

    assert np.max(np.abs(empirical_mean - oracle_mean)) < 0.15
    relative_cov_diff = np.max(np.abs(empirical_cov - oracle_cov)) / np.max(np.abs(oracle_cov))
    assert relative_cov_diff < 0.15


def test_beta_lambda_given_eta_matches_classical_conjugate_update(tmp_path):
    """The oracle's Lambda-conditional (Eta held fixed), combined with
    Beta's own prior, must match the JOINT (Beta, Lambda) distribution
    ``updateBetaLambda`` actually draws from (which never holds Beta fixed
    -- it draws Beta and Lambda together), up to Monte Carlo noise."""
    model, rng = _compile_tiny_spatial_model(seed=2002)
    compiled = model.compile(tmp_path / "compiled", chains=1)
    dims, data, priors, _model_hyper, _random_hyper, init_list, _n_chains = load_native_params(
        compiled.init_json
    )
    dtype = np.float64
    init0 = init_list[0]
    nc, ns, nf = dims["nc"], dims["ns"], N_FACTORS

    Z = tf.constant(rng.normal(size=(dims["ny"], ns)), dtype=dtype)
    Yo_np = data["Yo"]
    iD = tf.constant(Yo_np, dtype=dtype)
    Xeff = tf.constant(init0["Xeff"], dtype=dtype)
    Eta_fixed = tf.constant(rng.normal(scale=0.5, size=(N_SITES, nf)), dtype=dtype)
    Psi = tf.constant(rng.uniform(0.5, 2.0, size=(nf, ns)), dtype=dtype)
    Delta = tf.constant(rng.uniform(1.5, 3.0, size=(nf, 1)), dtype=dtype)
    Gamma = tf.constant(init0["Gamma"], dtype=dtype)
    T = tf.constant(data["T"], dtype=dtype)
    iV = tf.constant(init0["iV"], dtype=dtype)
    rhoInd = tf.constant(init0["rhoInd"])
    rhopw = tf.constant(priors["rhopw"], dtype=dtype)
    Pi = tf.constant(data["Pi"], dtype=tf.int64)
    distr = tf.constant(data["distr"])
    eC, VC = data["eC"], data["VC"]
    rhoGroup = tf.constant(data["rhoGroup"])

    tf.random.set_seed(7777)
    beta_draws, lambda_draws = [], []
    for _ in range(N_DRAWS):
        params = {
            "Z": Z,
            "iD": iD,
            "Gamma": Gamma,
            "iV": iV,
            "rhoInd": rhoInd,
            "Eta": [Eta_fixed],
            "Lambda": [tf.zeros([nf, ns], dtype=dtype)],
            "Psi": [Psi],
            "Delta": [Delta],
            "Xeff": Xeff,
        }
        data_local = {
            "Yo": Yo_np,
            "distr": distr,
            "T": T,
            "C": None,
            "eC": eC,
            "VC": VC,
            "rhoGroup": rhoGroup,
            "Pi": Pi,
        }
        priorHyperparams = {"rhopw": rhopw}
        rLHyperparams = [{"xDim": 0}]
        beta_new, lambda_new_list = updateBetaLambda(
            params, data_local, priorHyperparams, rLHyperparams, dtype=dtype
        )
        beta_draws.append(beta_new.numpy())
        lambda_draws.append(lambda_new_list[0].numpy())
    beta_draws = np.stack(beta_draws, axis=0)
    lambda_draws = np.stack(lambda_draws, axis=0)
    assert bool(np.isfinite(beta_draws).all() and np.isfinite(lambda_draws).all())

    joint_draws = np.concatenate(
        [beta_draws.reshape(N_DRAWS, -1), lambda_draws.reshape(N_DRAWS, -1)], axis=1
    )
    empirical_mean = joint_draws.mean(axis=0)
    empirical_cov = np.cov(joint_draws, rowvar=False)

    Mu_beta = tf.matmul(Gamma, T, transpose_b=True)

    def log_prior_beta(Beta: tf.Tensor) -> float:
        diff = Beta - Mu_beta
        quad = tf.linalg.trace(tf.matmul(tf.matmul(diff, iV, transpose_a=True), diff))
        return float((-0.5 * quad).numpy())

    zero_precision = tf.zeros([nf, N_SITES, N_SITES], dtype=dtype)
    zero_logdet = tf.zeros([nf], dtype=dtype)

    def joint_logt_fn(flat: np.ndarray) -> float:
        beta_flat = flat[: nc * ns].reshape(nc, ns)
        lambda_flat = flat[nc * ns :].reshape(nf, ns)
        Beta_t = tf.constant(beta_flat, dtype=dtype)
        Lambda_t = tf.constant(lambda_flat, dtype=dtype)
        # Eta is held fixed throughout, so its own prior term (computed here
        # against a placeholder zero precision) is a constant that drops out
        # of the gradient/Hessian regardless of its value.
        el = eta_lambda_exact_conditional_log_target(
            Eta_fixed[None, :, :],
            Lambda_t[None, :, :],
            Beta=Beta_t,
            Z=Z,
            iD=iD,
            X=Xeff,
            iWg_at_alpha=zero_precision,
            detWg_at_alpha=zero_logdet,
            Psi=Psi,
            Delta=Delta,
        )
        return float(el.numpy()[0]) + log_prior_beta(Beta_t)

    dim = nc * ns + nf * ns
    grad, hessian = _finite_difference_gradient_and_hessian(joint_logt_fn, dim)
    oracle_precision = -hessian
    oracle_cov = np.linalg.inv(oracle_precision)
    oracle_mean = oracle_cov @ grad

    assert np.max(np.abs(empirical_mean - oracle_mean)) < 0.15
    relative_cov_diff = np.max(np.abs(empirical_cov - oracle_cov)) / np.max(np.abs(oracle_cov))
    assert relative_cov_diff < 0.15


def test_log_target_is_finite_and_shape_correct():
    """Basic shape/finiteness smoke check with a batch dimension > 1."""
    n_sites, n_species, nf, batch = 8, 5, 2, 4
    rng = np.random.default_rng(99)
    dtype = tf.float64
    Eta = tf.constant(rng.normal(size=(batch, n_sites, nf)), dtype=dtype)
    Lambda = tf.constant(rng.normal(size=(batch, nf, n_species)), dtype=dtype)
    Beta = tf.constant(rng.normal(size=(3, n_species)), dtype=dtype)
    Z = tf.constant(rng.normal(size=(n_sites, n_species)), dtype=dtype)
    iD = tf.ones([n_sites, n_species], dtype=dtype)
    X = tf.constant(
        np.column_stack([np.ones(n_sites), rng.normal(size=n_sites), rng.normal(size=n_sites)]),
        dtype=dtype,
    )
    iWg_at_alpha = tf.constant(
        np.stack([np.eye(n_sites) for _ in range(nf)], axis=0), dtype=dtype
    )
    detWg_at_alpha = tf.zeros([nf], dtype=dtype)
    Psi = tf.constant(rng.uniform(0.5, 2.0, size=(nf, n_species)), dtype=dtype)
    Delta = tf.constant(rng.uniform(1.5, 3.0, size=(nf, 1)), dtype=dtype)

    result = eta_lambda_exact_conditional_log_target(
        Eta,
        Lambda,
        Beta=Beta,
        Z=Z,
        iD=iD,
        X=X,
        iWg_at_alpha=iWg_at_alpha,
        detWg_at_alpha=detWg_at_alpha,
        Psi=Psi,
        Delta=Delta,
    )
    assert result.shape == (batch,)
    assert bool(tf.reduce_all(tf.math.is_finite(result)))
