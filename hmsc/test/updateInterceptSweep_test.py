import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import tensorflow as tf

from hmsc.updaters.updateInterceptSweep import (
    updateInterceptSweep,
    _intercept_sweep_one_level,
)

DTYPE = np.float64


def _small_level(n_sites=6, n_species=4, nf=3, nc=3, seed=0):
    rng = np.random.default_rng(seed)
    Eta = tf.constant(rng.normal(size=[n_sites, nf]), DTYPE)
    Lambda = tf.constant(rng.normal(size=[nf, n_species]), DTYPE)
    AlphaInd = tf.constant(rng.integers(0, 2, size=nf), tf.int32)
    gN = 2
    A = rng.normal(size=[gN, n_sites, n_sites])
    iWg = tf.constant(np.einsum("gij,gkj->gik", A, A) + np.eye(n_sites)[None], DTYPE)

    Beta = tf.constant(rng.normal(size=[nc, n_species]), DTYPE)
    B = rng.normal(size=[nc, nc])
    iV = tf.constant(B @ B.T + np.eye(nc), DTYPE)
    nt = 2
    Gamma = tf.constant(rng.normal(size=[nc, nt]), DTYPE)
    T = tf.constant(rng.normal(size=[n_species, nt]), DTYPE)

    return Eta, Lambda, AlphaInd, iWg, Beta, iV, Gamma, T


def _hand_reference_one_level(Eta_np, Lambda_np, AlphaInd_np, iWg_np, Beta_np, iV_np, Mu_np, v_draws):
    """Independent numpy re-implementation of the sequential per-factor
    update, matching examples/run_intercept_sweep_mcmc_efficiency_test_v1_seeded.py's
    own intercept_sweep_move exactly, but taking pre-supplied v draws (for a
    deterministic, closed-form-vs-hand-computation comparison that does not
    depend on matching RNG streams)."""
    Eta = Eta_np.copy()
    Beta = Beta_np.copy()
    n_sites = Eta.shape[0]
    ones = np.ones(n_sites)
    nf = Eta.shape[1]
    for h in range(nf):
        iWg_h = iWg_np[int(AlphaInd_np[h])]
        Eta_h = Eta[:, h]
        Lambda_h = Lambda_np[h, :]

        P_eta = float(ones @ iWg_h @ ones)
        Q_eta = float(ones @ iWg_h @ Eta_h)

        w = Beta[1:, :] - Mu_np[1:, :]
        u = Beta[0, :] - Mu_np[0, :]
        P_beta = float(iV_np[0, 0] * np.sum(Lambda_h ** 2))
        Q_beta = float(np.sum(Lambda_h * (iV_np[0, 0] * u + iV_np[0, 1:] @ w)))

        precision = P_eta + P_beta
        mean_v = (Q_eta - Q_beta) / precision

        v = v_draws[h]
        Eta[:, h] = Eta_h - v
        Beta[0, :] = Beta[0, :] + v * Lambda_h

        v_draws[h] = (mean_v, 1.0 / np.sqrt(precision))  # overwrite with (mean, std) for the caller to check

    return Eta, Beta


def test_mean_and_precision_match_hand_computation():
    """Verifies P_eta/Q_eta/P_beta/Q_beta/precision/mean_v against an
    independent numpy computation, by patching tfr.normal to capture its
    (mean, stddev) arguments instead of letting it draw randomly."""
    n_sites, n_species, nf, nc = 6, 4, 3, 3
    Eta, Lambda, AlphaInd, iWg, Beta, iV, Gamma, T = _small_level(n_sites, n_species, nf, nc, seed=10)
    Mu = tf.matmul(Gamma, T, transpose_b=True)

    captured = []
    import hmsc.updaters.updateInterceptSweep as mod
    orig_normal = mod.tfr.normal

    def spy_normal(shape, mean, stddev, dtype):
        v = orig_normal(shape, mean, stddev, dtype=dtype)
        captured.append((float(mean), float(stddev), float(v)))
        return v

    mod.tfr.normal = spy_normal
    try:
        tf.random.set_seed(0)
        _intercept_sweep_one_level(Eta, Beta, Lambda, AlphaInd, iWg, Mu, iV, DTYPE)
    finally:
        mod.tfr.normal = orig_normal

    assert len(captured) == nf

    # Independent hand computation, sequential (each factor sees the
    # previous factor's updated Beta, matching the real update order).
    Eta_np, Lambda_np = Eta.numpy(), Lambda.numpy()
    AlphaInd_np, iWg_np = AlphaInd.numpy(), iWg.numpy()
    Beta_np, iV_np, Mu_np = Beta.numpy(), iV.numpy(), Mu.numpy()
    ones = np.ones(n_sites)
    Beta_running = Beta_np.copy()
    for h in range(nf):
        iWg_h = iWg_np[int(AlphaInd_np[h])]
        Eta_h = Eta_np[:, h]
        Lambda_h = Lambda_np[h, :]
        P_eta = float(ones @ iWg_h @ ones)
        Q_eta = float(ones @ iWg_h @ Eta_h)
        w = Beta_running[1:, :] - Mu_np[1:, :]
        u = Beta_running[0, :] - Mu_np[0, :]
        P_beta = float(iV_np[0, 0] * np.sum(Lambda_h ** 2))
        Q_beta = float(np.sum(Lambda_h * (iV_np[0, 0] * u + iV_np[0, 1:] @ w)))
        precision = P_eta + P_beta
        mean_v_expected = (Q_eta - Q_beta) / precision
        std_v_expected = 1.0 / np.sqrt(precision)

        mean_v_got, std_v_got, v_got = captured[h]
        assert_allclose(mean_v_got, mean_v_expected, rtol=1e-10)
        assert_allclose(std_v_got, std_v_expected, rtol=1e-10)

        # advance the hand-computed Beta using the SAME actual random draw
        # the real function used, so factor h+1's P_beta/Q_beta (which
        # depend on Beta[0,:]) are computed from matching state.
        Beta_running[0, :] = Beta_running[0, :] + v_got * Lambda_h


def test_nc_equals_1_edge_case():
    """Regression test for the design review's flagged nc==1 edge case (a
    model with only an intercept covariate, no other fixed effects): the
    iV_rest/w contraction runs over a statically-0-sized axis and must
    produce a correct zero contribution, not an error, in both eager and
    @tf.function-traced execution."""
    n_sites, n_species, nf, nc = 6, 4, 2, 1
    Eta, Lambda, AlphaInd, iWg, Beta, iV, Gamma, T = _small_level(n_sites, n_species, nf, nc, seed=11)
    Mu = tf.matmul(Gamma, T, transpose_b=True)

    tf.random.set_seed(1)
    Eta_out, Beta_out = _intercept_sweep_one_level(Eta, Beta, Lambda, AlphaInd, iWg, Mu, iV, DTYPE)
    assert Eta_out.shape == Eta.shape
    assert Beta_out.shape == Beta.shape
    assert np.all(np.isfinite(Eta_out.numpy()))
    assert np.all(np.isfinite(Beta_out.numpy()))

    traced = tf.function(_intercept_sweep_one_level)
    tf.random.set_seed(1)
    Eta_out2, Beta_out2 = traced(Eta, Beta, Lambda, AlphaInd, iWg, Mu, iV, DTYPE)
    assert np.all(np.isfinite(Eta_out2.numpy()))
    assert np.all(np.isfinite(Beta_out2.numpy()))


def test_invariance_linear_predictor_unchanged():
    """The whole point of the move: X@Beta + sum_r Eta_r@Lambda_r must be
    exactly unchanged by the update (checked here via the single level's
    own contribution plus Beta, since X's intercept column is all-ones by
    construction in this helper)."""
    n_sites, n_species, nf, nc = 6, 4, 3, 3
    Eta, Lambda, AlphaInd, iWg, Beta, iV, Gamma, T = _small_level(n_sites, n_species, nf, nc, seed=12)
    Mu = tf.matmul(Gamma, T, transpose_b=True)
    rng = np.random.default_rng(13)
    X = np.concatenate([np.ones([n_sites, 1]), rng.normal(size=[n_sites, nc - 1])], axis=1)
    X = tf.constant(X, DTYPE)

    predictor_before = tf.matmul(X, Beta) + tf.matmul(Eta, Lambda)

    tf.random.set_seed(2)
    Eta_out, Beta_out = _intercept_sweep_one_level(Eta, Beta, Lambda, AlphaInd, iWg, Mu, iV, DTYPE)
    predictor_after = tf.matmul(X, Beta_out) + tf.matmul(Eta_out, Lambda)

    assert_allclose(predictor_after.numpy(), predictor_before.numpy(), atol=1e-9)


def test_sequential_loop_matches_manual_per_factor_application():
    """Verifies the tf.range(nf) loop is bit-identical to manually applying
    _intercept_sweep_one_level's single-factor update logic one factor at a
    time with the same seed stream (nf=1 called 3 times in sequence)."""
    n_sites, n_species, nf, nc = 6, 4, 3, 3
    Eta, Lambda, AlphaInd, iWg, Beta, iV, Gamma, T = _small_level(n_sites, n_species, nf, nc, seed=14)
    Mu = tf.matmul(Gamma, T, transpose_b=True)

    tf.random.set_seed(3)
    Eta_whole, Beta_whole = _intercept_sweep_one_level(Eta, Beta, Lambda, AlphaInd, iWg, Mu, iV, DTYPE)

    # Manual one-factor-at-a-time reproduction using the same single-level
    # helper restricted to a 1-column slice, same seed.
    tf.random.set_seed(3)
    Eta_manual = Eta
    Beta_manual = Beta
    for h in range(nf):
        Eta_h_slice = Eta_manual[:, h:h + 1]
        Lambda_h_slice = Lambda[h:h + 1, :]
        AlphaInd_h_slice = AlphaInd[h:h + 1]
        Eta_h_out, Beta_manual = _intercept_sweep_one_level(
            Eta_h_slice, Beta_manual, Lambda_h_slice, AlphaInd_h_slice, iWg, Mu, iV, DTYPE
        )
        Eta_manual = tf.tensor_scatter_nd_update(
            Eta_manual, [[i, h] for i in range(n_sites)], tf.reshape(Eta_h_out, [-1])
        )

    assert_allclose(Eta_whole.numpy(), Eta_manual.numpy(), rtol=1e-10)
    assert_allclose(Beta_whole.numpy(), Beta_manual.numpy(), rtol=1e-10)


def test_updateInterceptSweep_passes_through_ineligible_levels_unchanged():
    n_sites, n_species, nf, nc = 6, 4, 3, 3
    Eta0, Lambda0, AlphaInd0, iWg0, Beta, iV, Gamma, T = _small_level(n_sites, n_species, nf, nc, seed=15)
    rng = np.random.default_rng(16)
    Eta1 = tf.constant(rng.normal(size=[n_sites, nf]), DTYPE)
    Lambda1 = tf.constant(rng.normal(size=[nf, n_species]), DTYPE)
    AlphaInd1 = tf.zeros([nf], tf.int32)

    params = {
        "Eta": [Eta0, Eta1],
        "Lambda": [Lambda0, Lambda1],
        "AlphaInd": [AlphaInd0, AlphaInd1],
        "iV": iV,
        "Gamma": Gamma,
        "Beta": Beta,
    }
    modelData = {"T": T}
    rLHyperparams = [
        {"sDim": 1.0, "spatialMethod": "Full", "xDim": 0, "iWg": iWg0},
        {"sDim": 0, "xDim": 0},  # non-spatial -- ineligible, must pass through unchanged
    ]

    tf.random.set_seed(99)
    EtaOut, BetaOut = updateInterceptSweep(params, modelData, rLHyperparams, dtype=DTYPE)

    assert_array_equal(EtaOut[1].numpy(), Eta1.numpy())
    assert EtaOut[0].shape == Eta0.shape
    assert BetaOut.shape == Beta.shape
    assert np.all(np.isfinite(BetaOut.numpy()))


def test_updateInterceptSweep_handles_varying_nf_across_calls_no_retrace_error():
    """Mimics updateNf shrinking/regrowing the factor count between sweeps:
    calls the traced function with nf=3, then nf=1, then nf=4, checking
    there is no retrace error (tf.range(nf) with a Python-int nf is a
    legitimate new trace per distinct nf under a plain tf.function, same as
    the already-validated Lie-Jump port's own equivalent check)."""
    n_sites, n_species, nc = 6, 4, 3
    traced = tf.function(updateInterceptSweep)

    for nf, seed in [(3, 20), (1, 21), (4, 22)]:
        Eta0, Lambda0, AlphaInd0, iWg0, Beta, iV, Gamma, T = _small_level(n_sites, n_species, nf, nc, seed=seed)
        params = {
            "Eta": [Eta0], "Lambda": [Lambda0], "AlphaInd": [AlphaInd0],
            "iV": iV, "Gamma": Gamma, "Beta": Beta,
        }
        modelData = {"T": T}
        rLHyperparams = [{"sDim": 1.0, "spatialMethod": "Full", "xDim": 0, "iWg": iWg0}]
        tf.random.set_seed(seed)
        EtaOut, BetaOut = traced(params, modelData, rLHyperparams, dtype=DTYPE)
        assert EtaOut[0].shape == (n_sites, nf)
        assert np.all(np.isfinite(EtaOut[0].numpy()))
        assert np.all(np.isfinite(BetaOut.numpy()))


def test_updateInterceptSweep_traces_under_tf_function():
    n_sites, n_species, nf, nc = 6, 4, 3, 3
    Eta0, Lambda0, AlphaInd0, iWg0, Beta, iV, Gamma, T = _small_level(n_sites, n_species, nf, nc, seed=17)
    params = {
        "Eta": [Eta0],
        "Lambda": [Lambda0],
        "AlphaInd": [AlphaInd0],
        "iV": iV,
        "Gamma": Gamma,
        "Beta": Beta,
    }
    modelData = {"T": T}
    rLHyperparams = [{"sDim": 1.0, "spatialMethod": "Full", "xDim": 0, "iWg": iWg0}]

    traced = tf.function(updateInterceptSweep)
    tf.random.set_seed(5)
    EtaOut, BetaOut = traced(params, modelData, rLHyperparams, dtype=DTYPE)
    assert np.all(np.isfinite(EtaOut[0].numpy()))
    assert np.all(np.isfinite(BetaOut.numpy()))
