import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import tensorflow as tf

from hmsc.updaters.updateLieJump import (
    updateLieJump,
    _lie_jump_one_level,
    _matched_pair,
    _rotation_arm,
    _rotation_log_ratio,
    _scaling_arm,
    _scaling_log_alpha,
    _solve_c_star,
)

DTYPE = np.float64


def _brute_force_matched_pair(alpha_ind, tau):
    """Reimplementation of the original eager-mode nested-python-loop
    reference (examples/run_lie_jump_mcmc_efficiency_test_v2_seeded.py's
    `matched_pair`), used as an independent ground truth."""
    nf = len(alpha_ind)
    best = None
    for h1 in range(nf):
        for h2 in range(h1 + 1, nf):
            same_alpha = alpha_ind[h1] == alpha_ind[h2]
            tau_dist = abs(tau[h1] - tau[h2])
            score = (0 if same_alpha else 1, tau_dist)
            if best is None or score < best[0]:
                best = (score, h1, h2)
    return best[1], best[2]


def test_matched_pair_prefers_same_alpha_group():
    alpha_ind = tf.constant([0, 1, 1, 0], dtype=tf.int32)
    tau = tf.constant([10.0, 1.0, 1.1, 10.5], dtype=DTYPE)
    h1, h2 = _matched_pair(alpha_ind, tau, tf.shape(alpha_ind)[0], DTYPE)
    ref_h1, ref_h2 = _brute_force_matched_pair(alpha_ind.numpy(), tau.numpy())
    assert (int(h1), int(h2)) == (ref_h1, ref_h2)
    assert (int(h1), int(h2)) == (1, 2)  # same alpha-group (1), closest tau within it


def test_matched_pair_falls_back_to_closest_tau_across_groups():
    alpha_ind = tf.constant([0, 1, 2, 3], dtype=tf.int32)  # all distinct groups
    tau = tf.constant([5.0, 5.2, 50.0, 0.1], dtype=DTYPE)
    h1, h2 = _matched_pair(alpha_ind, tau, tf.shape(alpha_ind)[0], DTYPE)
    ref_h1, ref_h2 = _brute_force_matched_pair(alpha_ind.numpy(), tau.numpy())
    assert (int(h1), int(h2)) == (ref_h1, ref_h2)
    assert (int(h1), int(h2)) == (0, 1)  # closest tau overall, no same-alpha pair exists


def test_matched_pair_many_random_configs_match_brute_force():
    rng = np.random.default_rng(12345)
    for trial in range(30):
        nf = rng.integers(2, 8)
        alpha_ind_np = rng.integers(0, 3, size=nf)
        tau_np = rng.uniform(0.01, 100.0, size=nf)
        alpha_ind = tf.constant(alpha_ind_np, dtype=tf.int32)
        tau = tf.constant(tau_np, dtype=DTYPE)
        h1, h2 = _matched_pair(alpha_ind, tau, tf.shape(alpha_ind)[0], DTYPE)
        ref_h1, ref_h2 = _brute_force_matched_pair(alpha_ind_np, tau_np)
        assert (int(h1), int(h2)) == (ref_h1, ref_h2), f"trial {trial}: alpha={alpha_ind_np}, tau={tau_np}"
        assert int(h1) < int(h2)  # structural guarantee, not an argmin tie-break accident


def test_solve_c_star_matches_closed_form():
    A_h, B_h, n_sites, n_species = 3.7, 0.9, 60, 15
    got = _solve_c_star(
        tf.constant(A_h, DTYPE), tf.constant(B_h, DTYPE), n_sites, n_species, DTYPE
    )
    exponent = n_sites - n_species
    disc = exponent ** 2 + 4 * A_h * B_h
    u_star = (exponent + np.sqrt(disc)) / (2 * A_h)
    expected = 0.5 * np.log(u_star)
    assert_allclose(float(got), expected, rtol=1e-12)


def test_rotation_log_ratio_matches_hand_computation():
    rng = np.random.default_rng(7)
    n_sites, n_species = 6, 4
    Eta_pair_np = rng.normal(size=[n_sites, 2])
    Lambda_pair_np = rng.normal(size=[2, n_species])
    theta = 0.37
    c, s = np.cos(theta), np.sin(theta)
    e_h1, e_h2 = Eta_pair_np[:, 0], Eta_pair_np[:, 1]
    Eta_r_pair_np = np.stack([c * e_h1 - s * e_h2, s * e_h1 + c * e_h2], axis=1)
    l_h1, l_h2 = Lambda_pair_np[0, :], Lambda_pair_np[1, :]
    Lambda_r_pair_np = np.stack([c * l_h1 - s * l_h2, s * l_h1 + c * l_h2], axis=0)

    A1 = rng.normal(size=[n_sites, n_sites]); iWg1 = A1 @ A1.T + np.eye(n_sites)
    A2 = rng.normal(size=[n_sites, n_sites]); iWg2 = A2 @ A2.T + np.eye(n_sites)
    iWg_pair_np = np.stack([iWg1, iWg2], axis=0)
    tau_pair_np = np.array([2.3, 0.7])
    Psi_pair_np = np.abs(rng.normal(size=[2, n_species])) + 0.1

    old_q = e_h1 @ iWg1 @ e_h1 + e_h2 @ iWg2 @ e_h2
    new_q = Eta_r_pair_np[:, 0] @ iWg1 @ Eta_r_pair_np[:, 0] + Eta_r_pair_np[:, 1] @ iWg2 @ Eta_r_pair_np[:, 1]
    old_l = np.sum(Psi_pair_np[0, :] * tau_pair_np[0] * l_h1 ** 2) + np.sum(Psi_pair_np[1, :] * tau_pair_np[1] * l_h2 ** 2)
    new_l = np.sum(Psi_pair_np[0, :] * tau_pair_np[0] * Lambda_r_pair_np[0, :] ** 2) + np.sum(Psi_pair_np[1, :] * tau_pair_np[1] * Lambda_r_pair_np[1, :] ** 2)
    expected = -0.5 * (new_q - old_q) - 0.5 * (new_l - old_l)

    got = _rotation_log_ratio(
        tf.constant(Eta_pair_np, DTYPE), tf.constant(Lambda_pair_np, DTYPE),
        tf.constant(Eta_r_pair_np, DTYPE), tf.constant(Lambda_r_pair_np, DTYPE),
        tf.constant(iWg_pair_np, DTYPE), tf.constant(tau_pair_np, DTYPE), tf.constant(Psi_pair_np, DTYPE),
        DTYPE,
    )
    assert_allclose(float(got), expected, rtol=1e-10)


def test_scaling_log_alpha_matches_hand_computation():
    A_h, B_h, t, n_sites, n_species = 4.2, 1.3, 0.21, 60, 15
    exponent = n_sites - n_species
    log_target_ratio = -0.5 * (np.exp(2 * t) - 1) * A_h - 0.5 * (np.exp(-2 * t) - 1) * B_h + exponent * t
    A_h_new, B_h_new = np.exp(2 * t) * A_h, np.exp(-2 * t) * B_h

    def c_star(a, b):
        disc = exponent ** 2 + 4 * a * b
        return 0.5 * np.log((exponent + np.sqrt(disc)) / (2 * a))

    t_star_old, t_star_new = c_star(A_h, B_h), c_star(A_h_new, B_h_new)
    from scipy.stats import norm
    log_q_reverse = norm.logpdf(-t, loc=t_star_new, scale=0.1)
    log_q_forward = norm.logpdf(t, loc=t_star_old, scale=0.1)
    expected = min(0.0, log_target_ratio + log_q_reverse - log_q_forward)

    got = _scaling_log_alpha(
        tf.constant(A_h, DTYPE), tf.constant(B_h, DTYPE), tf.constant(t, DTYPE),
        n_sites, n_species, DTYPE,
    )
    assert_allclose(float(got), expected, rtol=1e-8)


def _small_level(n_sites=6, n_species=4, nf=3, seed=0):
    rng = np.random.default_rng(seed)
    Eta = tf.constant(rng.normal(size=[n_sites, nf]), DTYPE)
    Lambda = tf.constant(rng.normal(size=[nf, n_species]), DTYPE)
    Delta = tf.constant(1.0 + np.abs(rng.normal(size=[nf, 1])), DTYPE)
    Psi = tf.constant(1.0 + np.abs(rng.normal(size=[nf, n_species])), DTYPE)
    AlphaInd = tf.constant(rng.integers(0, 2, size=nf), tf.int32)
    gN = 2
    A = rng.normal(size=[gN, n_sites, n_sites])
    iWg = tf.constant(np.einsum("gij,gkj->gik", A, A) + np.eye(n_sites)[None], DTYPE)
    return Eta, Lambda, Delta, Psi, AlphaInd, iWg


def test_rotation_skipped_exactly_when_nf_equals_1():
    """Regression test for the exact bug the graph-mode design review
    flagged: naively "rotating" a single surviving factor against itself
    (e.g. Eta_r = (c-s)*Eta[:,0]) would silently corrupt it. Verifies the
    nf>=2 guard genuinely skips the rotation arm's effect entirely, by
    checking that _lie_jump_one_level(nf=1) produces IDENTICAL output to
    calling the scaling arm alone with the same seed -- if rotation had run
    (even as a no-op-looking identity), the scaling arm's inputs (and hence
    its own random draws, which depend on A_h/B_h computed from Eta/Lambda)
    would differ, making this comparison a strong, specific check."""
    n_sites, n_species = 6, 4
    Eta, Lambda, Delta, Psi, AlphaInd, iWg = _small_level(n_sites, n_species, nf=1, seed=1)
    n = tf.constant(0, tf.int64)

    tf.random.set_seed(42)
    Eta_a, Lambda_a = _lie_jump_one_level(Eta, Lambda, Delta, Psi, AlphaInd, iWg, n_sites, n_species, n, DTYPE)

    tau = tf.reshape(tf.math.cumprod(Delta, 0), [-1])
    tf.random.set_seed(42)
    Eta_b, Lambda_b = _scaling_arm(Eta, Lambda, Delta, Psi, AlphaInd, iWg, tau, tf.shape(Eta)[1], n_sites, n_species, n, DTYPE)

    assert_array_equal(Eta_a.numpy(), Eta_b.numpy())
    assert_array_equal(Lambda_a.numpy(), Lambda_b.numpy())


def test_shapes_unchanged_nf_ge_2():
    n_sites, n_species, nf = 6, 4, 3
    Eta, Lambda, Delta, Psi, AlphaInd, iWg = _small_level(n_sites, n_species, nf, seed=2)
    n = tf.constant(5, tf.int64)
    tf.random.set_seed(1)
    Eta_out, Lambda_out = _lie_jump_one_level(Eta, Lambda, Delta, Psi, AlphaInd, iWg, n_sites, n_species, n, DTYPE)
    assert Eta_out.shape == Eta.shape
    assert Lambda_out.shape == Lambda.shape
    assert np.all(np.isfinite(Eta_out.numpy()))
    assert np.all(np.isfinite(Lambda_out.numpy()))


def test_updateLieJump_passes_through_ineligible_levels_unchanged():
    n_sites, n_species, nf = 6, 4, 3
    Eta0, Lambda0, Delta0, Psi0, AlphaInd0, iWg0 = _small_level(n_sites, n_species, nf, seed=3)
    rng = np.random.default_rng(4)
    Eta1 = tf.constant(rng.normal(size=[n_sites, nf]), DTYPE)
    Lambda1 = tf.constant(rng.normal(size=[nf, n_species]), DTYPE)
    Delta1 = tf.constant(1.0 + np.abs(rng.normal(size=[nf, 1])), DTYPE)
    Psi1 = tf.constant(1.0 + np.abs(rng.normal(size=[nf, n_species])), DTYPE)
    AlphaInd1 = tf.zeros([nf], tf.int32)

    params = {
        "Eta": [Eta0, Eta1],
        "Lambda": [Lambda0, Lambda1],
        "Delta": [Delta0, Delta1],
        "Psi": [Psi0, Psi1],
        "AlphaInd": [AlphaInd0, AlphaInd1],
    }
    modelDims = {"ns": n_species, "np": [n_sites, n_sites]}
    rLHyperparams = [
        {"sDim": 1.0, "spatialMethod": "Full", "xDim": 0, "iWg": iWg0},
        {"sDim": 0, "xDim": 0},  # non-spatial -- ineligible, must pass through unchanged
    ]

    tf.random.set_seed(99)
    EtaOut, LambdaOut = updateLieJump(params, modelDims, rLHyperparams, tf.constant(0, tf.int64), dtype=DTYPE)

    assert_array_equal(EtaOut[1].numpy(), Eta1.numpy())
    assert_array_equal(LambdaOut[1].numpy(), Lambda1.numpy())
    assert EtaOut[0].shape == Eta0.shape
    assert LambdaOut[0].shape == Lambda0.shape
