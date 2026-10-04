"""Learned pair/amplitude selection policy for "Compatibility-Gated
Lie-Jump", per `docs/neural_hmsc_consensus_method_and_fix_2026-10-02.md`
Section 1.

Design notes / interpretive choices (the consensus document's own spec
is imprecise on a few points -- documented here rather than silently
resolved, consistent with this project's practice):

- Lie-Jump's proven-exact machinery (rotation Jacobian=1, scaling
  closed-form Jacobian `|det M|^(n_sites-n_species)`, exact MH accept/
  reject) is UNCHANGED. Only the proposal MEAN for each arm's jitter,
  and the pair/factor SELECTED each sweep, are now functions of a tiny
  learned policy instead of a fixed heuristic/cycling schedule.
- The consensus document describes "a softmax over which pair to
  attempt" and conflates this with the scaling arm's single-factor
  choice ("a continuous rotation angle and scale amplitude for that
  pair") -- but the original scaling arm operates on a single factor,
  not a pair. Resolved here by using ONE shared per-factor score
  `s_h` for both arms: rotation picks the top-2 factors by `s_h` as
  its pair; scaling picks the top-1 factor by the same `s_h` (computed
  fresh after the rotation arm has possibly updated state, mirroring
  the original code's sequential rotation-then-scaling structure).
- Because the proposal MEAN is now state-dependent (a function of the
  policy's weights and the current state) for BOTH arms, both now need
  an explicit Metropolis-Hastings correction (`log_q_reverse -
  log_q_forward`) -- the original rotation arm did not need one only
  because its proposal was a fixed, zero-mean, state-independent
  Gaussian (symmetric, so the correction exactly cancels). The
  machinery already used by the original scaling arm is reused and
  extended to the rotation arm here.
- The policy's continuous outputs are bounded (`tanh`) OFFSETS added to
  the existing good defaults (0 for rotation, the closed-form-optimal
  `t_star` for scaling) -- not free-form proposals learned from scratch.
  At zero policy weights, behavior reduces to (a near-neighbor of) the
  already-validated fixed-schedule move: zero-mean rotation jitter,
  closed-form-optimal scaling, deterministic (tie-broken) pair/factor
  choice.
- Pair/factor selection is a DETERMINISTIC function of state (not of
  the proposed move's outcome) -- the same risk category as the
  original heuristic matched-pair/cycling-factor rule, not a new,
  additional validity gap. See the oracle-ceiling pre-gate's own
  caveat (`docs/lie_jump_oracle_ceiling_pretest_result_2026-10-02.md`)
  for the general discussion of this class of approximation.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

N_FACTOR_FEATURES = 5
HIDDEN_UNITS = 8
N_FACTOR_OUTPUTS = 3  # selection score s_h, angle contribution a_h, scale-offset raw c_h

ANGLE_JITTER_SCALE = 0.3   # matches the original rotation jitter std
ANGLE_OFFSET_BOUND = 0.3   # max |learned mean shift| for rotation angle
SCALE_JITTER_SCALE = 0.1   # matches the original scaling jitter std
SCALE_OFFSET_BOUND = 0.1   # max |learned mean shift| for scale amplitude

PARAM_DIM = (
    N_FACTOR_FEATURES * HIDDEN_UNITS + HIDDEN_UNITS
    + HIDDEN_UNITS * N_FACTOR_OUTPUTS + N_FACTOR_OUTPUTS
)


def unpack_params(theta):
    theta = np.asarray(theta, dtype=np.float64)
    assert theta.shape == (PARAM_DIM,), f"expected {PARAM_DIM} params, got {theta.shape}"
    i = 0
    W1 = theta[i:i + N_FACTOR_FEATURES * HIDDEN_UNITS].reshape(N_FACTOR_FEATURES, HIDDEN_UNITS)
    i += N_FACTOR_FEATURES * HIDDEN_UNITS
    b1 = theta[i:i + HIDDEN_UNITS]
    i += HIDDEN_UNITS
    W2 = theta[i:i + HIDDEN_UNITS * N_FACTOR_OUTPUTS].reshape(HIDDEN_UNITS, N_FACTOR_OUTPUTS)
    i += HIDDEN_UNITS * N_FACTOR_OUTPUTS
    b2 = theta[i:i + N_FACTOR_OUTPUTS]
    return W1, b1, W2, b2


def factor_features(h, Eta, Lambda, Psi, tau, alpha_ind, nf):
    """5-dim dimensionless per-factor feature vector."""
    log_tau_h = np.log(max(tau[h], 1e-12))
    mean_log_psi_h = float(np.mean(np.log(np.maximum(Psi[h, :], 1e-12))))
    lambda_norm_h = float(np.linalg.norm(Lambda[h, :]))
    eta_var_h = float(np.var(Eta[:, h]))
    counts = np.bincount(alpha_ind.astype(int), minlength=int(alpha_ind.max()) + 1)
    is_alpha_mode = 1.0 if counts[int(alpha_ind[h])] == counts.max() else 0.0
    return np.array([log_tau_h, mean_log_psi_h, lambda_norm_h, eta_var_h, is_alpha_mode])


def policy_forward_all_factors(theta_params, Eta, Lambda, Psi, tau, alpha_ind, nf):
    """Returns (s, a, c) each shape (nf,) -- selection score, angle
    contribution, scale-offset raw, for every factor."""
    W1, b1, W2, b2 = unpack_params(theta_params)
    feats = np.stack([factor_features(h, Eta, Lambda, Psi, tau, alpha_ind, nf) for h in range(nf)])
    hidden = np.tanh(feats @ W1 + b1)
    out = hidden @ W2 + b2
    return out[:, 0], out[:, 1], out[:, 2]


def get_iwg(iWg_full, alpha_ind, h):
    return iWg_full[int(alpha_ind[h])]


def solve_c_star(A_h, B_h, ns, nsp):
    exponent = ns - nsp
    disc = exponent ** 2 + 4 * A_h * B_h
    u_star = (exponent + np.sqrt(disc)) / (2 * A_h)
    return 0.5 * np.log(u_star)


def composite_move_policy(params, theta_params, local_rng, iWg_full, n_sites, n_species, nf):
    """Policy-driven composite move. Mutates nothing in place; returns
    updated params dict. `theta_params` is the flat CMA-ES parameter
    vector (see `unpack_params`)."""
    Eta = np.array(params["Eta"][0])
    Lambda = np.array(params["Lambda"][0])
    alpha_ind = np.asarray(params["AlphaInd"][0]).reshape(-1)
    tau = np.cumprod(np.asarray(params["Delta"][0]).reshape(-1))
    Psi = np.asarray(params["Psi"][0])

    # --- rotation arm: top-2 factors by selection score s_h ---
    s, a, _ = policy_forward_all_factors(theta_params, Eta, Lambda, Psi, tau, alpha_ind, nf)
    top2 = np.argsort(s)[-2:]
    h1, h2 = int(min(top2)), int(max(top2))

    mu_angle_fwd = float(np.tanh(a[h1] - a[h2])) * ANGLE_OFFSET_BOUND
    theta = local_rng.normal(mu_angle_fwd, ANGLE_JITTER_SCALE)
    c, sn = np.cos(theta), np.sin(theta)

    e_h1, e_h2 = Eta[:, h1].copy(), Eta[:, h2].copy()
    Eta_r_h1 = c * e_h1 - sn * e_h2
    Eta_r_h2 = sn * e_h1 + c * e_h2
    l_h1, l_h2 = Lambda[h1, :].copy(), Lambda[h2, :].copy()
    Lambda_r_h1 = c * l_h1 - sn * l_h2
    Lambda_r_h2 = sn * l_h1 + c * l_h2
    iWg_h1, iWg_h2 = get_iwg(iWg_full, alpha_ind, h1), get_iwg(iWg_full, alpha_ind, h2)
    old_q = e_h1 @ iWg_h1 @ e_h1 + e_h2 @ iWg_h2 @ e_h2
    new_q = Eta_r_h1 @ iWg_h1 @ Eta_r_h1 + Eta_r_h2 @ iWg_h2 @ Eta_r_h2
    old_l = np.sum(Psi[h1, :] * tau[h1] * l_h1 ** 2) + np.sum(Psi[h2, :] * tau[h2] * l_h2 ** 2)
    new_l = np.sum(Psi[h1, :] * tau[h1] * Lambda_r_h1 ** 2) + np.sum(Psi[h2, :] * tau[h2] * Lambda_r_h2 ** 2)
    log_target_ratio_rot = -0.5 * (new_q - old_q) - 0.5 * (new_l - old_l)

    Eta_after = Eta.copy(); Eta_after[:, h1] = Eta_r_h1; Eta_after[:, h2] = Eta_r_h2
    Lambda_after = Lambda.copy(); Lambda_after[h1, :] = Lambda_r_h1; Lambda_after[h2, :] = Lambda_r_h2
    _, a_rev, _ = policy_forward_all_factors(theta_params, Eta_after, Lambda_after, Psi, tau, alpha_ind, nf)
    mu_angle_rev = float(np.tanh(a_rev[h1] - a_rev[h2])) * ANGLE_OFFSET_BOUND

    log_q_forward_rot = norm.logpdf(theta, loc=mu_angle_fwd, scale=ANGLE_JITTER_SCALE)
    log_q_reverse_rot = norm.logpdf(-theta, loc=mu_angle_rev, scale=ANGLE_JITTER_SCALE)
    log_alpha_rot = min(0.0, log_target_ratio_rot + log_q_reverse_rot - log_q_forward_rot)

    if np.log(local_rng.uniform()) < log_alpha_rot:
        Eta, Lambda = Eta_after, Lambda_after

    # --- scaling arm: top-1 factor by selection score, recomputed on
    # post-rotation state ---
    s2, _, cc = policy_forward_all_factors(theta_params, Eta, Lambda, Psi, tau, alpha_ind, nf)
    h = int(np.argmax(s2))
    iWg_h = get_iwg(iWg_full, alpha_ind, h)
    A_h = max(float(Eta[:, h] @ iWg_h @ Eta[:, h]), 1e-8)
    B_h = max(float(tau[h] * np.sum(Psi[h, :] * Lambda[h, :] ** 2)), 1e-8)
    t_star_old = solve_c_star(A_h, B_h, n_sites, n_species)
    mu_scale_fwd = t_star_old + float(np.tanh(cc[h])) * SCALE_OFFSET_BOUND
    t = local_rng.normal(mu_scale_fwd, SCALE_JITTER_SCALE)

    exponent = n_sites - n_species
    log_target_ratio_scale = (
        -0.5 * (np.exp(2 * t) - 1) * A_h
        - 0.5 * (np.exp(-2 * t) - 1) * B_h
        + exponent * t
    )
    A_h_new = np.exp(2 * t) * A_h
    B_h_new = np.exp(-2 * t) * B_h
    t_star_new = solve_c_star(A_h_new, B_h_new, n_sites, n_species)

    Eta_s = Eta.copy(); Lambda_s = Lambda.copy()
    Eta_s[:, h] *= np.exp(t)
    Lambda_s[h, :] *= np.exp(-t)
    _, _, cc_rev = policy_forward_all_factors(theta_params, Eta_s, Lambda_s, Psi, tau, alpha_ind, nf)
    mu_scale_rev = t_star_new + float(np.tanh(cc_rev[h])) * SCALE_OFFSET_BOUND

    log_q_forward_scale = norm.logpdf(t, loc=mu_scale_fwd, scale=SCALE_JITTER_SCALE)
    log_q_reverse_scale = norm.logpdf(-t, loc=mu_scale_rev, scale=SCALE_JITTER_SCALE)
    log_alpha_scale = min(0.0, log_target_ratio_scale + log_q_reverse_scale - log_q_forward_scale)

    if np.log(local_rng.uniform()) < log_alpha_scale:
        Eta, Lambda = Eta_s, Lambda_s

    params["Eta"][0] = Eta
    params["Lambda"][0] = Lambda
    return params
