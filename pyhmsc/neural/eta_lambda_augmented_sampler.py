"""Augmented classical Gibbs sampler for
``neural_hmsc_eta_lambda_joint_proposal_v0_1`` Fixed Validation
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_fixed_validation_plan_2026-09-14.md`).

No existing code runs a Metropolis-Hastings move for ``(Eta, Lambda)``
inside a live, per-sweep-varying classical Gibbs loop -- Milestone 1a/1b's
own tests and disposable gate used fixed/synthetic conditioning values,
never a running sampler. Per this protocol's Non-Goals, none of
``hmsc/gibbs_sampler.py`` or its named updaters (``updateBetaLambda``,
``updateBetaEta``, ``updateEta``, ``updateAlpha``, ``updateLambdaPriors``,
``updateSigma``, ``updateZ``, ``updateGammaV``, ``updateRhoInd``,
``updateNf``) may be modified -- this module calls exactly those
functions, in the same order ``hmsc.gibbs_sampler.GibbsSampler.sampling_routine``
does, adding exactly one optional step. It deliberately does **not**
reimplement that class's ``wRRR``/``BetaSel``/HMC branches: this
protocol's Frozen Model Scope never uses random slopes, variable
selection, or HMC updates, so including them would be untested,
unnecessary surface area, not a faithfulness improvement.

**Insertion point, justified from the preregistration's own text**: "The
M-H accept/reject for the additional move uses Milestone 1a's oracle,
evaluated at the *current* sweep's ``Beta``/``Z``/``Alpha``/``Psi``/``Delta``."
``AlphaInd`` is a required conditioning input to
``eta_lambda_exact_conditional_log_target`` (via ``iWg_at_alpha``/
``detWg_at_alpha``, gathered at the current ``AlphaInd``), so the oracle
cannot be evaluated until that sweep's ``updateAlpha`` has already run.
The move is inserted **after ``updateAlpha``, before ``updateSigma``** --
every value the oracle needs is current at that point, and inserting it
there (rather than at the very end of the sweep) means that sweep's own
``updateSigma`` draw uses the post-M-H ``Eta``/``Lambda``, consistent with
how every other classical step already conditions on the freshest
available state.

The proposal's context (`(X, Y)`-only, static per dataset) is encoded
once by the caller and passed in fixed for the whole run -- matching the
Frozen Neural Representation section's independence-sampler design (no
per-sweep re-encoding). This applies to ``move_mode="joint"`` (Milestone
1's original design) only. ``move_mode="per_factor"`` (the one permitted
redesign attempt, see
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_block_redesign_preregistration_2026-09-17.md`)
conditions the shared per-factor proposal on `(X, Y, AlphaInd[h])`, and
`AlphaInd[h]` is itself a per-sweep MCMC state, not a fixed dataset
property -- so in that mode this module re-encodes context internally,
once per factor per sweep, from raw `X_tensor`/`Y_tensor` passed in by
the caller. Only the small DeepSets encoder re-runs on each
re-encoding; the flow itself is still evaluated exactly once per move,
same as `"joint"` mode.

A real, load-bearing safety check, and a real design consequence it led
to. The trained proposal is frozen to a fixed ``(Eta, Lambda)``
dimensionality. This protocol originally froze that at ``nf=2`` and
assumed classical HMSC's own ``updateNf`` shrinkage-driven adaptation
(unconstrained up to ``nfMax=4`` by ``pyhmsc.compiler``/``pyhmsc.r_bridge``'s
own defaults whenever only ``nf`` is set, confirmed by reading their
source) would leave it there -- an assumption that was never actually
verified and turned out to be wrong: direct inspection of every real
production posterior file found **all of them** converged to ``nf=4``,
not ``2`` (see
``docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_nf_scope_failure_2026-09-14.md``
and the amendment that followed it). The protocol's frozen scope is now
``nfMin=nfMax=4`` (pinned explicitly in model construction, not left to
adaptation), which is what every caller of this module should now pass
as ``expected_nf``. The safety check below remains in place -- and this
module's very first live run against a genuinely fresh, non-ledger
dataset is exactly what surfaced the mismatch that led to the amendment,
so it is not a decorative check. Since ``updateNf`` only ever runs when
``n < sample_burnin`` (below), ``nf`` is permanently frozen once burn-in
ends -- so **the M-H move is only inserted for ``n >= sample_burnin``**,
never during burn-in/transient sweeps. This is not a loosening of
faithfulness: ESS, the quantity this whole protocol's efficiency gate is
built around, is itself a post-burnin concept, so the move's absence
during burn-in costs nothing relative to the preregistration's own
scientific question, while ducking a real dimensionality conflict that
has no other correct resolution (a fixed-dimension proposal cannot
possibly propose into a factor space it was never trained on). The
safety check itself remains live for every post-burnin sweep, raising
immediately on any mismatch rather than silently proceeding.

``move_mode="hmc"`` (``neural_hmsc_eta_lambda_hmc_v0_1``, see
`docs/neural_hmsc_eta_lambda_hmc_v0_1_preregistration_2026-09-19.md`)
is a different mechanism entirely, added after both independence-M-H
attempts (``"joint"``/``"per_factor"``) closed as negative results: one
Metropolis-corrected Hamiltonian Monte Carlo step per post-burnin
sweep, using ``tfp.mcmc.HamiltonianMonteCarlo`` with the *exact*
gradient (autodiff) of ``eta_lambda_exact_conditional_log_target`` --
no trained proposal, no ``context``, no dataset conditioning of any
kind. Inserted at the identical point in the sweep as the M-H modes,
for the identical reason (the oracle needs the current sweep's
``AlphaInd``-gathered ``iWg``/``detWg``). Step-size adaptation
(``tfp.mcmc.DualAveragingStepSizeAdaptation``) is warm-started and
threaded across sweeps, following
``hmsc.updaters.updateHMC``'s pattern (reused as a pattern reference
only, not as code -- see the preregistration's "Why This Design"). The
adaptation window is anchored to the **post-burnin** sweep range
(``hmc_adaptation_fraction`` of ``num_samples * sample_thining``), not
classical burn-in like ``updateHMC.py`` uses -- because, like the M-H
modes, this move cannot run before burn-in ends (``nf`` is not
guaranteed stable until then), so there is no classical-burn-in window
available to adapt during. Each recorded move is flagged
``in_adaptation_phase`` in ``hmc_log`` so calibration/analysis code
does not average step-size-still-adjusting sweeps together with
stable, converged-step-size sweeps.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

from hmsc.updaters.updateAlpha import updateAlpha
from hmsc.updaters.updateBetaEta import updateBetaEta
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateEta import updateEta
from hmsc.updaters.updateGammaV import updateGammaV
from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
from hmsc.updaters.updateNf import updateNf
from hmsc.updaters.updateRhoInd import updateRhoInd
from hmsc.updaters.updateSigma import updateSigma
from hmsc.updaters.updateZ import updateZ

from pyhmsc.neural.eta_lambda_oracle import eta_lambda_exact_conditional_log_target
from pyhmsc.neural.eta_lambda_joint_proposal import (
    flatten_eta_lambda,
    metropolis_hastings_joint_move,
    unflatten_eta_lambda,
)


def _residualize_for_factor(Z: tf.Tensor, Eta: tf.Tensor, Lambda: tf.Tensor, h: int) -> tf.Tensor:
    """``R_h := Z - sum_{h' != h} Eta[:, h'] (x) Lambda[h', :]`` -- the
    per-factor block redesign's residual (see
    ``docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_block_redesign_preregistration_2026-09-17.md``).
    ``X @ Beta`` is deliberately NOT subtracted here: this residual feeds
    ``eta_lambda_exact_conditional_log_target`` as its ``Z`` argument,
    which subtracts its own ``LFix = X @ Beta`` internally using the
    real, unchanged ``Beta`` -- subtracting it here too would
    double-subtract it. ``Eta``: ``[n_sites, nf]``. ``Lambda``: ``[nf,
    n_species]``. ``Z``: ``[n_sites, n_species]``."""
    full_random_effect = tf.matmul(Eta, Lambda)
    this_factor_effect = tf.matmul(Eta[:, h:h + 1], Lambda[h:h + 1, :])
    return Z - (full_random_effect - this_factor_effect)


def _copy_params(init_params: dict) -> dict:
    """Shallow-copies the dict AND every list-valued entry (``Lambda``,
    ``Psi``, ``Delta``, ``Eta``, ``AlphaInd``, ``BetaSel`` -- one list
    entry per random level), so that mutating ``params["Lambda"][0] = ...``
    during a sweep never mutates the caller's own ``init_params`` list
    object (tensors themselves are immutable in TF; the risk is the outer
    Python list being shared, not the tensor data)."""
    return {key: (list(value) if isinstance(value, list) else value) for key, value in init_params.items()}


def run_augmented_gibbs_sampler(
    init_params: dict,
    modelDims: dict,
    modelData: dict,
    priorHyperparams: dict,
    rLHyperparams: list,
    *,
    num_samples: int,
    sample_burnin: int,
    sample_thining: int,
    proposal=None,
    context=None,
    expected_nf: int | None = None,
    on_nf_mismatch: str = "raise",
    flag_update_beta_eta: bool = True,
    dtype=np.float64,
    rng_seed: int | None = None,
    verbose: int = 0,
    move_mode: str = "joint",
    X_tensor=None,
    Y_tensor=None,
    num_leapfrog_steps: int = 10,
    hmc_initial_step_size: float = 0.01,
    hmc_target_accept_prob: float = 0.80,
    hmc_adaptation_fraction: float = 0.8,
) -> dict:
    """Runs ``num_samples`` post-burnin draws (``sample_burnin`` transient
    sweeps, thinned by ``sample_thining``) of HMSC's classical Gibbs
    sweep, for this protocol's frozen single-random-level scope.

    If ``proposal`` is ``None``: exactly reproduces ``classical_gibbs``
    (no additional move). If ``proposal`` is given (an
    ``EtaLambdaFlowProposal``, trained or untrained), one or more M-H
    ``(Eta, Lambda)`` moves are inserted per **post-burnin** sweep
    (``n >= sample_burnin``) as described in the module docstring;
    ``expected_nf`` must then be given (the joint proposal's frozen
    factor count) and every post-burnin sweep's actual factor count is
    checked against it.

    ``move_mode`` selects which redesign this call runs:

    - ``"joint"`` (default, Milestone 1's original design): one
      ``520``-dimensional move per sweep proposing all of ``(Eta,
      Lambda)`` at once. ``context`` must be given (the proposal's
      precomputed, static ``encode_context(X, Y)`` output -- ``(X,
      Y)``-only conditioning, encoded once by the caller for the whole
      run, matching the Frozen Neural Representation section's
      independence-sampler design).
    - ``"per_factor"`` (the one permitted redesign attempt, see
      ``docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_block_redesign_preregistration_2026-09-17.md``):
      ``expected_nf`` sequential ``130``-dimensional moves per sweep,
      one per factor, each conditioned on that factor's residualized
      target (holding every other factor fixed at its current value --
      an exact, not approximated, reduction of the same joint target,
      per the preregistration's derivation) and proposed by the same
      shared proposal, re-conditioned on ``(X, Y, AlphaInd[h])`` fresh
      every sweep. ``AlphaInd[h]`` is a per-sweep-varying MCMC state
      (unlike ``(X, Y)``), so unlike ``"joint"``'s single static
      ``context``, this mode requires ``X_tensor``/``Y_tensor`` instead
      of a precomputed ``context``, and re-encodes context internally,
      once per factor per sweep (cheap: only the small DeepSets encoder
      re-runs, not the flow itself, which is still evaluated exactly
      once per move as before). Each factor's accepted/rejected move
      updates that factor's slice of ``Eta``/``Lambda`` in place before
      the next factor's move is attempted, matching how the classical
      sampler's own blocked updates always condition on the freshest
      available state.
    - ``"hmc"`` (``neural_hmsc_eta_lambda_hmc_v0_1``, no trained
      proposal): one Metropolis-corrected HMC step per post-burnin
      sweep, using the exact gradient of the same oracle. ``proposal``
      must be ``None``; ``context``/``X_tensor``/``Y_tensor`` are
      unused. ``num_leapfrog_steps``, ``hmc_initial_step_size``,
      ``hmc_target_accept_prob``, ``hmc_adaptation_fraction`` configure
      the kernel and its warm-started step-size adaptation (see the
      module docstring).

    ``on_nf_mismatch`` controls what happens if ``Eta``'s factor count is
    not ``expected_nf`` once burn-in ends (a real, observed outcome for
    some datasets -- ``updateNf``'s shrinkage-driven adaptation can
    converge somewhere other than ``nfMin`` by the end of burn-in, not
    just fluctuate transiently through it): ``"raise"`` (default) raises
    immediately, matching the module's original strict safety check --
    appropriate for ordinary-fixture/calibration work where an unexpected
    factor count should stop and be investigated. ``"fallback_to_classical"``
    instead disables the M-H move for the rest of this run (equivalent to
    ``classical_gibbs`` from that point on) and records the mismatch in
    the returned dict's ``nf_mismatch`` field -- appropriate for the real
    Fixed Validation run, where a per-context factor-count mismatch is
    handled the same way this protocol already handles any other
    per-context ineligibility (excluded from that candidate's scoring on
    that context, not a fatal error), not invented as a new exception to
    the established pattern.

    Returns a dict of stacked numpy arrays (``Beta``, ``Lambda``, ``Psi``,
    ``Delta``, ``Eta``, ``AlphaInd``, ``sigma``, each ``[num_samples,
    ...]`` for this scope's single random level) plus, if a move was
    requested (``proposal`` given, or ``move_mode="hmc"``):
    ``nf_mismatch`` (``None`` if never mismatched, else the actual
    factor count observed), and either ``mh_log`` (``"joint"``/
    ``"per_factor"`` modes -- per-move ``accepted``/``log_accept_ratio``
    lists, with a parallel ``factor`` list in ``"per_factor"`` mode) or
    ``hmc_log`` (``"hmc"`` mode -- per-move ``accepted``/
    ``log_accept_ratio``/``step_size``/``in_adaptation_phase`` lists,
    one entry per post-burnin sweep), all empty from the point of a
    fallback onward.
    """
    if on_nf_mismatch not in {"raise", "fallback_to_classical"}:
        raise ValueError(f"on_nf_mismatch must be 'raise' or 'fallback_to_classical', got {on_nf_mismatch!r}")
    if move_mode not in {"joint", "per_factor", "hmc"}:
        raise ValueError(f"move_mode must be 'joint', 'per_factor', or 'hmc', got {move_mode!r}")
    if rng_seed is not None:
        tf.keras.utils.set_random_seed(rng_seed)

    if move_mode == "hmc" and proposal is not None:
        raise ValueError("proposal must be None when move_mode='hmc' -- HMC has no trained proposal")
    move_requested = (proposal is not None) or (move_mode == "hmc")
    move_enabled = move_requested
    nf_mismatch: int | None = None
    if move_requested and expected_nf is None:
        raise ValueError("expected_nf is required when a move is requested")
    if proposal is not None and move_mode == "joint" and context is None:
        raise ValueError("context is required when proposal is given and move_mode='joint'")
    if proposal is not None and move_mode == "per_factor" and (X_tensor is None or Y_tensor is None):
        raise ValueError("X_tensor and Y_tensor are required when proposal is given and move_mode='per_factor'")

    params = _copy_params(init_params)
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)

    step_num = sample_burnin + num_samples * sample_thining
    samples = {"Beta": [], "Lambda": [], "Psi": [], "Delta": [], "Eta": [], "AlphaInd": [], "sigma": []}
    mh_log = {"accepted": [], "log_accept_ratio": [], "factor": []}
    hmc_log = {"accepted": [], "log_accept_ratio": [], "step_size": [], "in_adaptation_phase": []}
    hmc_num_adaptation_steps = max(int(hmc_adaptation_fraction * num_samples * sample_thining), 1)
    hmc_state_step = 0
    hmc_step_size = tf.constant(hmc_initial_step_size, dtype=dtype)
    hmc_log_averaging_step = None
    hmc_error_sum = None
    seed_counter = int(rng_seed) if rng_seed is not None else 0

    # move_mode="hmc" only: the kernel is built ONCE (lazily, on the
    # first post-burnin sweep, once nf_now is known) and reused for
    # every subsequent sweep, reading the current sweep's conditioning
    # values from this mutable box rather than closing over them
    # directly. A real bug, caught the hard way: building a fresh
    # tfp.mcmc.HamiltonianMonteCarlo/DualAveragingStepSizeAdaptation
    # instance every sweep (the first version of this code did, since
    # target_log_prob_fn is genuinely sweep-varying) leaked memory
    # without bound across a real ~10000-sweep post-burnin run -- every
    # one of the real Fixed Validation candidate's first 27 LUMI jobs
    # OOM-killed or timed out (docs/neural_hmsc_eta_lambda_hmc_v0_1_fixed_validation_plan_2026-09-20.md's
    # candidate stage), each stuck well short of even its first
    # chain's expected wall-clock, the signature of per-sweep-growing
    # memory pressure. TFP's kernel objects are designed to be built
    # once and reused; this box lets that happen even though the
    # target itself changes every sweep.
    _hmc_cond: dict = {}

    def _hmc_target_log_prob_fn(flat_state):
        Eta_b, Lambda_b = unflatten_eta_lambda(
            flat_state, n_sites=_hmc_cond["n_sites"], n_species=_hmc_cond["n_species"], nf=_hmc_cond["nf"]
        )
        return eta_lambda_exact_conditional_log_target(
            Eta_b, Lambda_b, Beta=_hmc_cond["Beta"], Z=_hmc_cond["Z"], iD=_hmc_cond["iD"], X=_hmc_cond["X"],
            iWg_at_alpha=_hmc_cond["iWg_at_alpha"], detWg_at_alpha=_hmc_cond["detWg_at_alpha"],
            Psi=_hmc_cond["Psi"], Delta=_hmc_cond["Delta"],
        )

    _hmc_kernel = None

    for n in range(step_num):
        params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)

        params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)

        if flag_update_beta_eta:
            params["Beta"], params["Eta"] = updateBetaEta(
                params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype
            )

        params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
        params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
        params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
        params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
        params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)

        # Only after burn-in: updateNf (below, transient-only) can change
        # Eta/Lambda's factor count, but the proposal is frozen to a fixed
        # dimensionality. A live run against a fresh, non-ledger dataset
        # (never exercised before this) hit exactly this -- nf grew from
        # 2 to 3 mid-burn-in. Post-burnin, updateNf never runs again, so
        # nf is permanently stable once reached -- and ESS, the quantity
        # this whole protocol's efficiency gate is about, is itself a
        # post-burnin concept, so restricting the M-H move to this phase
        # costs nothing relative to the preregistration's own scientific
        # question.
        if move_enabled and n >= sample_burnin:
            nf_now = int(params["Eta"][0].shape[-1])
            if nf_now != expected_nf:
                if on_nf_mismatch == "raise":
                    raise RuntimeError(
                        f"sweep {n}: Eta's factor count is {nf_now}, expected {expected_nf} -- "
                        "the move is frozen to a fixed dimensionality and cannot "
                        "handle a factor-count change from updateNf. This scope was assumed, "
                        "not guaranteed -- see the module docstring."
                    )
                nf_mismatch = nf_now
                move_enabled = False  # fall back to classical_gibbs for the rest of this run
        if move_enabled and n >= sample_burnin and move_mode == "joint":
            iWg_full = tf.constant(rLHyperparams[0]["iWg"], dtype=dtype)
            detWg_full = tf.constant(rLHyperparams[0]["detWg"], dtype=dtype)
            alpha_ind = params["AlphaInd"][0]
            iWg_at_alpha = tf.gather(iWg_full, alpha_ind)
            detWg_at_alpha = tf.gather(detWg_full, alpha_ind)
            Beta_sweep, Z_sweep, iD_sweep = params["Beta"], params["Z"], params["iD"]
            Xeff_sweep = params["Xeff"]
            Psi_sweep, Delta_sweep = params["Psi"][0], params["Delta"][0]

            def target_log_prob_fn(
                Eta_b, Lambda_b,
                _Beta=Beta_sweep, _Z=Z_sweep, _iD=iD_sweep, _X=Xeff_sweep,
                _iWg=iWg_at_alpha, _detWg=detWg_at_alpha, _Psi=Psi_sweep, _Delta=Delta_sweep,
            ):
                return eta_lambda_exact_conditional_log_target(
                    Eta_b, Lambda_b, Beta=_Beta, Z=_Z, iD=_iD, X=_X,
                    iWg_at_alpha=_iWg, detWg_at_alpha=_detWg, Psi=_Psi, Delta=_Delta,
                )

            # Cast to float32 before crossing into the proposal: the
            # classical sampler is float64 throughout, but the trained
            # proposal's MAF (and its base distribution) is natively
            # float32 -- metropolis_hastings_joint_move's own log-ratio
            # combination already casts every log-probability term to
            # float64 individually (see that function's own comment for
            # why), but it still calls proposal.log_prob_from_context on
            # Eta_current/Lambda_current directly, which requires them to
            # already be float32. The oracle itself tolerates either
            # dtype (it casts Beta/Z/... to match Eta's own dtype
            # internally), so evaluating it at a float32 "current" point
            # here is consistent with how it already evaluates the
            # proposal's native-float32 "proposed" point.
            Eta_current = tf.cast(params["Eta"][0][None, :, :], tf.float32)
            Lambda_current = tf.cast(params["Lambda"][0][None, :, :], tf.float32)
            seed_counter += 1
            Eta_next, Lambda_next, accepted, log_accept_ratio = metropolis_hastings_joint_move(
                Eta_current, Lambda_current,
                context=context, proposal=proposal, target_log_prob_fn=target_log_prob_fn,
                seed=seed_counter,
            )
            params["Eta"][0] = tf.cast(Eta_next[0], dtype)
            params["Lambda"][0] = tf.cast(Lambda_next[0], dtype)
            mh_log["accepted"].append(bool(accepted.numpy()))
            mh_log["log_accept_ratio"].append(float(log_accept_ratio.numpy()))

        if move_enabled and n >= sample_burnin and move_mode == "per_factor":
            iWg_full = tf.constant(rLHyperparams[0]["iWg"], dtype=dtype)
            detWg_full = tf.constant(rLHyperparams[0]["detWg"], dtype=dtype)
            alpha_ind = params["AlphaInd"][0]
            iWg_at_alpha = tf.gather(iWg_full, alpha_ind)
            detWg_at_alpha = tf.gather(detWg_full, alpha_ind)
            Beta_sweep, Z_sweep, iD_sweep = params["Beta"], params["Z"], params["iD"]
            Xeff_sweep = params["Xeff"]
            Psi_sweep, Delta_sweep = params["Psi"][0], params["Delta"][0]
            # tau[h] = Delta[0]*...*Delta[h] is each factor's own
            # shrinkage precision-scaling (the oracle's own internal
            # computation). A length-1 slice of this at h, passed as the
            # oracle's own "Delta" argument, reproduces exactly the same
            # tau[h] under the oracle's internal cumprod (trivially, since
            # cumprod of a length-1 input returns that same input) -- see
            # the block-redesign preregistration's derivation.
            tau_full = tf.math.cumprod(tf.reshape(Delta_sweep, [-1]))
            alpha_ind_grid_max = tf.cast(tf.shape(iWg_full)[0] - 1, tf.float32)

            for h in range(nf_now):
                Eta_full = params["Eta"][0]
                Lambda_full = params["Lambda"][0]
                Z_adjusted_h = _residualize_for_factor(Z_sweep, Eta_full, Lambda_full, h)

                iWg_h = iWg_at_alpha[h:h + 1]
                detWg_h = detWg_at_alpha[h:h + 1]
                Psi_h = Psi_sweep[h:h + 1, :]
                tau_h = tau_full[h:h + 1]

                def target_log_prob_fn_h(
                    Eta_b, Lambda_b,
                    _Beta=Beta_sweep, _Z=Z_adjusted_h, _iD=iD_sweep, _X=Xeff_sweep,
                    _iWg=iWg_h, _detWg=detWg_h, _Psi=Psi_h, _Delta=tau_h,
                ):
                    return eta_lambda_exact_conditional_log_target(
                        Eta_b, Lambda_b, Beta=_Beta, Z=_Z, iD=_iD, X=_X,
                        iWg_at_alpha=_iWg, detWg_at_alpha=_detWg, Psi=_Psi, Delta=_Delta,
                    )

                # AlphaInd[h] is a per-sweep MCMC state, not a fixed
                # dataset property like (X, Y) -- unlike "joint" mode's
                # single static context, precomputed once by the caller,
                # this context must be re-encoded fresh every sweep, for
                # every factor. This only re-runs the small DeepSets
                # encoder (cheap); the flow itself is still evaluated
                # exactly once per move, as before.
                factor_scale = tf.reshape(tf.cast(alpha_ind[h], tf.float32), [1, 1]) / alpha_ind_grid_max
                context_h = proposal.encode_context(X_tensor, Y_tensor, factor_scale=factor_scale)

                Eta_h_current = tf.cast(Eta_full[:, h:h + 1][None, :, :], tf.float32)
                Lambda_h_current = tf.cast(Lambda_full[h:h + 1, :][None, :, :], tf.float32)
                seed_counter += 1
                Eta_h_next, Lambda_h_next, accepted, log_accept_ratio = metropolis_hastings_joint_move(
                    Eta_h_current, Lambda_h_current,
                    context=context_h, proposal=proposal, target_log_prob_fn=target_log_prob_fn_h,
                    seed=seed_counter,
                )

                new_Eta_col = tf.cast(Eta_h_next[0, :, 0], dtype)
                new_Lambda_row = tf.cast(Lambda_h_next[0, 0, :], dtype)
                eta_cols = tf.unstack(Eta_full, axis=1)
                eta_cols[h] = new_Eta_col
                params["Eta"][0] = tf.stack(eta_cols, axis=1)
                lambda_rows = tf.unstack(Lambda_full, axis=0)
                lambda_rows[h] = new_Lambda_row
                params["Lambda"][0] = tf.stack(lambda_rows, axis=0)

                mh_log["accepted"].append(bool(accepted.numpy()))
                mh_log["log_accept_ratio"].append(float(log_accept_ratio.numpy()))
                mh_log["factor"].append(h)

        if move_enabled and n >= sample_burnin and move_mode == "hmc":
            iWg_full = tf.constant(rLHyperparams[0]["iWg"], dtype=dtype)
            detWg_full = tf.constant(rLHyperparams[0]["detWg"], dtype=dtype)
            alpha_ind = params["AlphaInd"][0]
            iWg_at_alpha = tf.gather(iWg_full, alpha_ind)
            detWg_at_alpha = tf.gather(detWg_full, alpha_ind)

            n_sites_now = int(params["Eta"][0].shape[0])
            n_species_now = int(params["Lambda"][0].shape[-1])
            # Update the mutable conditioning box in place -- the kernel
            # built below (once) reads from this box at call time, so
            # this is how each sweep's actually-current Beta/Z/iD/...
            # reaches the same, reused kernel object.
            _hmc_cond["n_sites"] = n_sites_now
            _hmc_cond["n_species"] = n_species_now
            _hmc_cond["nf"] = nf_now
            _hmc_cond["Beta"] = params["Beta"]
            _hmc_cond["Z"] = params["Z"]
            _hmc_cond["iD"] = params["iD"]
            _hmc_cond["X"] = params["Xeff"]
            _hmc_cond["iWg_at_alpha"] = iWg_at_alpha
            _hmc_cond["detWg_at_alpha"] = detWg_at_alpha
            _hmc_cond["Psi"] = params["Psi"][0]
            _hmc_cond["Delta"] = params["Delta"][0]

            # No float32 boundary to cross (unlike the closed M-H modes'
            # proposal, which was natively float32): the classical
            # sampler's own dtype (float64 by default) is used directly.
            current_flat = flatten_eta_lambda(
                params["Eta"][0][None, :, :], params["Lambda"][0][None, :, :],
                n_sites=n_sites_now, n_species=n_species_now, nf=nf_now,
            )

            if _hmc_kernel is None:
                hmc_inner = tfp.mcmc.HamiltonianMonteCarlo(
                    target_log_prob_fn=_hmc_target_log_prob_fn,
                    step_size=tf.constant(hmc_initial_step_size, dtype=dtype),
                    num_leapfrog_steps=num_leapfrog_steps,
                )
                _hmc_kernel = tfp.mcmc.DualAveragingStepSizeAdaptation(
                    hmc_inner, num_adaptation_steps=hmc_num_adaptation_steps,
                    target_accept_prob=tf.constant(hmc_target_accept_prob, dtype=dtype),
                )

            # Warm-started step-size/log-averaging/error-sum state,
            # threaded manually across sweeps (tfp.mcmc.sample_chain
            # cannot be used here -- it owns its own fixed-length chain,
            # not a single step embedded in an external per-sweep loop --
            # following hmsc.updaters.updateHMC's bootstrap/override
            # pattern, verified against this TFP version directly rather
            # than assumed from that module's own usage).
            bootstrap = _hmc_kernel.bootstrap_results(current_flat)
            if hmc_state_step == 0:
                kernel_results = bootstrap
            else:
                inner_override = _hmc_kernel.step_size_setter_fn(bootstrap.inner_results, hmc_step_size)
                kernel_results = bootstrap._replace(
                    step=hmc_state_step, inner_results=inner_override,
                    new_step_size=hmc_step_size, log_averaging_step=hmc_log_averaging_step,
                    error_sum=hmc_error_sum,
                )

            seed_counter += 1
            next_flat, next_kernel_results = _hmc_kernel.one_step(current_flat, kernel_results)

            hmc_step_size = next_kernel_results.new_step_size
            hmc_log_averaging_step = next_kernel_results.log_averaging_step
            hmc_error_sum = next_kernel_results.error_sum

            Eta_next, Lambda_next = unflatten_eta_lambda(
                next_flat, n_sites=n_sites_now, n_species=n_species_now, nf=nf_now
            )
            params["Eta"][0] = Eta_next[0]
            params["Lambda"][0] = Lambda_next[0]

            accepted = next_kernel_results.inner_results.is_accepted
            log_accept_ratio = next_kernel_results.inner_results.log_accept_ratio
            hmc_log["accepted"].append(bool(accepted.numpy()[0]))
            hmc_log["log_accept_ratio"].append(float(log_accept_ratio.numpy()[0]))
            hmc_log["step_size"].append(float(hmc_step_size.numpy()))
            hmc_log["in_adaptation_phase"].append(hmc_state_step < hmc_num_adaptation_steps)
            hmc_state_step += 1

        params["sigma"] = updateSigma(params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)

        if n < sample_burnin:
            params["Lambda"], params["Psi"], params["Delta"], params["Eta"], params["AlphaInd"] = updateNf(
                params, rLHyperparams, n, dtype
            )

        samInd = (n - sample_burnin + 1) // sample_thining - 1
        if verbose and (n + 1) % verbose == 0:
            tag = f"saving {samInd + 1}" if n >= sample_burnin else "transient"
            print(f"sweep {n + 1}/{step_num} ({tag})", flush=True)

        if n >= sample_burnin and (n - sample_burnin + 1) % sample_thining == 0:
            samples["Beta"].append(params["Beta"].numpy())
            samples["Lambda"].append(params["Lambda"][0].numpy())
            samples["Psi"].append(params["Psi"][0].numpy())
            samples["Delta"].append(params["Delta"][0].numpy())
            samples["Eta"].append(params["Eta"][0].numpy())
            samples["AlphaInd"].append(params["AlphaInd"][0].numpy())
            samples["sigma"].append(params["sigma"].numpy())

    stacked = {key: np.stack(value, axis=0) for key, value in samples.items()}
    if move_requested:
        stacked["hmc_log" if move_mode == "hmc" else "mh_log"] = hmc_log if move_mode == "hmc" else mh_log
        stacked["nf_mismatch"] = nf_mismatch
    return stacked
