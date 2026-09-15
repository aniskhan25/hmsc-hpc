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
per-sweep re-encoding).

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
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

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
from pyhmsc.neural.eta_lambda_joint_proposal import metropolis_hastings_joint_move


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
) -> dict:
    """Runs ``num_samples`` post-burnin draws (``sample_burnin`` transient
    sweeps, thinned by ``sample_thining``) of HMSC's classical Gibbs
    sweep, for this protocol's frozen single-random-level scope.

    If ``proposal`` is ``None``: exactly reproduces ``classical_gibbs``
    (no additional move). If ``proposal`` is given (an
    ``EtaLambdaFlowProposal``, trained or untrained -- ``context`` must
    be its precomputed ``encode_context(X, Y)`` output), one M-H
    ``(Eta, Lambda)`` move is inserted per **post-burnin** sweep
    (``n >= sample_burnin``) as described in the module docstring;
    ``expected_nf`` must then be given (the joint proposal's frozen
    factor count) and every post-burnin sweep's actual factor count is
    checked against it.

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
    ...]`` for this scope's single random level) plus, if ``proposal`` was
    given: ``mh_log`` (per-post-burnin-sweep ``accepted``/``log_accept_ratio``
    lists, empty from the point of a fallback onward) and ``nf_mismatch``
    (``None`` if never mismatched, else the actual factor count observed).
    """
    if on_nf_mismatch not in {"raise", "fallback_to_classical"}:
        raise ValueError(f"on_nf_mismatch must be 'raise' or 'fallback_to_classical', got {on_nf_mismatch!r}")
    if rng_seed is not None:
        tf.keras.utils.set_random_seed(rng_seed)

    mh_move_enabled = proposal is not None
    nf_mismatch: int | None = None
    if mh_move_enabled and (context is None or expected_nf is None):
        raise ValueError("context and expected_nf are required when proposal is given")

    params = _copy_params(init_params)
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)

    step_num = sample_burnin + num_samples * sample_thining
    samples = {"Beta": [], "Lambda": [], "Psi": [], "Delta": [], "Eta": [], "AlphaInd": [], "sigma": []}
    mh_log = {"accepted": [], "log_accept_ratio": []}
    seed_counter = int(rng_seed) if rng_seed is not None else 0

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
        if mh_move_enabled and n >= sample_burnin:
            nf_now = int(params["Eta"][0].shape[-1])
            if nf_now != expected_nf:
                if on_nf_mismatch == "raise":
                    raise RuntimeError(
                        f"sweep {n}: Eta's factor count is {nf_now}, expected {expected_nf} -- "
                        "the joint proposal is frozen to a fixed dimensionality and cannot "
                        "handle a factor-count change from updateNf. This scope was assumed, "
                        "not guaranteed -- see the module docstring."
                    )
                nf_mismatch = nf_now
                mh_move_enabled = False  # fall back to classical_gibbs for the rest of this run
        if mh_move_enabled and n >= sample_burnin:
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
    if proposal is not None:
        stacked["mh_log"] = mh_log
        stacked["nf_mismatch"] = nf_mismatch
    return stacked
