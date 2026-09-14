# Eta/Lambda Joint-Proposal v0.1 Fixed Validation: Execution Plan

Date: 2026-09-14

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `fixed_validation_execution_plan_before_opening_840400m_block`

## Scope

Concretizes the Fixed Validation Gates section of
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_preregistration_2026-09-07.md`
into an executable plan, and resolves one real gap found while doing so
(below), before opening any of the `840400M`/`840500M`/`840800M` sealed
block. Follows this protocol's own established discipline: harness
implementation and calibration on non-ledger fixtures first, real seeds
only once that groundwork is validated.

## A Real Gap: Two Calibrations Specified as "During the Disposable Gate" Never Happened

The preregistration's Fixed Validation Gates section requires:

- "gold-standard reference control validity (its own split R-hat/ESS
  criteria, calibrated during its own escalation procedure...)"
- "`joint_proposal_trained`'s M-H acceptance rate in a to-be-calibrated
  healthy range... calibrated during the disposable gate, not invented
  here"

Milestone 1b's actual disposable gate
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_disposable_gate_2026-09-08.md`)
ran an operational-only mechanical smoke check with an **untrained**
proposal (10% natural acceptance rate against Milestone 1a's oracle, no
range calibration attempted). This was not an oversight at the time: a
"trained-proposal acceptance-rate healthy range" cannot be calibrated
before a proposal has been trained, and production training did not
happen until now (`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_production_training_corrected_complete_2026-09-14.md`).
The preregistration's own sequencing (disposable gate before production
training) makes its literal instruction here impossible to satisfy as
written.

**Resolution, stated transparently rather than silently skipped**: both
calibrations run now, using non-ledger seeds, as the first stage of
Fixed Validation execution (not retroactively inserted into the closed
disposable gate). This is the earliest point at which a trained proposal
has existed, so it is the earliest point these calibrations could
honestly happen.

## Harness: Where the M-H Move Goes in the Sweep

No existing code runs an M-H move for `(Eta, Lambda)` inside a live,
per-sweep-varying classical Gibbs loop -- Milestone 1b's own tests and
disposable gate used fixed/synthetic conditioning values, not a running
sampler. Per this protocol's Non-Goals, `hmsc/gibbs_sampler.py` and every
named updater (`updateBetaLambda`, `updateBetaEta`, `updateEta`,
`updateAlpha`, `updateLambdaPriors`, `updateSigma`, `updateZ`) must not
be modified -- they run exactly as HMSC's classical sampler already runs
them, for every candidate including the promotion candidate. A new
module (`pyhmsc/neural/eta_lambda_augmented_sampler.py`) will reimplement
the per-sweep call sequence unchanged, calling the same updater functions
in the same order, adding exactly one optional step.

**Insertion point, justified directly from the preregistration's own
text**: "The M-H accept/reject for the additional move uses Milestone
1a's oracle, evaluated at the *current* sweep's `Beta`/`Z`/`Alpha`/`Psi`/`Delta`."
`AlphaInd` is a required argument to
`eta_lambda_exact_conditional_log_target` (via `iWg_at_alpha`/
`detWg_at_alpha`, gathered at the current `AlphaInd`), so the oracle
cannot be evaluated until that sweep's `updateAlpha` has already run.
The M-H move is therefore inserted **after `updateAlpha`, before
`updateSigma`** -- the sweep position where every value the oracle needs
(`Beta`, `Z`/`iD`, `AlphaInd`, `Psi`, `Delta`) is current, and inserting
it there (rather than at the very end of the sweep) means `updateSigma`'s
own draw for that sweep uses the post-M-H `Eta`/`Lambda`, consistent with
how every other classical step already conditions on the freshest
available state of everything else.

Per the Frozen Neural Representation section, the proposal's context is
`(X, Y)`-only and static per dataset (not re-encoded per sweep) -- the
harness encodes each dataset's context once, before the sweep loop
begins, and reuses it for every M-H step. **Architecture note**: the
proposal actually built and trained (`pyhmsc.neural.eta_lambda_joint_proposal.EtaLambdaFlowProposal`,
a MAF, not the preregistration's originally-named RK4/flow-matching
CNF) is used here, per the architecture correction already documented
transparently in
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_milestone_1b_ordinary_fixtures_2026-09-08.md`
-- this plan does not revisit that decision.

## Clarifying How the Three Candidates Actually Get Evaluated

The preregistration states `classical_gibbs`'s "own aggregated results
serve as this baseline directly, no re-run needed" (Milestone 0's
830M-block measurement, 8 datasets) -- this is read as applying
specifically to the **efficiency gate** (median bulk-ESS-per-wall-clock-second),
a property of the sampler's own dynamics on this model scope, not tied
to using identical contexts. `840500001`-`840500216` (`216` seeds) is
read as `2` candidates (`joint_proposal_untrained`, `joint_proposal_trained`)
x `27` fresh `840400M` contexts x `4` chains/candidate/context --
`2 x 27 x 4 = 216`, exactly matching the reserved count. `classical_gibbs`
does not get fresh chains on the `840400M` contexts. The posterior-summary-correlation/
truth-RMSE/SBC-coverage/interval-overlap parity gates are scored for
**both** `joint_proposal_untrained` and `joint_proposal_trained` against
the `840800M` gold-standard reference on the same `27` contexts (not
`classical_gibbs`, which has no chains on these contexts to compare) --
keeping the untrained control meaningful (isolating whether parity, if
achieved, is due to training or just the joint-move mechanism itself).
This reading is made explicit here because the preregistration does not
spell it out in this much detail; it is a clarifying interpretation, not
a threshold or gate change, and is recorded transparently rather than
assumed silently.

## Staged Execution Plan

1. **Implement the augmented-sampler harness** (non-ledger fixtures).
   Critical correctness check: with no M-H move inserted (`classical_gibbs`
   configuration), the harness must reproduce `hmsc/gibbs_sampler.py`'s
   own output on the same seed (same call sequence, same RNG
   consumption) -- proving the harness is a faithful superset, not an
   independent reimplementation that could silently diverge from the
   real classical sampler.
2. **Gold-standard escalation** (non-ledger seed, `classical_gibbs`-only,
   long chains): extend sweep budget across independently-initialized
   chains until between-chain agreement on the induced `Eta @ Lambda`
   effect stabilizes -- same methodology as the production teacher-chain
   escalation, run fresh because this reference's role (long-run ground
   truth, not training-corpus diversity) may need a different budget.
3. **M-H healthy-acceptance-range calibration** (non-ledger seed, using
   the actual trained checkpoint): run the augmented sampler with
   `joint_proposal_trained` across multiple non-ledger datasets/chains,
   characterize the empirical acceptance-rate distribution, and set a
   healthy range from first principles for independence samplers (an
   acceptance rate too low indicates poor proposal/target overlap; too
   high, implausibly for a `260`-dimensional joint proposal, would
   itself be worth investigating rather than assuming) -- documented
   with the actual observed numbers, not invented before seeing them.
4. **Open `840400M`/`840500M`/`840800M`** and run the real `27`-context,
   `2`-candidate evaluation plus gold-standard chains, using the
   calibrated settings from steps 2-3.
5. **Score every gate** from the Fixed Validation Gates section and
   write up the result honestly, including if it is a negative result
   (posterior parity without efficiency improvement, or an outright
   parity failure) -- per this branch's stop rules, that is a documented
   negative result, not something to route around.

## Stop Rules (Unchanged, Restated for This Stage)

No seed from `840400M`/`840500M`/`840800M` opens before steps 1-3 above
are complete and locally validated. No post-hoc gate or threshold tuning
once real evaluation begins. A fixed-validation failure keeps
`840600M`/`840700M` sealed and closes this specific redesign attempt (one
further attempt permitted within this scope per the preregistration's own
rule, not exercised by this document).
