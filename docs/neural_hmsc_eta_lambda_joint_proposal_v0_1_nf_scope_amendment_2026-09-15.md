# Eta/Lambda Joint-Proposal v0.1: Frozen Model Scope Amendment -- `nf=4`

Date: 2026-09-15

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `frozen_scope_amended_nfmin_nfmax_4`

## What Changed and Why

Follows
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_nf_scope_failure_2026-09-14.md`:
every real production teacher chain (`288/288`) and
every tested fresh non-ledger dataset converged to `nf=4`, not the
`nf=2` (`nfMin`) the candidate's architecture was frozen to, under the
Frozen Model Scope's own originally-permitted `nfMax=4` adaptation.

**Pinning `nfMin=nfMax=2` was considered and rejected.** The
Dunson/Legramanti shrinkage prior and `updateNf`'s adaptation are not
incidental machinery -- they are how classical HMSC is meant to
determine how many latent factors the data actually support. At this
protocol's frozen scope (100 sites, 30 species, one `spatial_full`
level), letting that adaptation run as designed consistently produces
`nf=4`. Forcing `nfMin=nfMax=2` now, specifically because the existing
neural architecture was built for `2`, would mean comparing the neural
candidate against an artificially constrained classical model that
Milestone 0 never actually diagnosed and that classical HMSC would not
produce unconstrained -- exactly the kind of post-hoc adjustment this
branch's stop rules forbid ("no post-hoc calibration, gate tuning,
threshold tuning ... permitted").

**`nfMin=nfMax=4` is adopted instead**: the value classical HMSC's own
adaptation actually and consistently converges to at this scope, with
`100%` consistency across every dataset checked so far (`288` real
production chains, `3/3` tested non-ledger datasets). Pinning at `4`
(rather than leaving it unconstrained up to `4`) is a deliberate choice
to prevent the same failure recurring at a *different* value for some
future dataset -- the whole point of this incident was an assumption
about `nf` never being verified; this amendment does not repeat that,
it fixes `nf` and will verify it holds via the augmented sampler's
existing (already-built) mismatch-detection safety check.

## Scope Table Update

| Item | Was | Now |
|---|---|---|
| latent factors | `2` (starting/`nfMin`; `updateNf` adaptation unconstrained up to `nfMax=4`) | `4` (`nfMin=nfMax=4`, fixed -- `updateNf`'s adaptation is disabled by construction, since there is nowhere left to adapt to) |

Every other row of the Frozen Model Scope table is unchanged.

## What This Requires (Not Yet Done, Tracked Separately)

1. Fix the pooling bug in both production-training scripts (`eta_by_chain.reshape(-1, N_SITES, N_FACTORS)`
   with `N_FACTORS` hardcoded to `2` silently scrambled real `nf=4` data
   instead of erroring) -- derive the pooling shape from the data itself,
   not a separately-maintained constant, so a future scope value can
   never again silently mismatch.
2. Resize the encoder/flow architecture's flattened dimension from
   `n_sites*2 + 2*n_species` to `n_sites*4 + 4*n_species` -- a
   dimensionality change only; `EtaLambdaContextEncoder`/`EtaLambdaFlowProposal`'s
   architecture does not otherwise depend on the specific factor count.
3. Retrain: no new MCMC is needed. The real teacher draws already on
   LUMI (job `21910928`, `58/72` eligible contexts) were never
   themselves corrupted -- only the pooling step that fed them into
   training was. Once the pooling bug is fixed and the architecture is
   resized, the existing `posterior.h5` files can be reused directly.
4. Update the gold-standard-escalation and M-H-acceptance-calibration
   scripts (both cancelled mid-run when this was found) to construct
   models with `nfMin=nfMax=4` and resubmit.
5. Milestone 1a's oracle and Milestone 1b's own ordinary-fixture tests
   are unaffected (they already pinned their own tiny fixtures'
   `nfMin`/`nfMax` explicitly) and do not need to change.

## Explicit Non-Claims

This amendment does not itself retrain anything, does not select a
final architecture, and does not claim the retrained-at-`nf=4` candidate
will pass any Fixed Validation gate -- it only corrects the frozen scope
to match classical HMSC's own actually-observed behavior at this scope,
which is a prerequisite for any of that work to be meaningful.
