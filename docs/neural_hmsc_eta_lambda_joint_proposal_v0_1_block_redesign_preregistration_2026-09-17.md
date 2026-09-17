# Eta/Lambda Joint-Proposal v0.1: Per-Factor Block Redesign (One Permitted Redesign Attempt)

Date: 2026-09-17

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `preregister_per_factor_block_redesign_before_implementation`

## Authorization Boundary

Per this protocol's own stop rules ("the 'one permitted redesign' rule
permits one further attempt within this scope if this one fails"), and
following the acceptance-calibration failure recorded in
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_mh_acceptance_calibration_result_2026-09-17.md`
(`0%` acceptance, `0/4000` moves, across `4` independent datasets),
this document preregisters that one permitted redesign attempt within
the same `Eta`/`Lambda`-block scope. No implementation begins until this
document is hash-frozen in a clean commit, matching every prior protocol
on this branch.

## Why the Prior Design Failed, and Why This Redesign Targets That Cause Specifically

The closure document's diagnosis: independence Metropolis-Hastings
acceptance collapses exponentially as the proposed block's dimension
grows, because per-dimension approximation error compounds
multiplicatively across the acceptance ratio. The prior design proposed
the **entire** `(Eta, Lambda)` joint in one `520`-dimensional move
(`100` sites `x` `4` factors `+` `4` factors `x` `30` species, at the
amended `nfMin=nfMax=4` scope). This redesign does not change the
frozen scope, the oracle, the classical sampler, or the M-H mechanism
itself -- it changes **what one move proposes**: one factor's slice of
`(Eta, Lambda)` at a time (`130` dimensions: `100` sites `+` `30`
species), `4` sequential moves per sweep instead of `1`, cutting the
per-move dimensionality by `4x`.

## Why This Is Exact, Not an Approximation

The full joint conditional target (Milestone 1a's oracle,
`pyhmsc.neural.eta_lambda_oracle.eta_lambda_exact_conditional_log_target`,
**unchanged, not re-derived**) is:

```
log p(Eta, Lambda | Beta, Z, AlphaInd, Psi, Delta, X, Y)
    = -0.5 * sum(iD * (Z - X@Beta - Eta@Lambda)^2)
    + log_prior_Lambda(Lambda | Psi, Delta)
    + log_prior_Eta(Eta | AlphaInd, iWg, detWg)
```

Both priors already factorize per factor `h` by construction (`Eta`'s
spatial prior is independent per factor column; `Lambda`'s
Dunson-shrinkage prior is independent per `(h, species)` cell). The only
term that does not trivially separate is the likelihood, because
`Eta @ Lambda = sum_h Eta[:, h] (x) Lambda[h, :]` is a sum over factors.
Holding every factor `h' != h` fixed at its current sweep value, the
likelihood conditional on factor `h` alone is exactly a function of the
**residual**:

```
R_h := Z - X@Beta - sum_{h' != h} Eta[:, h'] (x) Lambda[h', :]
```

so that `log p(Eta_h, Lambda_h | R_h, ...) = -0.5*sum(iD*(R_h - Eta_h (x) Lambda_h)^2) + log_prior_Lambda_h + log_prior_Eta_h`
-- which is **exactly** what the existing oracle function computes if
called with `Z` replaced by `R_h`, `Eta`/`Lambda` replaced by their
single-factor slices (`nf=1`), `iWg_at_alpha`/`detWg_at_alpha` sliced to
`[AlphaInd[h]]` only, `Psi` sliced to `Psi[h:h+1, :]`, and `Delta`
replaced by a length-`1` tensor holding the already-computed cumulative
product `cumprod(Delta)[h]` (so that `cumprod` of the length-`1` input
trivially returns that same scalar). This requires **zero changes to
the oracle module** -- only a calling-convention change in the harness
that constructs `R_h` and the sliced arguments. Because this is an exact
algebraic reduction of an already-validated function, not a new
derivation, it does not need Milestone 1a's own empirical-parity
validation repeated -- a shape/smoke ordinary-fixture test confirming
the slicing bookkeeping is correct is what stage 1 below actually needs.

## What Changes

1. **Augmented-sampler harness**
   (`pyhmsc/neural/eta_lambda_augmented_sampler.py`): after `updateAlpha`,
   insert `nf` sequential per-factor M-H moves (not `1` joint move).
   For factor `h`: compute `R_h`, slice `iWg_at_alpha`/`detWg_at_alpha`/`Psi`/`cumprod(Delta)[h]`,
   call the same `metropolis_hastings_joint_move` (unchanged) with
   `Eta_h`/`Lambda_h` and the per-factor proposal/context. Each accepted
   move updates that factor's slice in place before the next factor's
   move is attempted (matching how the classical sampler's own blocked
   updates always condition on the freshest available state).
2. **Proposal architecture**
   (`pyhmsc/neural/eta_lambda_joint_proposal.py` or a new sibling
   module): `EtaLambdaFlowProposal`'s flattened dimension shrinks from
   `n_sites*nf + nf*n_species` to `n_sites + n_species` (`130`, not
   `520`). To avoid training `4` independent proposals on a `4x`-smaller
   slice of pooled data each, one proposal is **shared across factors**,
   conditioned on `(X, Y, AlphaInd[h])` -- the per-factor spatial-scale
   index is exactly the one piece of per-factor-varying information the
   prior itself depends on, so it is a principled, minimal addition to
   the existing `(X, Y)`-only context, not an arbitrary one.
3. **Training corpus**: no new MCMC. The same real teacher draws
   (job `21910928`'s `posterior.h5` files, `58` eligible contexts) are
   re-sliced per factor (`Eta[:, :, h]`, `Lambda[:, h, :]` for each of
   the `4` factors, each context's pooled draws now contributing `4x`
   as many `(Eta_h, Lambda_h, AlphaInd[h])` training examples as before,
   since every factor of every draw is now a separate training example
   for the shared model).
4. **Everything else is unchanged**: frozen model scope
   (`nfMin=nfMax=4`), classical updaters, seed roles and ranges, gold-standard
   escalation result (`360000` sweeps, already established), Milestone
   1a's oracle.

## Staged Execution Plan

1. Implement the per-factor oracle-calling convention (harness-side
   slicing) and the shared per-factor proposal architecture; validate
   via ordinary fixtures (non-ledger, ``below one million`` seeds) --
   shape/smoke tests confirming the residual/slicing bookkeeping is
   correct, plus reusing the disposable gate's own
   no-drift-on-rejection check for a per-factor move.
2. Retrain: re-slice the existing `58`-context real corpus per factor
   and retrain the shared proposal (no new MCMC).
3. Recalibrate M-H acceptance at the new, `130`-dimensional block size,
   the same empirical, non-ledger-seed methodology as before (not
   assuming this fixes the problem -- measuring it).
4. Only if acceptance is now in a workable range: proceed toward the
   real `27`-context Fixed Validation evaluation. If acceptance is
   again effectively zero, this closes Direction 3 (the "surgical
   targeting" family) entirely, per the stop rules' "pause pending a
   materially different approach" clause -- this would be the second
   failure at this specific scope, and no further redesign is permitted
   within it.

## Explicit Non-Claims

This document does not claim the per-factor design will achieve a
workable acceptance rate -- only that it is a principled, exact (not
approximated), lower-risk-of-implementation-bug next step targeting the
specific failure mode already diagnosed. It does not reopen any sealed
seed range, does not change the frozen model scope, and does not modify
the oracle or any classical updater.

## Next Authorized Step

Hash-freeze this document in one clean commit. Then implement and
validate stage 1 (ordinary fixtures only, non-ledger seeds) under a
separate authorization decision.
