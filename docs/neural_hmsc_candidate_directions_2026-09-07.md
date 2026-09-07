# Candidate Directions for a Neural HMSC Contribution (Post Flow-Transport Failure)

Date: 2026-09-07

## Context

Three feature branches have now attempted a neural alternative or
accelerant to classical HMSC MCMC (`hmsc-hpc`'s Gibbs sampler):

1. `feature/neural-hmsc` -- amortized posterior for the full model. Closed;
   see `docs/neural_hmsc_branch_closure_audit_2026-07-27.md`.
2. `feature/generative-neural-hmsc` -- single joint amortized posterior over
   raw latent factors. Closed; collapsed on rotational non-identifiability
   (v1) or never produced a finite gradient (v2).
3. `feature/neural-transport-hmsc` -- two sequential, narrowly-scoped
   redesigns for the fixed-effect-only probit submodel, evaluated under
   this project's "one permitted redesign" discipline:
   - `neural_hmsc_importance_sampling_v0_1` (NIS-HMSC): DeepSets + MAF +
     one-shot SNIS. Terminal failure, every gate
     (`docs/neural_hmsc_importance_sampling_v0_1_fixed_validation_terminal_result_2026-08-04.md`).
   - `neural_hmsc_flow_transport_v0_1`: Set Transformer + flow matching +
     Metropolis-corrected HMC transport. Terminal failure -- correctness
     mechanism held (finite, valid acceptance, good point estimates) but
     posterior shape didn't transfer (correlation `0.808`, SBC `0.883`,
     interval overlap `0.631`) and the learned transport made HMC mix
     roughly 350x *worse* than doing nothing
     (`docs/neural_hmsc_flow_transport_v0_1_fixed_validation_result_2026-09-07.md`).

Per that family's stop rules, this closes the fixed-effect-only-scope
redesign line. Any further neural work needs its own new preregistered
protocol, not a continuation of `neural-transport-hmsc`.

This document records four candidate directions discussed as of this date,
for future reference, so this context isn't lost. None are authorized or
scoped as protocols yet, except direction 3, which is being scoped
separately as `docs/neural_hmsc_targeted_block_v0_1_preregistration_2026-09-07.md`.

## Why a plain repeat of what's already been tried would not be a contribution

Adaptive-flow MCMC (Gabrié et al., "Adaptive Monte Carlo augmented with
normalizing flows," PNAS 2022) or generic amortized SBI, applied to HMSC
as-is, would be an application of an existing general method, not a
JSDM-specific contribution. Existing fast/approximate JSDM tools (`sjSDM`,
`gllvm`, `boral`) already avoid this project's exact failure mode by not
claiming to match MCMC's joint posterior at all -- they optimize a
different objective and validate on downstream ecological accuracy instead.
A genuine contribution needs to target something JSDM-specific that neither
of those escape hatches already covers.

## Direction 1: Identifiability-Respecting Latent-Factor Transport

**The gap.** `Eta`/`Lambda` are identified only up to an orthogonal
rotation (`Eta -> Eta @ Q`, `Lambda -> Lambda @ Q^-T`), plus sign flips and
factor permutations. This is the specific symmetry that collapsed the
`generative-neural-hmsc` v1 attempt (a single joint Gaussian over raw
latent factors). A generic flow asked to map onto one arbitrary point in
this orbit has to somehow learn to break a symmetry it was never told
exists.

**What would be novel.** A transport/amortized posterior that operates on
the *identified* quantity directly (e.g., the induced species covariance
`Lambda @ Lambda.T + Psi`) rather than raw `Eta`/`Lambda`, or an
architecture built equivariant to the rotation/sign/permutation group. Not
solved cleanly for hierarchical JSDM-scale models as far as is known.

**Risk.** High. Equivariant architectures at this scale are genuinely hard
to get right, and this project has already hit non-identifiability-driven
collapse once (v1).

## Direction 2: Cross-Community Amortization (Inductive JSDM Inference)

**The gap.** Every existing JSDM tool -- classical or neural, including
every attempt in this repo -- is fit per-dataset from scratch. No
established "meta-learned"/foundation-model-style JSDM takes a *new*
community (different sites, different or overlapping species, different
covariates) and produces a fast, calibrated posterior or a real MCMC
speedup without retraining.

**What would be novel.** A network trained across many simulated (or real)
communities that measurably generalizes to an unseen dataset. This repo's
permutation-invariant Set Transformer encoder
(`pyhmsc/neural/flow_transport.py`'s `SetTransformerEncoder`) is a
reasonable building block for the variable-dimensionality part of this;
nobody has combined it with Direction 1's identifiability handling.

**Risk.** High, and compounds with Direction 1 if combined (which is where
the biggest payoff would be, per the discussion that produced this
document).

## Direction 3: Surgical Targeting of HMSC's Actual Slow Block

**The gap.** HMSC's Gibbs sampler already uses conditional conjugacy (or
exact conditional draws) for most blocks. The real bottleneck, if one
exists, is likely concentrated in specific hyperparameter blocks or in
strong inter-block coupling (e.g., `Eta`<->`Alpha`, or the `Lambda`
shrinkage chain `Psi`/`Delta`), not in fixed effects or factor scores
themselves. A neural proposal aimed only at that narrow block -- leaving
everything else as untouched classical Gibbs -- sidesteps both
identifiability (Direction 1) and full-joint-amortization (Direction 2)
difficulty entirely.

**Why this is being scoped, not the others.** Lower risk, and -- critically
-- it does not presuppose which block is slow. See
`docs/neural_hmsc_targeted_block_v0_1_preregistration_2026-09-07.md`, whose
Milestone 0 is a purely classical, non-neural diagnostic to measure this
empirically before committing to any specific target.

## Direction 4: Diffusion-Based SBI with Explicit Asymptotic Correction

**The gap.** Recent (~last 2 years) work uses diffusion-model posteriors
with annealed-importance or SMC correction for guaranteed asymptotic
correctness, which may handle multimodality/symmetry better than a single
normalizing flow trained once. Applying this to identifiable-up-to-symmetry
hierarchical models (i.e., combined with Direction 1's problem) would
itself be frontier research, not an established recipe.

**Risk.** Highest of the four -- furthest from anything demonstrated for
this model class.

## How to choose among these later

None of these are a quick redo of what's already failed. Direction 3 has
the best odds of a real, shippable result soonest, precisely because its
first step (Milestone 0) commits to nothing about the neural design until
the actual bottleneck is measured. Directions 1+2 combined are the larger
"breakthrough" bet -- most likely to be a genuine JSDM-specific
contribution if it worked -- but carry the highest risk given this
project's track record of two failures at the *easier*, fixed-effect-only
scope. Direction 4 is noted for completeness; not recommended as a first
move.
