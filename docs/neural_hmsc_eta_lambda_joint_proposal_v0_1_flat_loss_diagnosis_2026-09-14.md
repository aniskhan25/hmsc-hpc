# Eta/Lambda Joint-Proposal v0.1 Flat-Loss Diagnosis

Date: 2026-09-14

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `root_cause_identified_context_encoder_produces_near_uninformative_signal`

## Scope

Follows up on the open concern in
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_production_training_complete_2026-09-13.md`:
production training's loss went `340.68 -> 338.54` over `200` epochs,
essentially flat. This diagnosis investigates whether that reflects a
genuinely hard estimation problem or an optimization/implementation
issue. Purely local, no new compute or seeds -- reused real teacher
draws already on disk from the level-3 re-calibration smoke test
(contexts `840200002`-`840200004`; `840200001`'s local files were lost to
a later overwrite, not needed given 3 contexts sufficed) plus synthetic
diagnostics. No files in this investigation are part of the frozen
protocol.

## Finding 1: The Trained Network Is Worse Than a Trivial Baseline

A diagonal-Gaussian fit (per-dimension mean/std only, **no context, no
structure**) to the real pooled `(Eta, Lambda)` draws achieves NLL
`~300-306` per draw (`~1.16-1.18` nats/dim). The actual trained
production checkpoint's loss plateaus at `~335-340`. A correctly
functioning conditional MAF strictly contains the diagonal-Gaussian case
(one MAF layer can represent an arbitrary per-dimension affine map), so
it should be able to match or beat this trivial baseline at minimum.
Landing consistently *worse* than it after `100`-`200` epochs of training
is not consistent with "this is just a hard problem" -- a hard problem
would plateau somewhere above the trivial baseline if conditioning adds
little value, not *below* it while conditioning is supposed to help.

## Finding 2: More Epochs, No Clipping, Higher LR, Bigger Network -- None of It Helps Much

Ablations on the real `3`-context corpus (`100` epochs each): baseline
(`clip=5, hidden=64`) final loss `338.70`; no gradient clipping `339.42`;
`10x` higher initial LR `338.19`; bigger network (`hidden=128`) `334.64`.
Pre-clip gradient norms were already small (`6.0`-`7.7` at epoch `0`,
`~1` by the end) -- gradient clipping at `5.0` was never the bottleneck.
All four variants show the same qualitative pattern: a modest early
improvement, then persistent, non-monotonic wobble in a narrow band, no
real convergence.

A synthetic toy problem (three contexts, each with an easily-learnable,
low-noise, distinct constant target -- an ideal MAF should reach an NLL
near `-410`) confirms this is not an epoch-budget issue: extending
training to `3000` epochs (`15x` the frozen budget), with no gradient
clipping and a higher fixed learning rate, the loss drops fast for
`~300` epochs (`2114 -> 1488`) and then goes **completely flat**
(`1488.22 -> 1486.59` from epoch `300` to `2999`, a `0.1%` change over
`2700` additional epochs). This rules out "just needs more training."

## Finding 3: Root Cause -- The Context Encoder's Output Is Near-Uninformative

Encoding three genuinely different real datasets (`840200002`-`004`) at
initialization:

- Context-vector norms: `~0.11`-`0.12` (small, in a `64`-dimensional
  space).
- Pairwise distances between contexts: `0.014`-`0.070` -- a small
  fraction of the vectors' own magnitude, meaning the encoder barely
  distinguishes genuinely different datasets.
- Swapping the species matrix `Y` between two contexts while holding `X`
  fixed changes the encoding by only `0.006`; swapping `X` changes it by
  `0.014` -- the encoder is nearly insensitive to its own inputs.
- **Decisive check**: evaluating `log_prob_from_context(0, 0, context)`
  at the *same* point under two different real contexts gives `-239.213`
  vs. `-239.162` -- a `0.02%` relative difference. The flow's density is,
  for practical purposes, not conditioning on context at all.

This directly explains both the toy-problem plateau (the network cannot
efficiently learn `3` distinct per-context constants when the signal
carrying "which context is this" is this weak) and the real-data result
(a proposal that cannot use context is fighting to fit one *average*
density across all `58` contexts' pooled draws simultaneously, which is
a much harder, higher-entropy target than any single context's true
conditional -- consistent with landing worse than even a single-context
diagonal-Gaussian baseline).

`EtaLambdaContextEncoder`
(`pyhmsc/neural/eta_lambda_joint_proposal.py:50-118`) is, by its own
docstring, "mean-pooling only; no attention, positional embeddings,
recurrence, dropout, or batch normalization" -- reused unchanged from
`FixedEffectContextEncoder`'s validated pattern. The likely proximate
cause is that stacked `swish`-activated `Dense` layers with no
normalization shrink signal toward zero multiplicatively at small input
scale (`swish(x) -> x/2` near `x=0`), and nothing in the architecture
counteracts that -- consistent with the observed near-zero-magnitude,
low-variance output. This was not caught earlier because Milestone 1a/1b's
own validation (oracle parity, disposable-gate mechanics) never exercised
training a real context encoder against real conditioning signal at
scale; it used synthetic/fixed conditioning values throughout.

## What This Does Not Yet Establish

This diagnosis identifies *where* the problem lives (the encoder's
output signal), not yet a validated fix. Plausible candidates --
untested here -- include adding layer normalization to the encoder's
`Dense` stacks, scaling up the final `global_dense` output, or a
different pooling/activation choice. Any such change would itself need
the same ordinary-fixture validation discipline this protocol has used
throughout (Milestone 1a's oracle-parity tests, Milestone 1b's mechanical
smoke tests) before being trusted, not just "loss looks better."

## Conclusion

The flat production-training loss is explained: `EtaLambdaContextEncoder`
produces a near-uninformative context signal, so the conditional MAF is
effectively fitting an unconditional (context-blind) density across all
eligible contexts pooled together -- a harder, higher-entropy target than
the true per-context conditional, and consistent with landing worse than
a trivial per-context diagonal-Gaussian baseline. This is a real,
reproducible implementation issue in the encoder, not evidence that this
milestone's overall approach (conditional MAF for independence M-H) is
unworkable. The `58`-context production checkpoint from
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_production_training_complete_2026-09-13.md`
should not be carried into Fixed Validation as-is; the encoder needs a
fix and revalidation first. This document reports the diagnosis and does
not itself select or apply a fix.
