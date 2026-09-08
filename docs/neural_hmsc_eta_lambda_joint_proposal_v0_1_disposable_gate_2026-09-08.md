# Eta/Lambda Joint-Proposal v0.1 Milestone 1b Disposable Gate

Date: 2026-09-08

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `disposable_gate_operational_pass`

## Scope

Operational-only smoke check per the Disposable Gate section of
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_preregistration_2026-09-07.md`,
adapted for Milestone 1b's documented architecture correction (MAF
sample/log_prob, not the RK4/CNF integration originally named -- see
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_milestone_1b_ordinary_fixtures_2026-09-08.md`).
Ran entirely locally (small classical model, non-neural-heavy compute).
Uses only non-ledger, below-one-million seeds -- **no seed from the sealed
`840M` block is opened**. Full machine-readable result:
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_disposable_gate_2026-09-08.json`,
produced by `examples/run_eta_lambda_joint_proposal_v0_1_disposable_gate.py`.

## Setup

Frozen model scope (100 sites, 30 species, one `spatial_full` random
level, 2 latent factors, probit), dataset simulated at non-ledger seed
`1`. `Beta`, `Z`, `Psi`, `Delta`, `AlphaInd` are concrete, plausible
synthetic conditioning values (non-ledger seed `2`), not drawn from a real
classical Gibbs chain -- `HmscFit`'s public API does not expose `Psi`/
`Delta` samples, and this stage only needs valid, well-shaped conditioning
values to demonstrate the pipeline runs, not statistically realistic ones
(the same pattern already used successfully in Milestone 1a's and 1b's own
ordinary-fixture tests). An untrained `EtaLambdaFlowProposal` (non-ledger
network seed `3`) provided the initial `(Eta, Lambda)` state and every
proposal for `20` Metropolis-Hastings moves against Milestone 1a's real
oracle, built from the fixed synthetic conditioning values.

## Results

- Simulator inputs: finite.
- Context encoding: finite, shape `[1, 32]`.
- Initial proposal sample: finite.
- All `20` M-H moves: finite `log_accept_ratio` and finite resulting state
  on every move.
- **No-drift-on-rejection confirmed on every one of the `18` rejected
  moves**: the state after a rejected move is exactly identical (bit-for-
  bit, via `np.array_equal`) to the state before it -- the fallback to
  "no additional move applied" (equivalent to `classical_gibbs`-only
  behavior for this block on that sweep) works correctly.
- Acceptance rate: `10%` (`2/20`). Log-accept-ratios on rejected moves
  ranged from `-188` to `-1771` -- an untrained proposal in this
  frozen scope's `~260`-dimensional joint space essentially never lands
  in the oracle's high-density region, so a low natural acceptance rate
  was expected and is exactly the regime the fallback mechanism needs to
  handle correctly. No artificial forcing was needed to exercise it (unlike
  `flow_transport_v0_1`'s disposable gate, which needed a deliberately
  degenerate step size to force its own fallback check -- here the
  untrained proposal's own poor match to a `260`-dimensional target does
  that naturally).

## Conclusion

`disposable_gate_operational_pass`. The full candidate pipeline --
simulator, context encoder, MAF flow proposal, Milestone 1a's oracle, and
the Metropolis-Hastings joint-move mechanism, including its rejection/
fallback path -- runs end-to-end and produces finite, correctly-shaped
output. Per the preregistration's stop rules, this result selects no
model, architecture, or gate threshold, and qualifies nothing. The next
authorized step is a separate decision to open the sealed `840M` block for
production training (fitting the encoder and MAF proposal via conditional
density estimation against pooled teacher `(Eta, Lambda)` draws) -- this
has not been authorized or started, and per the preregistration's own
named risk, teacher-chain length for that stage must be set by an
empirical escalation procedure, not assumed, since Milestone 0's own
diagnostic already established that classical `Eta`/`Lambda` chains mix
slowly at this scope.
