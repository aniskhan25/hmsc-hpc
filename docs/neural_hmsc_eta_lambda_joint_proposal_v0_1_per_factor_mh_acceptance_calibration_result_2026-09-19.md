# Eta/Lambda Joint-Proposal v0.1 Per-Factor Block Redesign: M-H Acceptance Calibration Result -- Zero Acceptance

Date: 2026-09-19

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `per_factor_redesign_closed_second_failure_no_further_redesign_permitted`

## Scope

Stage 3 of the per-factor block redesign
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_block_redesign_preregistration_2026-09-17.md`):
recalibrate M-H acceptance at the new `130`-dimensional per-factor
block size, using the production checkpoint from job `22156964`
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_per_factor_production_training_complete_2026-09-18.md`).
Same `4` non-ledger datasets (seeds `601`-`604`) as Milestone 1's own
calibration, each run as its own LUMI job (`22163321`-`22163324`,
`~2.5-2.8h` each, `12h` budget), `500` post-burnin sweeps recorded per
dataset via the `move_mode="per_factor"` augmented-sampler harness
(`pyhmsc/neural/eta_lambda_augmented_sampler.py`), `N_FACTORS=4`
sequential per-factor moves logged per sweep (`2000` total per-factor
moves per dataset, `8000` across all `4` datasets).

## Result

| Dataset seed | Total per-factor moves | Accepted | Acceptance rate | log-accept-ratio median | p10 | p90 |
|---|---:|---:|---:|---:|---:|---:|
| `601` | `2000` | `0` | `0.0%` | `-1621.5` | `-3100.4` | `-329.4` |
| `602` | `2000` | `0` | `0.0%` | `-2652.0` | `-6289.0` | `-216.6` |
| `603` | `2000` | `0` | `0.0%` | `-1707.7` | `-3426.9` | `-275.1` |
| `604` | `2000` | `0` | `0.0%` | `-1454.0` | `-3407.9` | `-235.4` |

**Zero of `8000` total per-factor moves accepted**, across every one of
the `4` independently-seeded datasets, and -- checked explicitly, not
just pooled -- **zero acceptance in every one of the `16`
(dataset, factor) cells individually** (`4` datasets `x` `4` factors),
median log-accept-ratio per cell ranging from `-437.1` (dataset `604`,
factor `1`, the single best cell observed) to `-5652.6` (dataset `602`,
factor `0`, the worst). Even the best individual cell's median
corresponds to an acceptance probability of `~1.5e-190` -- as
indistinguishable from exactly zero, in any real draw count, as the
worst cell. No factor, in any dataset, shows any real acceptance
signal.

## Interpretation

The per-factor redesign's checkpoint (job `22156964`) also genuinely
converged during training (loss `4586.23 -> 102.24`, a real, `97.8%`
reduction), and its restore was independently verified before every
calibration run (`mades[0]` checksum confirmed changed). This is, for
the second time in this protocol, a proposal that learned something
real about the pooled teacher draws but is still not remotely close
enough to the true per-factor conditional target for independence
Metropolis-Hastings to ever accept, at this scope.

The per-factor design's log-accept-ratios are **less extreme** than the
joint design's own (medians here: `-1454` to `-2652`, at `130`
dimensions per move; the joint design's medians:
`-7924.6` to `-11707.7`, at `520` dimensions per move --
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_mh_acceptance_calibration_result_2026-09-17.md`).
This is the direction the dimensionality-driven-collapse diagnosis
predicts (a `4x`-smaller proposed block should have a less catastrophic
per-dimension-error compounding effect), and is recorded here as a real,
consistent data point -- **not** as evidence the redesign is "close to
working." `exp(-437)` and `exp(-11707)` are equally indistinguishable
from zero acceptance probability at any floating-point precision or any
practically affordable draw count; the improvement is real but several
orders of magnitude short of mattering. Cutting the block size further
(per-species or per-site moves) would extrapolate this same trend, but
at a cost of `30x`-`100x` more sequential moves per sweep for a proposal
family that has now failed decisively twice at two different block
sizes -- not a direction this finding recommends pursuing without a
materially different mechanism (see Conclusion).

## Per This Protocol's Own Stop Rules

Per the block-redesign preregistration's own authorization boundary,
this was "the one permitted redesign attempt" following Milestone 1's
`0%`-acceptance closure
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_mh_acceptance_calibration_result_2026-09-17.md`).
That closure document's own stop-rules section was explicit about the
consequence of a second failure at this scope: "this would be the
second failure at this specific scope, and no further redesign is
permitted within it." This calibration result is that second failure,
as decisive and uniform as the first. Per that rule, no further
redesign is permitted within the `Eta`/`Lambda`-block independence-M-H
scope. `840600M`/`840700M` (reserved evaluation) remain sealed, and no
seed from that block was opened by either redesign attempt.

## Conclusion

`neural_hmsc_eta_lambda_joint_proposal_v0_1`'s `Eta`/`Lambda`-block
independence-Metropolis-Hastings approach -- across two structurally
different attempts, a `520`-dimensional joint proposal and a `130`
-dimensional per-factor sequential proposal, both trained to genuine
convergence on the same real `58`-context corpus -- does not work at
this protocol's real, amended scope (`nf=4`, `100` sites, `30`
species). This closes Direction 3 (the "surgical targeting of HMSC's
actual slow block" family,
`docs/neural_hmsc_candidate_directions_2026-09-07.md`) in its
independence-M-H form entirely, not just this one redesign. Consistent
with this branch's established discipline (flow_transport_v0_1,
NIS-HMSC, the generative-neural-hmsc attempts, and now both attempts
within this protocol) of reporting a clear, repeated failure as a
failure rather than continuing to redesign around it indefinitely.

This is the third feature-branch-level negative result in this
project's neural-HMSC line, and the second consecutive failure within
this specific protocol. Per the concern already raised when Milestone 1
first closed -- that a repeated failure pattern is itself evidence
worth weighing before committing to further redesign attempts in
*any* direction, not just this one -- the recommended next step is not
a third attempt at any variant of this same block-conditioning
mechanism, but an explicit decision with the user on whether to pursue a
materially different mechanism from the candidate-directions document
(state-dependent proposals, e.g. HMC/leapfrog, deliberately avoided by
this protocol's own preregistration for other real reasons; or a
non-M-H correction mechanism entirely, e.g. importance reweighting
instead of accept/reject) or to step back from the neural-HMSC
acceleration effort at this specific target (`Eta`/`Lambda` mixing) and
reassess where else, if anywhere, this branch's remaining candidate
directions are worth the same level of real, expensive empirical
testing this one just received.
