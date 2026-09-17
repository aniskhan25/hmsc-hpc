# Eta/Lambda Joint-Proposal v0.1 M-H Acceptance Calibration: Result -- Zero Acceptance

Date: 2026-09-17

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `milestone_1_closed_independence_mh_proposal_does_not_work_at_this_scope`

## Scope

Fixed Validation plan stage 3
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_fixed_validation_plan_2026-09-14.md`),
run at the amended `nfMin=nfMax=4` scope, using the valid production
checkpoint (job `22081149`,
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_production_training_nf4_complete_2026-09-16.md`).
Four independent non-ledger datasets (seeds `601`-`604`), each run as
its own LUMI job (`22105033`, `22105035`-`22105037`), `1000` post-burnin
M-H moves recorded per dataset using the augmented-sampler harness
against Milestone 1a's real oracle.

## Result

| Dataset seed | M-H moves | Accepted | Acceptance rate | log-accept-ratio median | p10 | p90 |
|---|---:|---:|---:|---:|---:|---:|
| `601` | `1000` | `0` | `0.0%` | `-7924.6` | `-9751.6` | `-6735.5` |
| `602` | `1000` | `0` | `0.0%` | `-11707.7` | `-14330.3` | `-9670.3` |
| `603` | `1000` | `0` | `0.0%` | `-10118.3` | `-13696.4` | `-8033.4` |
| `604` | `1000` | `0` | `0.0%` | `-7976.8` | `-10224.6` | `-6517.5` |

**Zero of `4000` total proposed moves accepted, across every one of the
`4` independently-seeded datasets.** This is not a marginal or
borderline result requiring careful interpretation: a log-accept-ratio
in the thousands-of-nats-negative range corresponds to an acceptance
probability of `exp(-8000)` or smaller -- indistinguishable from exactly
zero at any floating-point precision, let alone in `1000` real draws.

## Interpretation

The trained proposal (job `22081149`) genuinely converged during
training (loss `1005.10 -> 474.72`, a real, non-degenerate reduction),
and its checkpoint restore was independently verified (weight checksums
confirmed changed from random initialization before every calibration
run). This is not a repeat of the earlier flat-loss/untrained-proposal
bugs -- the network learned *something* real about the pooled teacher
draws. It is simply not close enough to the true conditional target,
at this scope's dimensionality, for independence Metropolis-Hastings to
ever accept.

The most likely mechanism is dimensionality itself. The joint
`(Eta, Lambda)` state at the amended `nf=4` scope is `520`-dimensional
(`100*4 + 4*30`), double the `260`-dimensional space this candidate's
architecture was originally designed and validated (Milestone 1a/1b)
against. Independence samplers are known to be exponentially sensitive
to proposal/target mismatch as dimension grows: even a small,
consistent per-dimension approximation error compounds multiplicatively
across all `520` dimensions in the acceptance ratio. A proposal that
might have given a workable acceptance rate at `nf=2` can plausibly
collapse to numerically-zero acceptance at `nf=4`, without the
per-dimension fit necessarily being much worse in isolation.

This was not visible earlier in the protocol because Milestone 1a/1b's
own validation (oracle parity, disposable-gate mechanics) never
exercised a real trained proposal against the real oracle at production
scale -- both used synthetic/small-scale fixtures. The first time this
candidate's actual acceptance behavior was measured at real scope was
this calibration stage, precisely why the preregistration required
calibrating it empirically rather than assuming a value.

## Why This Closes Milestone 1, Not Just This Calibration Step

Per the Fixed Validation Gates section, `joint_proposal_trained`'s M-H
acceptance rate must fall "in a to-be-calibrated healthy range" before
any other gate is even meaningful -- a proposal that is never accepted
cannot improve mixing over `classical_gibbs` by any amount; the
candidate's contribution to the chain is, in every single sweep,
`classical_gibbs`'s own fallback behavior. Opening the sealed
`840400M`/`840500M`/`840800M` block to run the real `27`-context
evaluation would with near certainty reproduce this same `0%`
acceptance result at a large additional compute cost, for no additional
information -- the finding here is not borderline or context-dependent,
it is uniform across `4` independent datasets. That evaluation is not
run.

## Per This Protocol's Own Stop Rules

"A fixed-validation failure keeps reserved-evaluation blocks sealed and
closes this specific redesign -- this is the first (not second) attempt
at this specific `Eta`/`Lambda`-block scope, so the 'one permitted
redesign' rule permits one further attempt within this scope if this
one fails, before the scope itself would need to pause pending a
materially different approach." This calibration failure is treated as
that fixed-validation-equivalent failure signal, given how decisive it
is and how directly it would determine the outcome of the real gate.
`840600M`/`840700M` (reserved evaluation) remain sealed. One further
redesign attempt within this `Eta`/`Lambda`-block scope is available,
per that rule, should it be pursued -- not decided or started here.
Candidates for what a redesign would need to address (not evaluated):
a substantially larger/deeper proposal architecture; a coupling-flow or
other density family with more expressive per-dimension conditioning;
or reconsidering whether the frozen scope's real `nf` (`4`, an emergent
property of classical HMSC's own adaptation at this site/species count,
not a design choice) is itself compatible with any static, `(X,Y)`-only-conditioned
independence proposal at all, versus needing a state-dependent design
(which the preregistration deliberately avoided, for different, also
real reasons -- see its "Why not HMC/leapfrog for this block" section).

## Conclusion

`neural_hmsc_eta_lambda_joint_proposal_v0_1` Milestone 1 (the amortized
independence M-H joint proposal for `Eta`/`Lambda`, as designed and
implemented) does not work at this protocol's real, amended scope
(`nf=4`, `100` sites, `30` species): the trained proposal, despite
genuine convergence during training, is accepted `0%` of the time
against the real classical target, uniformly across `4` independent
test datasets. This is closed as a negative result, not a qualified
candidate -- consistent with this branch's established discipline
throughout (flow_transport_v0_1, NIS-HMSC, and the generative-neural-hmsc
attempts before it) of reporting a clear failure as a failure rather
than continuing to tune around it.
