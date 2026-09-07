# Flow-Transport v0.1 Milestone 1 Fixed Validation: Terminal Failure

Date: 2026-09-07

Protocol: `neural_hmsc_flow_transport_v0_1`

Decision: `fixed_validation_fail`

## Scope

Scores the Fixed Validation Gates section of
`docs/neural_hmsc_flow_transport_v0_1_preregistration_2026-08-04.md` against
the production checkpoint (LUMI job 21746648, see
`docs/neural_hmsc_flow_transport_v0_1_production_training_complete_2026-09-05.md`).
Opens the sealed `822M` fixed-validation seed block. LUMI job 21777548,
`2026-09-06T23:42:22`-`2026-09-07T03:02:16`, elapsed `03:19:54` -- well
inside the 14h budget and faster than even the ~6.7h point estimate.
Post-run validation passed every structural check (protocol, stage,
full-scale, `n_contexts=27`, HMC settings, native-Gibbs settings, decision
recorded).

Three candidates ran on 27 fresh contexts: `native_gibbs` (reference and
control-validity check), `identity_hmc` (untransformed HMC control), and
`flow_transport_hmc` (the promotion candidate). `warm_start_only` was not
run -- no Fixed Validation gate names it, per the preregistration's own
Frozen Candidate table.

## Gate-by-Gate Result

| Gate | Threshold | Observed | Result |
|---|---|---|---|
| No non-finite value | -- | all 27 contexts finite | **pass** |
| `native_gibbs` control validity | max split R-hat `<=1.05`, min bulk ESS `>=200` | max R-hat `1.018`, min ESS `352.2` (worst case across 27 contexts) | **pass** |
| `flow_transport_hmc` acceptance | `[0.50, 0.95]` | mean `0.843` across contexts (per-context range `0.823`-`0.873`) | **pass** |
| `Beta` posterior-mean correlation vs `native_gibbs` | `>=0.95` | `0.808` | **fail** |
| Truth RMSE ratio vs `native_gibbs` | `<=1.10` | `0.541` (flow RMSE `0.442` vs native RMSE `0.816`) | **pass** |
| 95% SBC coverage | `[0.925, 0.975]` | `0.883` | **fail** |
| Median 95% interval overlap vs `native_gibbs` | `>=0.80` | `0.631` | **fail** |
| Brier ratio vs `native_gibbs` | `<=1.05` | `0.780` | **pass** |
| Log-loss ratio vs `native_gibbs` | `<=1.05` | `0.771` | **pass** |
| Efficiency (scored only if every gate above passes) | median time-to-target-ESS `<=0.75`x native; median ESS/second `>=1.10`x `identity_hmc` | not scored (parity failed first) | **not scored** |

Five of eight parity gates passed; three failed (`mean_correlation_min`,
`sbc_coverage_in_range`, `interval_overlap_min`). Per the preregistration,
all eight must pass before the efficiency gate is even evaluated -- it
was not.

## What the Numbers Say, Beyond Pass/Fail

**The core mechanism worked as designed.** Every draw was finite, the
Metropolis acceptance rate landed comfortably inside a healthy range
(`0.82`-`0.87` per context), and `native_gibbs` itself was a valid reference
on every context (worst-case R-hat `1.018`, nowhere close to the `1.05`
bar). This is the structural promise the redesign was preregistered on: HMC's
own accept/reject step cannot silently produce an invalid posterior the way
NIS-HMSC's importance-sampling correction could and did. That promise held.

**Point estimates were good -- better than the reference, even.** Truth
RMSE ratio `0.541` means `flow_transport_hmc`'s posterior mean was *closer*
to the simulated ground truth than `native_gibbs`'s own mean was, and Brier
(`0.780`) and log-loss (`0.771`) ratios both beat `native_gibbs` outright on
held-out predictive scoring. Whatever the transport learned, it captured
real, useful signal about where the posterior mass sits on average.

**But the joint/uncertainty structure did not transfer.** Posterior-mean
correlation with `native_gibbs` (`0.808`) fell well short of the `0.95` bar,
SBC coverage (`0.883`) sits below the `[0.925, 0.975]` target range
(undercoverage -- the credible intervals are too narrow, or miscentered, more
often than they should be), and median interval overlap with `native_gibbs`
(`0.631`) is far below the `0.80` bar. The candidate agrees with the
reference on central tendency but not on shape.

**Efficiency, had it been scored, would have failed by orders of
magnitude.** The two efficiency quantities were still computed (just not
gated, since parity failed first): median time-to-target-ESS ratio vs
`native_gibbs` is `122.8` (need `<=0.75` -- i.e. `flow_transport_hmc` is
roughly *123x slower* per unit ESS than plain Gibbs, not `4x faster` as
required), and median ESS/second vs `identity_hmc` is `0.00286` (need
`>=1.10` -- roughly *350x slower* than doing nothing at all). Per-context
bulk ESS makes the mechanism visible directly: `identity_hmc`'s median
min-bulk-ESS across contexts was `51.6` (range `14.7`-`124.8`);
`flow_transport_hmc`'s was `29.1` (range `15.0`-`51.7`) -- the learned
transport made HMC mix *worse* than sampling directly in untransformed
`Beta` space, not better. A poorly-matched change of variables can distort
local curvature in a way that actively fights a fixed leapfrog step size,
and that appears to be exactly what happened here.

## Comparison to NIS-HMSC's Terminal Failure

This is a materially different failure shape from
`neural_hmsc_importance_sampling_v0_1`'s (see
`docs/neural_hmsc_importance_sampling_v0_1_fixed_validation_terminal_result_2026-08-04.md`),
not a repeat of it:

| Gate | NIS-HMSC (M1) | flow_transport_hmc (this result) |
|---|---:|---:|
| Posterior-mean correlation (`>=0.95`) | `0.848` | `0.808` |
| Truth RMSE ratio (`<=1.10`) | `1.213` (worse than reference) | `0.541` (better than reference) |
| SBC coverage (`[0.925,0.975]`) | `0.010` (near-total collapse) | `0.883` (undercoverage, not collapse) |
| Median interval overlap (`>=0.80`) | `0.0` (no overlap at all) | `0.631` (partial overlap) |
| Brier ratio (`<=1.05`) | `1.325` | `0.780` |
| Log-loss ratio (`<=1.05`) | `1.634` | `0.771` |

NIS-HMSC's self-normalized importance weights collapsed outright (ESS ratio
`0.0005`, Pareto `k̂` `1.265`) -- ​the whole posterior-parity picture was a
near-total failure across the board. `flow_transport_hmc` did not collapse:
every finiteness and correctness-mechanism check passed, and point
estimates were genuinely competitive with the classical reference. What
failed here is specifically the transport's fidelity to the *joint*
posterior shape, and -- decisively -- its value as an HMC accelerant, which
is the entire premise of the "transport" over doing nothing at all.

## Conclusion and Stop Rule

`fixed_validation_fail`. Per this project's stop rules: *"A fixed-validation
failure keeps reserved and real-data blocks sealed and closes this combined
redesign -- per this project's 'one permitted redesign' discipline, a second
failure of the fixed-effect-only scope would pause the family pending a new
branch and a materially different approach, not a further architecture
sweep within this protocol."* The `823M` reserved-evaluation block remains
sealed and unopened. No further tuning, gate adjustment, or architecture
sweep is authorized within `neural_hmsc_flow_transport_v0_1`.

This closes the second and, per the family's own discipline, final attempt
at the fixed-effect-only-scope redesign following NIS-HMSC's terminal
failure. Any further work on a neural HMSC alternative for this scope would
require a new preregistered protocol, not a continuation of this one.
