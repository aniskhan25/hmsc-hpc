# Eta/Lambda Exact-Gradient HMC v0.1 Fixed Validation: Result

Date: 2026-09-23

Protocol: `neural_hmsc_eta_lambda_hmc_v0_1`

Decision: `fixed_validation_failed_efficiency_and_narrowly_failed_sbc_coverage`

## Scope

Real `27`-context evaluation per
`docs/neural_hmsc_eta_lambda_hmc_v0_1_fixed_validation_plan_2026-09-20.md`.
Gold-standard reference generation (`fixed_validation_contexts`
`850200001`-`850200027`, `fixed_validation_gold_standard_chain_seeds`
`850700M`, `27` LUMI jobs, all completed) and HMC candidate chains
(`fixed_validation_teacher_chain_seeds` `850300M`, `27` LUMI jobs) both
opened for the first time here. The candidate run required one real
mid-flight fix: the first submission of all `27` candidate jobs failed
(`26` OOM-killed, `1` timeout) due to a genuine memory-growth bug in
the per-sweep HMC block (rebuilding the TFP kernel every sweep instead
of once) -- fixed in
`pyhmsc/neural/eta_lambda_augmented_sampler.py`, verified against the
existing test suite and a local memory-growth check, then all `27`
candidate jobs re-run successfully (`5.5`-`7h` each, within the `12h`
budget).

## Result 1: Gold-Standard Stabilization -- Only 7 of 27 Contexts

The pre-calibrated `360000`-sweep/`8`-chain budget (established on one
representative non-ledger context by the predecessor protocol's own
escalation study, reused as methodology per the seed-audit amendment)
stabilized under the `3%` relative-discrepancy tolerance for only `7`
of the `27` real contexts (`26%`). This is a real, unflagged-in-advance
limitation of that budget's generalizability: the single-context
calibration does not transfer uniformly across the real context
population at this rate. The `20` non-stabilized contexts are excluded
from parity scoring below (not silently included with unreliable
reference data); this does **not** affect the efficiency numbers,
which depend only on the candidate's own chains and the already-
established Milestone 0 baseline, not on gold-standard convergence.

## Result 2: Parity, Where Scored -- Strong

Across the `7` contexts with a stabilized gold-standard reference:

| Gate | Threshold | Median | Pass |
|---|---|---:|---|
| Posterior-summary correlation | `>=0.95` | `0.9999` | yes |
| Truth-RMSE ratio | `<=1.10` | `1.0038` | yes |
| SBC coverage | `[0.925, 0.975]` | `0.978` | **no** (over-coverage) |
| Interval overlap | `>=0.80` | `0.9681` | yes |

Three of four parity gates pass with wide margin -- the candidate's
induced `Eta @ Lambda` posterior mean is essentially indistinguishable
from the gold-standard's own (correlation `0.9999`), comparably
accurate against the simulator's ground truth (RMSE ratio within `1%`
of the gold-standard's own error), and its credible intervals overlap
the gold-standard's own intervals almost completely (`0.9681`). This
is a genuinely positive, decisive finding on its own terms: unlike
either closed independence-M-H attempt (which never produced a
scoreable posterior at all, `0%` acceptance throughout), HMC produces
a mechanically correct, well-calibrated approximation to the true
conditional posterior.

SBC coverage narrowly fails on the **upper** bound (`0.978` vs `0.975`)
-- over-coverage, not under-coverage: the candidate's `95%` intervals
are slightly *too wide* (capturing the true value more often than a
well-calibrated `95%` interval should), not overconfident or wrong in
direction. This is a real, if narrow, miss -- per this protocol's own
stop rules, it is not adjusted or excused post hoc.

## Result 3: Efficiency -- Decisive Failure

Formally, the efficiency gate is not scored (it only runs if every
parity gate passes, and SBC coverage did not). Informatively, the raw
number is unambiguous regardless:

| Quantity | Value |
|---|---:|
| Candidate median ESS/wall-clock-second | `0.00187` |
| Required threshold (`2x` Milestone 0 baseline) | `0.361` |
| Milestone 0 `classical_gibbs` baseline | `0.1806` |

The candidate falls short of the required threshold by **`~193x`**,
and -- more strikingly -- falls short of plain `classical_gibbs`'s own
baseline (no HMC move at all) by **`~97x`**. Adding the HMC move made
`Eta`/`Lambda` mixing efficiency *worse* than doing nothing, not
better, despite being mechanically correct. This is not a close or
ambiguous result.

**Why, given HMC's real, healthy acceptance rate (mean `78.6%` at the
disposable gate, `80%` at this real scale during the partition timing
probe).** Correct acceptance is necessary but not sufficient for
efficiency: this design *adds* one HMC step to every sweep on top of
the unmodified classical updaters (`updateBetaLambda`, `updateEta`,
...), which already run their own exact-conditional draws every sweep
regardless of `move_mode`. The HMC step's own per-sweep computational
cost (`~1.76`-`2x` classical-alone, measured in Task 20) is paid in
full, but a single `10`-leapfrog-step trajectory at a step size tuned
for stable acceptance apparently does not travel far enough through
`Eta`/`Lambda`'s own strongly-correlated, slow-mixing geometry (the
same geometry Milestone 0 diagnosed as the root cause of classical
Gibbs's own slow mixing) to meaningfully decorrelate successive draws
beyond what the classical updaters already achieve on their own. The
mechanism is not broken -- the *specific configuration* tested here
(short trajectory, conservative step size, HMC added alongside, not
in place of, the classical updaters) does not yield a net win at this
sweep budget.

## Per This Protocol's Own Stop Rules

"No post-hoc gate or threshold tuning once real evaluation begins" --
the `2x`-baseline efficiency threshold and every parity threshold above
were fixed in the Fixed Validation plan before this evaluation ran, and
are not adjusted here despite the SBC-coverage miss being narrow.
"Posterior parity without efficiency improvement is a documented
negative result, not a qualified feature" -- this result is stronger
than that baseline case (an outright efficiency *regression*, not
merely a missed improvement), reinforcing rather than softening the
verdict. `850400M`/`850500M` (reserved evaluation) remain sealed; per
the preregistration's stop rules, a Fixed Validation failure closes
this candidate as evaluated, not this mechanism's every possible
configuration.

## Conclusion

`neural_hmsc_eta_lambda_hmc_v0_1`, as configured and evaluated here
(`num_leapfrog_steps=10`, dual-averaging-tuned step size, one HMC step
per post-burnin sweep alongside the unmodified classical updaters),
fails Fixed Validation on efficiency (decisively, `~193x` short of
threshold and `~97x` worse than the classical-only baseline) and
narrowly on SBC coverage. This closes as a documented negative result,
consistent with this branch's established discipline. It is a
different kind of negative result than either closed independence-M-H
attempt, though: this candidate is the first in this entire protocol's
Eta/Lambda-block history to demonstrate *correct*, well-calibrated
posterior approximation (strong parity on `3` of `4` gates) -- the
failure here is specifically an efficiency one, not a correctness one.
Whether a different HMC configuration (longer trajectories, an
adaptive trajectory-length scheme such as NUTS, or replacing rather
than augmenting the classical updaters' own Eta/Lambda draws) could
close the `~193x` efficiency gap is a real, open question this result
does not resolve -- but per the preregistration's own scope, is not
decided or pursued here without a fresh authorization.

## Explicit Non-Claims

This does not claim exact-gradient HMC cannot work for this block under
any configuration -- only that this specific, preregistered
configuration does not. It does not claim the `7`-context parity
result generalizes with full statistical confidence to all `27`
contexts (only `26%` of the panel had a stabilized gold-standard
reference) -- though the margin on `3` of `4` parity gates is wide
enough that this is very unlikely to overturn the qualitative
correctness finding. It does not reopen or claim any seed from
`850400M`/`850500M`.
