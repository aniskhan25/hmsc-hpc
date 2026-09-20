# Eta/Lambda Exact-Gradient HMC v0.1 Fixed Validation: Execution Plan

Date: 2026-09-20

Protocol: `neural_hmsc_eta_lambda_hmc_v0_1`

Decision: `fixed_validation_execution_plan_before_opening_850200m_block`

## Scope

Concretizes stage 3 of the preregistration
(`docs/neural_hmsc_eta_lambda_hmc_v0_1_preregistration_2026-09-19.md`)
into an executable plan, reusing the predecessor protocol's Fixed
Validation Gates verbatim where defined
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_preregistration_2026-09-07.md`'s
"Fixed Validation Gates" section) and resolving the one gate that
protocol explicitly left undefined (the efficiency-gate multiple), now
that real per-sweep cost is measured. Follows this branch's standing
discipline: methodology and budget fixed before opening any real seed.

## Gate Definitions (Reused, With One Now Resolved)

Scored on `Eta`/`Lambda` only, against the gold-standard reference,
identical thresholds to the predecessor protocol (`>=0.95` correlation,
etc. -- see below) since neither the model scope nor these branch-wide
conventions have changed:

- No non-finite proposal, log-density, or HMC transition value.
- Gold-standard reference control validity.
- Candidate's HMC acceptance rate in the calibrated healthy range
  (disposable gate found mean `78.6%` across `32` chains, min `35%` --
  see
  `docs/neural_hmsc_eta_lambda_hmc_v0_1_disposable_gate_result_2026-09-20.md`;
  the healthy range for this stage is therefore taken as `[0.30, 0.95]`,
  wide enough to cover the disposable gate's own observed spread with
  margin on both sides, not invented before seeing real numbers).
- `Eta`/`Lambda` posterior-summary correlation `>=0.95`, truth-RMSE
  ratio `<=1.10`, SBC coverage `[0.925, 0.975]`, interval overlap
  `>=0.80` vs. the gold-standard reference -- the same thresholds this
  branch has used throughout every prior protocol.
- **Efficiency gate, resolved here** (the predecessor left this
  unspecified pending "realistic per-move computational cost," which
  is now measured, not assumed): median candidate bulk-ESS-per-wall-
  clock-second for `Eta`/`Lambda` (`min(Eta, Lambda)` ESS per dataset,
  matching how Milestone 0's own baseline is reported) must exceed
  `classical_gibbs`'s own rate by **at least 2x**. Reasoning: real local
  timing at this exact frozen scope found classical+HMC costs `~1.76x`
  classical-only per sweep (`0.125s` vs `0.2196s`/sweep, `100` sites/
  `30` species/`nf=4`); breaking even on ESS/second alone would already
  require the HMC move to improve `Eta`/`Lambda` mixing per sweep by
  `>=1.76x`. A `2x` bar on the *rate* (not just breaking even) is a
  deliberately real, non-trivial margin beyond that per-sweep-cost
  floor, giving room for measurement noise while still requiring
  genuine, not marginal, improvement. There is no trained/untrained
  pairing for this candidate (no training at all), so the predecessor's
  second efficiency clause ("trained must beat untrained") does not
  apply.

## Milestone 0 Baseline (Reused, Computed Here Explicitly)

`docs/neural_hmsc_targeted_block_v0_1_diagnostic_rerun_2026-09-07.json`
(`8` datasets, `4` chains, `15000` sweeps/chain: `5000` transient + `1000`
recorded x `10` thin) reports `min_ess_per_dataset` for `Eta`/`Lambda`
and `wall_clock_seconds` per dataset, but no pre-computed ESS/second
rate. Computed directly from those two fields (`min(Eta,Lambda)`
ESS `/ wall_clock_seconds`, per dataset, then median across the `8`):

| Dataset | Eta ESS/s | Lambda ESS/s | min ESS/s |
|---:|---:|---:|---:|
| 1 | 0.1245 | 0.1179 | 0.1179 |
| 2 | 0.5782 | 0.4623 | 0.4623 |
| 3 | 0.8670 | 0.6708 | 0.6708 |
| 4 | 0.2852 | 0.2433 | 0.2433 |
| 5 | 0.2691 | 0.2597 | 0.2597 |
| 6 | 0.3516 | 0.0906 | 0.0906 |
| 7 | 0.0835 | 0.0752 | 0.0752 |
| 8 | 0.0961 | 0.1001 | 0.0961 |

**Median baseline: `0.1806` combined ESS/wall-clock-second.** The
efficiency gate therefore requires the HMC candidate's median to reach
**`>=0.361` combined ESS/wall-clock-second**.

## Methodology

1. **Gold-standard reference generation**: `HmscModel.sample()` (native
   compiled path, `init="python-native"`), NOT the augmented-sampler
   harness -- matching
   `examples/run_eta_lambda_joint_proposal_v0_1_gold_standard_escalation.py`'s
   own established pattern exactly (faster, battle-tested production
   path; the harness exists specifically to support the *candidate's*
   added move, not needed for a classical-only reference). `360000`
   sweeps/chain (`120000` transient + `1000` samples x `240` thin),
   `8` chains, the budget the predecessor's own escalation study
   calibrated at this exact frozen model scope (reused as *methodology*
   only -- see
   `docs/neural_hmsc_eta_lambda_hmc_v0_1_seed_audit_amendment_2026-09-20.json.md`,
   which corrects an earlier, mistaken claim that the escalation run's
   own chains could be reused as data).
   Convergence check: the predecessor's own actually-implemented metric
   (relative discrepancy of the induced `Eta @ Lambda` effect's
   posterior mean vs. the across-chain mean, tolerance `0.03`) --
   **not** the preregistration's literal "split R-hat/ESS" wording,
   which was never actually implemented anywhere on this branch (a
   real, already-flagged gap, carried forward for continuity rather
   than silently reinterpreted). As a genuine strengthening beyond
   precedent, standard (non-split) R-hat/ESS is *additionally* computed
   and reported per context via `pyhmsc.posterior._rhat_array`/
   `_ess_array` (already-existing, directly importable functions) --
   closing part of that gap rather than repeating it uncommented.
2. **Candidate chains**: the augmented-sampler harness,
   `move_mode="hmc"`, `8` chains/context (matching the predecessor's
   own doubled-from-4 convention for this specific slow-mixing block),
   using the disposable gate's configuration
   (`num_leapfrog_steps=10`, `hmc_initial_step_size=0.01`,
   `hmc_adaptation_fraction=0.8`) as the starting point -- not assumed
   to be final; if real-scale acceptance drifts outside the healthy
   range, this is recalibrated and documented, not silently kept.
   Sweep budget: matches Milestone 0's own `15000` sweeps/chain
   (`5000` transient + `1000` samples x `10` thin) for a direct,
   like-for-like efficiency comparison against the reused baseline
   above (same budget, same model scope, only the sampler differs).
3. **Parity scoring**: posterior-summary correlation and truth-RMSE
   ratio implemented fresh (both are a few lines of `numpy`, not worth
   importing a differently-scoped private helper for); interval overlap
   reuses `pyhmsc.neural.importance_sampling.interval_overlap` (public,
   generic, directly applicable); SBC coverage implemented fresh (no
   existing implementation on this branch matches this candidate's
   semantics -- confirmed by search, not assumed absent).
4. **Efficiency scoring**: `pyhmsc.posterior._ess_array` on each
   context's candidate chains, `min(Eta, Lambda)` per context, divided
   by that context's wall-clock seconds, median across the `27`
   contexts -- identical computation to the Milestone-0-baseline table
   above, for direct comparability.

## Compute Budget

`27` contexts, each needing: `1` gold-standard generation (`8` chains x
`360000` sweeps) + `1` candidate run (`8` chains x `15000` sweeps,
classical+HMC). At real measured per-sweep cost (`100`-site/`30`-species/
`nf=4`): gold-standard `~360000 * 0.125s ~= 12.5h` per chain if run
sequentially -- run as independent parallel LUMI jobs (one per
context, or finer-grained per-chain if needed), matching this branch's
established parallelization pattern, not run sequentially. Candidate:
`~15000 * 0.2196s ~= 55min`/chain. GPU (`small-g`) is reconsidered here
specifically because of this scale -- to be decided from a real
per-sweep GPU-vs-CPU timing comparison before submission, not assumed
faster without measurement (this branch's standing discipline).

## Staged Execution Plan

1. Write and locally smoke-test (non-ledger seeds, tiny scale) the
   gold-standard generation script, the candidate run script, and the
   scoring script.
2. Measure real per-sweep GPU-vs-CPU cost at this frozen scope; decide
   partition (`small` vs `small-g`) from that measurement.
3. Open `850200M`/`850300M`/`850700M` and run the real `27`-context
   evaluation.
4. Score every gate and write up the result honestly, including if it
   is a negative result (per this branch's stop rules).

## Stop Rules (Restated, Unchanged in Kind)

No seed from `850200M`/`850300M`/`850700M` opens before step 1-2 above
are complete. No post-hoc gate or threshold tuning once real evaluation
begins -- the efficiency-gate multiple (`2x`) and every parity
threshold above are fixed by this document, not by later results. A
Fixed Validation failure closes this candidate as a documented negative
result; `850400M`/`850500M` (reserved evaluation) stay sealed.
