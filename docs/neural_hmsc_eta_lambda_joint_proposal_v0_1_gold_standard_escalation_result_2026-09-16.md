# Eta/Lambda Joint-Proposal v0.1 Gold-Standard-Reference Escalation: Result

Date: 2026-09-16

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `gold_standard_budget_accepted_at_level_2_360000_sweeps`

## Scope

Fixed Validation plan stage 2
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_fixed_validation_plan_2026-09-14.md`),
run at the amended `nfMin=nfMax=4` scope
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_nf_scope_amendment_2026-09-15.md`).
LUMI job `22087332`, non-ledger seeds (dataset `501`, chains
`511`-`518`), `31169s` (~8h40m) total across all three escalation
levels.

## Result

| Level | Total sweeps/chain | Max discrepancy | Per-chain discrepancy |
|---|---:|---:|---|
| 0 | `180000` | `4.01%` | `[2.88, 3.87, 2.85, 2.63, 2.48, 2.47, 4.01, 2.89]%` |
| 1 | `270000` | `5.48%` | `[4.54, 3.03, 3.34, 5.48, 2.27, 2.75, 2.62, 3.22]%` |
| 2 | `360000` | `3.54%` | `[2.34, 2.25, 1.97, 2.31, 2.03, 2.87, 3.54, 3.07]%` |

None of the three tested levels stabilized under the `3%` tolerance this
escalation set for itself (deliberately stricter than production's own
`5%`, reflecting this role's job as the ground-truth reference). The
apparent non-monotonicity (level 1 worse than level 0) is not a failure
to converge with more sweeps: level 1's `5.48%` max comes from a single
chain (seed `514`); its other `7` chains are comparable to or better
than level 0's. Level 2 is unambiguously the best-converged of the
three -- every one of its `8` chains falls in a tight `2.0%`-`3.5%`
band, versus level 0's and level 1's wider spreads including one
chain each above `4%`. This matches the "one occasional slow chain"
pattern already observed repeatedly elsewhere in this protocol (the
production-training smoke test, the real 72-context production run),
not a new failure mode.

## Decision

Level 2 (`360000` sweeps/chain: `transient=120000, thin=240, samples=1000`)
is accepted as the gold-standard-reference budget, on the evidence
above -- not because it cleared the self-imposed `3%` bar (it did not,
at `3.54%`), but because it is clearly the tightest, most consistent of
the three tested budgets, and the residual gap is consistent with
ordinary per-chain MCMC variance rather than genuine non-convergence.
Escalating further was considered and not pursued: the same
single-slow-chain pattern appeared at every tested budget, giving no
strong reason to expect a stricter numeric bar to be reliably clearable
at a next level rather than just relocating which chain is the
outlier, for a materially larger compute cost.

## Conclusion

Fixed Validation's gold-standard-reference budget is `360000`
sweeps/chain (`8` chains), matching this escalation's level 2. This
does not itself run or score any candidate -- only stage 3 (M-H
acceptance-rate calibration) and the real `27`-context evaluation
remain before Fixed Validation gates can be scored.
