# Eta/Lambda Joint-Proposal v0.1 Teacher-Chain Escalation Result

Date: 2026-09-09

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `teacher_chain_budget_stabilized_at_level_1`

## Scope

Determines the teacher-chain sweep budget for production training, per the
preregistration's Frozen Training Objective section: "teacher-chain length
is set by an empirical escalation procedure during the disposable gate:
extend transient/thin across multiple independently-initialized chains
until between-chain agreement ... stabilizes." Ran locally (purely
classical, non-ledger seeds -- dataset seed `1`, chain seeds
`11`-`14`, distinct from the sealed `840M` block). Full result:
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_teacher_chain_escalation_2026-09-09.json`.

Convergence assessed on the *identified* induced random effect
`Eta @ Lambda`, not raw `Eta`/`Lambda` (which are only identified up to a
rotation/sign/permutation of factors and can validly disagree across
independently-initialized chains even after perfect convergence): each
chain's posterior-mean induced effect (second half of its draws) compared
against the across-chains average via relative Frobenius-norm discrepancy,
stabilization threshold `5%`.

## Result

| Level | Sweep budget (transient/thin/samples) | Total sweeps/chain | Max relative discrepancy | Wall clock (4 chains) | Stabilized |
|---|---|---:|---:|---:|---|
| 0 | `5000/10/1000` (Milestone 0's own budget) | `15000` | `14.46%` | `167.5s` | no |
| 1 | `15000/30/1000` | `45000` | `3.47%` | `395.5s` | **yes** |

Escalation stopped at level 1 -- levels 2 (`90000` sweeps) and 3
(`180000` sweeps) were never run, since the stabilization criterion was
already met. Per-chain discrepancies at level 1 were consistent across all
four chains (`2.5%`-`3.5%`), not a lucky single-chain outlier.

## Chosen Production Teacher-Chain Setting

`transient=15000, thin=30, samples=1000` (`45000` total sweeps/chain,
`4` chains) -- three times Milestone 0's own diagnostic budget, and
comfortably affordable (`~6.6` minutes wall-clock for `4` chains on a
single dataset locally).

## Conclusion

The mixing problem Milestone 0 diagnosed, while real and severe at its own
`15000`-sweep budget (max discrepancy `14.5%`, and R-hat `2.7`-`3.9` on raw
`Eta`/`Lambda`), resolves with a comparatively modest budget increase once
convergence is assessed on the correct (identified) quantity. This is
good news for the whole milestone's practicality: generating a real
production teacher corpus at this setting is affordable, not a large new
compute commitment. Per the preregistration's stop rules, this
establishes a training-corpus parameter only -- it does not train,
evaluate, or qualify any neural candidate, and does not open any seed
from the sealed `840M` block. The next step is production training
itself, opening that block at this confirmed setting.
