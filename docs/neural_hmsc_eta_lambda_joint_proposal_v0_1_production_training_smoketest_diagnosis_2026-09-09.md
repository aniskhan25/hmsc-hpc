# Eta/Lambda Joint-Proposal v0.1 Production Training Smoke-Test Diagnosis

Date: 2026-09-09

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `production_teacher_budget_recalibrated_to_180000_sweeps_pending_lumi_go_ahead`

(Original decision at first writing, superseded below: `production_calibration_insufficient_do_not_submit_full_run`.)

## Scope

A `--n-contexts 4 --epochs 3 --min-eligible-contexts 1` local smoke test
of `examples/run_eta_lambda_joint_proposal_v0_1_production_training.py`,
using the escalation-confirmed teacher-chain budget
(`transient=15000, thin=30, samples=1000`, `4` chains) from
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_teacher_chain_escalation_result_2026-09-09.md`.
Opens the first `4` real contexts and `16` teacher-chain seeds from the
sealed `840M` production block (`840200001`-`840200004`,
`840300001`-`840300016`), matching this branch's established precedent of
legitimately opening the first few real seeds of a reserved range during a
mechanical smoke test, not a violation of seed-ledger discipline.

## Result: Eligibility Shortfall, Not Uniform

Only `1` of `4` contexts (`840200004`) cleared the `5%` eligibility bar
the escalation procedure established:

| Context | Max discrepancy | Per-chain discrepancy (sorted) | Eligible |
|---|---:|---|---|
| `840200001` | `6.68%` | `[2.89%, 2.97%, 3.79%, 6.68%]` | no |
| `840200002` | `8.21%` | `[3.01%, 3.60%, 4.31%, 8.21%]` | no |
| `840200003` | **`87.44%`** | `[27.39%, 29.78%, 30.48%, 87.44%]` | no |
| `840200004` | `4.29%` | `[2.29%, 2.38%, 2.65%, 4.29%]` | **yes** |

## Root-Cause Investigation

**Not a data pathology.** Context `840200003`'s simulated dataset was
checked directly: per-species prevalence ranges `38`-`63` out of `100`
sites (well-balanced, no near-degenerate or all-0/all-1 columns -- the
specific failure mode that caused NIS-HMSC's own teacher-generation
problems under strong covariate shift). Fixed-effect and latent-factor
ground-truth magnitudes are all unremarkable. This rules out a
simulator-side explanation.

**Two structurally different patterns, not one.** Sorting each context's
four chains and comparing the worst chain against the median of the other
three reveals two distinct regimes:

- **Contexts `840200001`, `840200002`, `840200004`** (worst-vs-median ratio
  `1.8x`-`2.3x`): three of four chains are already comfortably converged
  (`2%`-`4%`), with one chain lagging somewhat. This is ordinary,
  expected MCMC variance around a budget that is nearly, but not quite,
  sufficient -- exactly the kind of mild shortfall a modest budget
  increase or a more robust (non-max) eligibility statistic would likely
  resolve.
- **Context `840200003`** (worst-vs-median ratio `2.9x`, but against a
  median of `~30%`, not `~3%`): **all four chains** show substantial
  discrepancy, not just one. This is not "one unlucky chain pulling up an
  otherwise-fine context" -- it is a context where the whole `45000`-sweep
  budget was insufficient for every chain. Whether this reflects a
  genuinely harder random realization (e.g. unusually strong latent-factor
  coupling for this specific dataset) or a slower-mixing region the
  escalation procedure's single test dataset did not happen to sample is
  not yet established.

## Why the Single-Dataset Escalation Procedure Missed This

The escalation procedure
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_teacher_chain_escalation_result_2026-09-09.md`)
calibrated the `45000`-sweep budget against exactly *one* dataset (a
non-ledger seed), which happened to stabilize comfortably (`3.47%`
discrepancy). That single data point was never claimed to be
representative of the full `72`-context production corpus's diversity --
and this smoke test is direct evidence it was not: `3` of `4` real
production contexts, including one dramatically so, needed more.

## Recommendation

**Do not submit the full `72`-context LUMI run at the current settings.**
Doing so would very likely reproduce NIS-HMSC's own first production
attempt (`19/72` eligible, requiring a full recalibration cycle) --
exactly the mistake this diagnosis exists to catch before spending real
compute on it.

Two independent levers, not mutually exclusive:

1. **Escalate the production teacher-chain budget with real margin**,
   informed by this new evidence rather than the single-dataset
   calibration alone. The escalation procedure's own untested level 2
   (`90000` sweeps, double the current budget) is a natural next test --
   locally affordable (measured `~90s`/chain at `45000` sweeps locally
   scales to roughly `~180s`/chain at `90000`, i.e. `~12` extra minutes
   per context at `72`-context LUMI scale, a real but modest added cost
   given LUMI's demonstrated speed advantage on this workload).
2. **Reconsider whether "max across all chains" is the right eligibility
   statistic** for the mild-shortfall regime (contexts `1`/`2`/`4`'s
   one-lagging-chain pattern) -- e.g. requiring only `3` of `4` chains to
   agree, discarding the single worst. This should not be used to paper
   over context `840200003`'s pattern, where *every* chain disagreed
   substantially -- a robust statistic would still likely fail that
   context, correctly.

This document did not originally choose between these levers -- that
section is preserved above as the honest record of the diagnosis as first
written. It was followed up immediately with lever 1 (below).

## Re-Calibration: Escalating the Teacher Budget on the Same 4 Contexts

The same `4` real contexts (`840200001`-`840200004`, teacher seeds
`840300001`-`840300016` -- no new seeds opened, same seeds run longer)
were re-tested at the escalation procedure's own untested levels 2
(`90000` total sweeps: `transient=30000, thin=60`) and 3 (`180000` total
sweeps: `transient=60000, thin=120`):

| Level | Total sweeps/chain | `840200001` | `840200002` | `840200003` | `840200004` | Eligible |
|---|---:|---:|---:|---:|---:|---:|
| 1 (original) | `45000` | `6.68%` | `8.21%` | `87.44%` | `4.29%` | `1/4` |
| 2 | `90000` | `3.25%` | `4.05%` | `8.27%` | `2.77%` | `3/4` |
| 3 | `180000` | `3.12%` | `2.58%` | `3.12%` | `2.12%` | **`4/4`** |

Level 3 is decisive: every context clears the `5%` bar with tight,
mutually consistent margins (`2.1%`-`3.2%`, no outliers), and context
`840200003` -- the level-1 run's `87%` severe outlier -- fell smoothly
through `8.27%` to `3.12%` as the budget doubled twice. This is exactly
the signature of ordinary MCMC under-convergence responding to more
sweeps, not a structural pathology in that context's data or posterior
geometry (already ruled out separately above). Local wall-clock for the
level-3 run (`~20` hours across `16` chains, run unattended overnight) is
not a trustworthy compute estimate -- almost certainly inflated by the
laptop sleeping during the run -- and is not used for LUMI planning
below.

## Updated Decision

`180000` sweeps/chain (`transient=60000, thin=120, samples=1000`, `4`
chains) is adopted as the production teacher-chain budget, replacing the
single-dataset escalation procedure's level-1 result. This is now the
default in
`examples/run_eta_lambda_joint_proposal_v0_1_production_training.py`.
This resolves the eligibility shortfall directly (lever 1 from the
original diagnosis) on real evidence from `4/4` production contexts, so
lever 2 (a more robust eligibility statistic) is not needed and was not
adopted -- the `5%`-tolerance, max-across-chains criterion the escalation
procedure originally defined is kept as-is.

This re-calibration is local, non-ledger-seed-safe (same `4` contexts,
same teacher seeds, just longer chains) and does not itself authorize a
full `72`-context LUMI submission. Per this protocol's established
discipline, that submission -- real HPC allocation spend, `288` chains at
`4`x the originally-budgeted sweep count -- was reported here for the
user's explicit go-ahead before being started.

## LUMI Submission: First Attempt Cancelled, Time Budget Corrected

Job `21909569` was submitted at a `48h` time budget (derived from local
per-chain timing). Two consecutive chains completed at a steady `~763s/
chain` -- roughly `2x` the local rate, and the opposite of
`flow_transport_v0_1`'s own LUMI-faster-than-local comparison. At that
rate `288` chains need `~61h`, uncomfortably close to `48h`, and the
script only wrote its report once after every context finished --
meaning a mid-run timeout would have lost the entire run's compute with
no result at all. The job was cancelled after `2/288` chains
(`~25` minutes of compute) rather than risk that outcome.

Two fixes, both committed: (1) the production-training script now writes
its interim report after every context's MCMC completes, not just once
at the end, so a timeout preserves all contexts computed so far; (2) the
sbatch script's time budget was raised to `72h`, the `small` partition's
own ceiling, since that is the most time obtainable on a single job
(margin over the `~61h` estimate is thinner than this project's usual
practice, `~1.17x` rather than `~1.3-1.6x`, but there is no way to widen
it further within one job on this partition). Resubmitted as a fresh job
after this fix.
