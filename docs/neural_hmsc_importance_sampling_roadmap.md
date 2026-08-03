# Amortized Neural Importance Sampling for HMSC (NIS-HMSC) — Proposal Roadmap

> **Status (2026-08-01): Milestone 1 preregistered; implementation not yet
> authorized.** This is a candidate alternative/companion to the active
> `feature/neural-transport-hmsc` pivot (Milestones 78-82 of
> `docs/neural_hmsc_implementation_roadmap.md`). Milestone 1 (fixed-effects-
> only SNIS) is preregistered in
> `docs/neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md`,
> sha256 `fc324403dbd493b0f60e3617eaeec45b660569633f5a3bc2e5163385caedd875`,
> with its seed audit in
> `docs/neural_hmsc_importance_sampling_v0_1_seed_audit_2026-08-01.json.md`,
> sha256 `2b3e34ecdc5a1c5f00aecf306457662b3d0a11a13b15ae33e7addf39e8b42b6a`. No
> implementation, simulator execution, or seed has been opened. Milestones 2-4
> below remain unauthorized proposals pending an M1 result. It is written up
> as a separate document, per project convention, rather than appended to the
> main roadmap, because it proposes a materially different correctness
> mechanism and should be judged on its own merits rather than folded into the
> transport pivot's frozen scope.

## Why a new document instead of a fourth attempt inside the old one

Two branches (`feature/neural-hmsc`, `feature/generative-neural-hmsc`) closed
without qualifying a neural replacement for HMSC/MCMC. The root causes, per
`docs/neural_hmsc_branch_closure_audit_2026-07-27.md` and
`docs/generative_neural_hmsc_branch_closure_audit_2026-08-01.md`, were:

1. Parameterizing a posterior directly over raw, rotationally
   non-identifiable `Eta`/`Lambda` coordinates (generative iid v1) — the model
   collapsed rather than learned latent structure.
2. Trying to fix a structurally wrong representation with post-hoc calibration
   (Milestone 12) instead of changing the representation.
3. Reaching for numerically fragile, exotic representations (O(2)-orbit +
   Student-t + IWAE, generative iid v2) that never produced a finite gradient.
4. No mechanism to *certify*, from the output itself, whether a given result
   was trustworthy — qualification relied on ex-post benchmark comparison
   against frozen gates, decided long after the architecture was fixed.

The current pivot (neural-transport-hmsc) already fixes causes 1 and 2: the
network only warm-starts and reparameterizes an exact, Metropolis-corrected
sampler, so it cannot define a wrong posterior — the chain's own correction
step catches it. This proposal targets the same class of fix through a
different, complementary mechanism (importance sampling rather than a
corrected Markov chain), because it additionally addresses causes 3 and 4:

- **Cause 3 (fragility):** use a deliberately simple, well-tested proposal
  architecture (a masked autoregressive flow), not an exotic manifold or
  IWAE-refined representation.
- **Cause 4 (no in-band certificate):** importance sampling produces its own
  ungameable diagnostic — effective sample size (ESS) ratio and Pareto-`k̂` —
  computed directly from the importance weights. Low ESS or high Pareto-`k̂`
  is a hard, automatic signal that the proposal is untrustworthy for this
  dataset, not something a router or selector can quietly launder into "chose
  baseline, looked fine."

## Research Question

Can a neural proposal distribution, trained once on a simulated HMSC-shaped
corpus and targeting only rotation/sign-identifiable HMSC summaries, produce
importance-weighted posterior samples whose accuracy is certified in-band by
ESS and Pareto-`k̂` diagnostics — rather than assumed from held-out benchmark
scores alone — at a lower likelihood-evaluation cost than running exact MCMC
to the same effective sample size?

```text
(Y, X, traits, phylogeny, study design, random levels)
    -> neural proposal (flow), trained once across simulated corpus
    -> proposal draws + importance weights vs. exact HMSC log-density
    -> ESS / Pareto-k gate
       -> pass: weighted samples for Beta, EtaLambda^T, Omega
       -> fail: explicit MCMC fallback (never silently returned as-is)
```

## Relationship to Neural-Transport HMSC

This is not a request to run a third parallel neural effort. Recommended
sequencing: let neural-transport-hmsc's Milestones 79-80 (implementation)
proceed as already authorized. Treat this document as a preregistered-but-
unauthorized alternative, to be picked up only if:

- neural-transport's Milestone 81 disposable qualification fails its stop
  rule ("posterior parity without efficiency improvement is a documented
  negative result, not a qualified feature"), or
- there is appetite to pilot both cheaply in parallel, since this proposal
  reuses nearly all existing infrastructure (`pyhmsc/neural/simulator.py`,
  `pyhmsc/neural/benchmark.py`, the exact-MCMC comparator, the simulated
  corpora already generated for prior milestones).

## Non-Goals

- Do not target raw `Eta`/`Lambda` coordinates as a posterior parameterization.
- Do not add any post-hoc calibration head. If the ESS/Pareto-`k̂` gate fails,
  the only permitted fallback is exact MCMC, not a calibration correction.
- Do not claim joint-posterior equivalence beyond the identifiable functionals
  in scope (`Beta`, `Eta @ Lambda`, `Omega = Lambda @ Lambda.T`).
- Do not open trait, phylogeny, or spatial scope before Milestones 1-3 clear on
  fixed-effect and iid-association targets.
- Do not attempt a second proposal architecture without a documented negative
  result from the first (one-redesign stop rule, carried over from the main
  roadmap's Active Stop Rules).

## Success Criteria (frozen gates)

- **M1 gate (fixed effects only):** ESS ratio (ESS / N) ≥ `0.10` at the target
  draw count; Pareto-`k̂` ≤ `0.7`; posterior-mean correlation with exact MCMC
  ≥ `0.95`; likelihood-evaluation speedup ≥ `5x` for equal ESS.
- **M2 gate (adds iid latent association `Omega`):** same ESS/Pareto-`k̂` bar;
  `Omega` RMSE vs. MCMC within `1.10x` of MCMC's own Monte Carlo standard
  error; sign-convention agreement ≥ `0.95` against MCMC-derived `Omega`.
- **M3 gate (real data, frozen from M1/M2, no retuning permitted):** same bars
  on Whittaker and Big Spatial, the same two datasets used throughout prior
  neural-HMSC validation.
- **M4 go/no-go:** proceed to traits/spatial scope only if M1-M3 pass on the
  first attempt. Otherwise, one permitted redesign; a second failure closes
  the family, matching the main roadmap's Active Stop Rules.

These thresholds must be frozen in a preregistration before any training run,
per this project's established discipline, and may not be weakened after
observing outcomes.

## Milestones

**M0: Design lock.**
Status: **complete**. Target functionals, exact log-density oracle, proposal
architecture, and gates for M1 are hash-frozen in
`docs/neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md`. No
training has occurred; no seed has been opened.

**M1: Fixed-effects-only proposal + self-normalized importance sampling
(SNIS) on simulated data.**
Deliverable: weighted samples, an ESS/Pareto-`k̂` report, and a comparison
table against both exact MCMC and the already-qualified
`neural_hmsc_v0_1` fixed-effect surrogate — specifically checking whether SNIS
correction repairs v0.1's known interval-overlap problem (measured at `0.1648`
against a target of `≥0.80`).

Status: **disposable gate passed (2026-08-02); production training not
authorized.** Built on non-ledger fixtures below one million, matching the
"Ordinary-Fixture Requirements Before Any Seed Opens" pattern established by
the neural-transport preregistration:

- `pyhmsc/neural/fixed_effect_probit_oracle.py` — the frozen exact log-target
  oracle. Validated by two independent parity checks in
  `tests/test_neural_hmsc_importance_sampling_oracle_parity.py`: a closed-form
  check against `scipy.stats`, and an empirical check against the actual
  native Gibbs sampler's (`hmsc/gibbs_sampler.py`) posterior via exact 2D
  grid integration — not merely a self-consistency check.
- `pyhmsc/neural/importance_sampling.py` — the frozen DeepSets encoder,
  conditional masked-autoregressive-flow proposal, and SNIS/ESS/Pareto-`k̂`
  diagnostics. Validated in
  `tests/test_neural_hmsc_importance_sampling_flow.py`: encoder permutation
  invariance/equivariance, finite samples/log-densities at the declared
  shape, and — critically — that the ESS/Pareto-`k̂` gate actually
  distinguishes a matched proposal from a badly mismatched one rather than
  always passing.

Then, under a separate authorization, the disposable gate opened the sealed
`810M` block and ran for real: `examples/run_nis_hmsc_v0_1_disposable_gate.py`
generated the 9-cell disposable corpus, ran native-Gibbs teacher chains on
each cell, took one training step of the flow against pooled teacher draws,
and roundtripped a checkpoint. Result:
`docs/neural_hmsc_importance_sampling_v0_1_disposable_gate_2026-08-02.md`,
decision `disposable_gate_operational_pass` — all finite, no model or
threshold selected, per the gate's own operational-only scope. This also
fixed, for the first time, concrete `covariate_mean`/`covariate_scale`/
`intercept_mean` values for the "moderate" covariate-shift tier and every
prevalence tier, which the preregistration named as knobs but had not
enumerated (see that report for the exact values).

Production training (`811M`) was then attempted locally and hit a real bug:
the first training-loop implementation re-ran the DeepSets encoder once per
teacher draw (thousands of redundant identical forward passes per context)
and was killed by the OS OOM killer on a 12-context batch. Fixed in
`pyhmsc/neural/importance_sampling.py` by adding
`FixedEffectFlowProposal.encode_context`/`log_prob_from_context`, which
encode each context once per training step and reuse that context across a
bounded subsample of its pooled teacher draws — proven numerically identical
to the original (unbatched) path in
`tests/test_neural_hmsc_importance_sampling_flow.py::test_log_prob_from_context_matches_log_prob_but_avoids_reencoding`.
A small local smoke run (3 contexts, 3 epochs, `--min-eligible-contexts 1`)
confirmed the fix is memory-safe and mechanically correct: 2/3 contexts
eligible, loss decreasing monotonically, clean exit.

The full 72-context, 200-epoch run is real compute and belongs on LUMI, not
a laptop — `examples/run_nis_hmsc_v0_1_production_training.py` now takes
`--n-contexts`/`--epochs`/`--min-eligible-contexts` overrides so local runs
stay at smoke scale while LUMI gets the full frozen defaults, submitted via
`docs/lumi_nis_hmsc_v0_1_production_training_sbatch.sh`.

Run for real on LUMI (job `20575991`, 2026-08-02, `dev-g`, 1 GPU, `00:43:42`
elapsed): the job completed cleanly but only 19 of the required 60+ contexts
were eligible — every `moderate`/`strong` covariate-shift cell failed its
R-hat/ESS bar on all 8 contexts, while `none`-shift cells passed almost
completely. Training correctly closed before ever fitting the flow (no
checkpoint exists from this run). Full breakdown and diagnosis (a likely
Albert-Chib slow-mixing effect under strong covariate separation, not a
representation/architecture problem):
`docs/neural_hmsc_importance_sampling_v0_1_production_training_811m_2026-08-02.md`.
A fix (longer/heavier teacher MCMC for the harder cells, and/or revising the
`moderate`/`strong` covariate-shift values) has not been chosen or run.

**Fixed and complete (2026-08-03).** Recalibrated teacher MCMC
(`transient=40000, thin=80`, escalated empirically on the single worst
context from job `20575991` until it cleared the eligibility bar) plus two
infrastructure fixes found along the way — an OOM from re-encoding context
once per teacher draw instead of once per context, and a GPU-vs-CPU
8.5x slowdown for this small sequential sampler — got production training to
complete for real on LUMI (job `20596865`, `small` CPU partition,
`02:12:12` elapsed): **72 of 72 contexts eligible**, full 200-epoch training
completed with loss decreasing `419.65` -> `185.55`, checkpoint hash-verified
on disk. Full record:
`docs/neural_hmsc_importance_sampling_v0_1_production_training_complete_2026-08-03.md`.
This is a trained checkpoint only — it has not yet passed (or been scored
against) the fixed-validation ESS/Pareto-`k̂`/posterior-parity/efficiency
gates.

Fixed Validation is implemented: `examples/run_nis_hmsc_v0_1_fixed_validation.py`
plus `docs/lumi_nis_hmsc_v0_1_fixed_validation_sbatch.sh`, scoring all eight
gates (ESS ratio, Pareto-`k̂`, posterior-mean correlation, truth RMSE ratio,
SBC coverage, interval overlap, held-out Brier/log-loss, efficiency) against
`native_gibbs` on 27 fresh contexts. Two more preregistration gaps were
filled transparently, same pattern as before: "held-out" is scored on these
27 contexts themselves (never seen during training), not a within-context
site split; "interval overlap" uses the Jaccard intersection/union formula.
Fixing a real bug found first: `FixedEffectFlowProposal.sample()`'s base
distribution never received an explicit `sample_shape`, so repeated
"independent" draws under one context were numerically identical (caught by
a sanity check before this script was built on it, not in anything already
run — production training never called `.sample()`). Local mechanics
smoke-tested end-to-end against a throwaway checkpoint (correctly failed
every gate, as expected for an undertrained flow).

**Run for real on LUMI (job `20659060`, 2026-08-04, `small` CPU partition,
`00:48:49` elapsed): every single Fixed Validation Gate failed.**
`native_gibbs` was valid on 27/27 fresh contexts (the reference is
trustworthy); ESS ratio was `0.0005` (effectively 1 effective sample out of
2000) and Pareto `k̂` was `1.265`, meaning the importance weights collapsed —
the checkpoint's proposal is far enough from the true posterior that SNIS
cannot correct it at this draw budget. Median interval overlap with
`native_gibbs` was `0.0`. Point estimates retained partial signal
(correlation `0.848`, truth-RMSE ratio `1.213`) but every calibration and
proper-score gate failed outright (SBC coverage `0.010` against a
`[0.925, 0.975]` target; Brier/log-loss ratios `1.325`/`1.634`). Full record
and diagnosis:
`docs/neural_hmsc_importance_sampling_v0_1_fixed_validation_terminal_result_2026-08-04.md`.

**Milestone 1 is closed on this checkpoint.** Per the preregistration's stop
rules, a fixed-validation failure keeps the reserved-evaluation (`813M`)
block sealed; no seed from it has been or should be opened. No post-hoc
calibration, gate tuning, or threshold tuning against this checkpoint is
permitted. Any further attempt requires a new preregistration and fresh
seeds, matching the "one permitted redesign" discipline used throughout this
project's other closed milestones.

**Direct answer to "is NIS-HMSC comparable to python-hmsc": no.** This
checkpoint fails every parity gate, most severely on uncertainty (near-zero
effective sample size, zero interval overlap) rather than point estimates.
Python MCMC (`native_gibbs`) remains the only qualified reference for this
scope, exactly as for every other neural attempt on this project.

**M2: Add iid latent factors via sequential Monte Carlo (SMC).**
Anneal from the flow proposal to the exact posterior over a temperature
ladder, targeting `Omega` rather than raw `Lambda`. This is the direct
identifiability fix for what collapsed generative iid v1.

**M3: Real-data validation.**
Whittaker and Big Spatial, gates frozen from M1/M2, no retuning permitted.

**M4: Go/no-go review.**
Written before M1 starts, per project convention, deciding whether to extend
scope (traits, spatial) or close the family.

## Risks

- **Weight degeneracy at higher dimension.** The classic importance-sampling
  failure mode as site/species count grows. Mitigated by reusing the existing
  variable-shape bounds (12-48 sites, 2-10 species) and by moving to SMC/
  annealing (M2) rather than relying on one-shot SNIS once latent factors are
  added.
- **Oracle mismatch.** If the "exact" log-density oracle diverges even
  slightly from the Gibbs sampler's true target, every importance weight is
  wrong in a way that will not show up as an obvious crash — it will look like
  a plausible but biased posterior. This is why the M0 parity test is
  mandatory, not advisory.
- **Fast but still wrong.** It remains possible that the flow proposal is too
  far from the true posterior for weights to ever concentrate, everywhere in
  the scoped domain — i.e., a repeat of generative iid v1's "fast but wrong"
  outcome. The explicit purpose of the ESS/Pareto-`k̂` gate is to catch this
  honestly, in-band, rather than only via downstream benchmark disagreement
  discovered after the fact.

## Status

PROPOSAL. Requires its own preregistration and seed-audit ceremony, on its own
branch, before any code is written — the same discipline applied to every
prior attempt recorded in `docs/neural_hmsc_implementation_roadmap.md`.
