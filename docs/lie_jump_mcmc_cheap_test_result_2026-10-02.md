# Lie-Jump MCMC: Cheap First Test Result

Date: 2026-10-02

Proposal: round-2 tournament winner,
`docs/neural_hmsc_tournament_round2_winning_proposal_2026-10-01.md`.

Decision: **not falsified** -- the first proposal in two tournament
rounds (12 prior results) to clear its own cheap-test bar. Proceeding
to the online-adaptive calibration loop (still no network) would be
justified; an efficiency (ESS/sec vs. plain Gibbs) measurement remains
the necessary next gate, not yet run.

## Scope

Ran the proposal's own specified test via
`examples/run_lie_jump_mcmc_cheap_test.py`: a real classical-Gibbs
burn-in (`60` sites, `15` species, `3` factors, `1000` sweeps, same
unmodified updaters and non-invasive calling pattern as the
ZV-functional/SEC-FM tests), then for each move category, `500`
sweeps of [classical sweep + one proposed Lie-Jump move], measuring
acceptance rate and jump size.

**Step 0 (blocking, verified before the main run):** the scaling
move's closed-form Jacobian `|det M|^(n_sites-n_species)` was checked
against a brute-force finite-difference Jacobian on two small synthetic
cases (`n_sites>n_species` and `n_sites<n_species`) -- exact match in
both -- and checked for float64 overflow at realistic (`60x15`) and
large (`300x30`) scales at the proposal widths used -- no overflow risk
as long as arithmetic stays in log-space, which the implementation does
throughout.

## A real flaw found in the proposal's own test design, fixed before trusting results

The proposal specified measuring the rotation arm's jump size in
`Lambda@Lambda^T`. This is **mathematically guaranteed to be exactly
zero** for any accepted rotation move: `Lambda'^T Lambda' = (Q^T
Lambda)^T (Q^T Lambda) = Lambda^T Q Q^T Lambda = Lambda^T Lambda` for
*any* orthogonal `Q`, since `Q Q^T = I` always. This is the literal
invariance property motivating the whole method -- not a bug in this
implementation, a flaw in the original test's specification. Confirmed
directly: `assoc_matrix_jump = 0.000000` in every rotation category,
every run. Added a supplementary **raw-state jump** metric (squared
change in `Eta`/`Lambda` themselves, which rotation does change even
though the identified association matrix doesn't) to get a meaningful
rotation-arm diagnostic.

A second methodological fix: the proposal's informal decision rule
("acceptance rate... with materially larger jumps") doesn't specify how
to combine the two when they trade off (a wider proposal accepts less
often but jumps further when it does). Used **expected squared jump
distance** (`ESJD = acceptance_rate * mean_jump`, the standard MCMC
tuning/efficiency proxy, Pasarica & Gelman) as the single comparison
metric instead -- re-verified via a repeated smoke test before the full
run, since the first smoke test's naive ratio-based logic gave a
misleading read.

## Result

**Rotation arm** (`angle_sigma=0.3`):

| Category | Acceptance | Raw-state jump |
|---|---|---|
| Structurally-matched pair | 0.522 | 6.56 |
| Random pair | 0.420 | 4.64 |
| Haar-uniform (all factors) | 0.030 | 21.98 |

Exactly the pattern the "softness map" theory predicts: pairs with
similar `tau`/`AlphaInd` (matched) tolerate rotation far better than
random pairs, and mixing *every* factor at once (Haar) is accepted
rarely, since it almost certainly includes some badly-mismatched pair.

**Scaling arm** (new in this revision):

| Category | Acceptance | Mean jump | ESJD |
|---|---|---|---|
| Optimal (closed-form) | 0.844 | 127.95 | **107.99** |
| Naive (centered at 0) | 0.662 | 45.21 | 29.93 |
| Wide (uninformed) | 0.054 | 793.05 | 42.82 |

ESJD ratio, optimal vs. naive: **3.61x**. Optimal vs. wide: **2.52x**.
Both clear the proposal's own stated bar ("target 2-3x... with
materially larger jumps").

## Decision

**Not falsified.** Per the proposal's own decision rule, this justifies
proceeding to the online-adaptive calibration loop (still entirely
closed-form, no network) as the next step, should this line of work
continue.

**Explicitly not yet established:** whether this translates into any
real ESS/wall-clock-second gain over plain classical Gibbs. This
project's own history is the direct warning here -- exact-gradient HMC
(result #5 in this line) passed an equivalent or harder correctness bar
(posterior correlation `0.9999` against real MCMC) and still lost by
`193x` on efficiency. Passing this acceptance/jump-size test is
necessary, not sufficient; a dedicated ESS/sec-vs-plain-Gibbs comparison
(mirroring the methodology already used for the HMC and preconditioning
results) is the next real gate, not yet run.

## Explicit Non-Claims

- Does not establish any wall-clock or ESS/sec efficiency claim.
- Does not test the composite (rotation + scaling combined) move the
  proposal also specifies -- deferred, since the individual-arm result
  already determines whether proceeding is justified at all.
- Does not revisit or reopen any sealed seed-ledger block -- all seeds
  used here are non-ledger (`99200001`+).
