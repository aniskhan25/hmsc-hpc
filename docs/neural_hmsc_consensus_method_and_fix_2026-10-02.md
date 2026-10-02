# Neural HMSC Consensus: Winning Method and Fix

Date: 2026-10-02

Status: **final synthesis of the design-tournament process; cheap first
test specified but not yet run to completion (N=2 of the required N=10-20
replicates exist, see below). No CMA-ES/policy training code has been
written. Nothing here is authorized for production implementation.**

## 0. What this document is

This closes out the round-2 tournament line (`docs/neural_hmsc_tournament_round2_winning_proposal_2026-10-01.md`,
falsified at the efficiency gate in
`docs/lie_jump_mcmc_efficiency_test_result_2026-10-02.md`) by recording:
(1) the method the project's electors agreed to pursue next, (2) the
precisely diagnosed shortcoming that pursuit ran into, (3) three competing
fixes to that shortcoming and an honest account of how judges scored them,
and (4) the winning fix, with the strongest ideas from its two competitors
grafted in and named by source. It ends with the concrete cheap test that
must be run — and partially has been — before any training loop is built.

## 1. The agreed-upon method

**Name as recorded by the 3-elector vote: "Exact Pairwise-Rotation Gibbs
(EPRG)". Name as recorded in the full written proposal that the electors
were actually scoring: "Compatibility-Gated Lie-Jump."** These two labels
refer to the same underlying design — the elector ballot used a shorthand
that was never reconciled with the title used in the full write-up before
this document was assembled. That inconsistency is reported here rather
than silently resolved, per the instruction to give an honest account of
the process; everything substantive below is unambiguous because it
quotes the full mechanism text, not just the name.

**Mechanism.** Keep Lie-Jump's proven-exact machinery completely
unchanged: the `O(nf)` rotation move (`Eta -> Eta @ Q`, `Lambda -> Q^T @
Lambda`, Jacobian `= 1`) and the positive-diagonal `GL(nf)` scaling move
(closed-form Jacobian `|det M|^(n_sites - n_species)`), each still passed
through an exact Metropolis-Hastings accept/reject every sweep. Replace
only the two parts of Lie-Jump that its own falsification postmortem
identified as state-blind:

1. the fixed "cycling factor" schedule that picks which pair of factors
   gets a move attempt each sweep, and
2. the single global closed-form-optimal scale rule (inherited by
   analogy from the exact-gradient-HMC funnel diagnosis in failure 5).

In their place, train a tiny MLP policy `pi_theta` that reads per-factor,
dimensionless summary features already computed inside every Gibbs sweep
(`log(tau_h)`, `mean(log Psi_h,:)`, `AlphaInd_h` one-hot, column-norm of
`Lambda_h,:`, `var(Eta_:,h)`) for all `nf(nf-1)/2` factor pairs, and
outputs (a) a softmax over which pair to attempt this sweep and (b) a
continuous rotation angle and scale amplitude for that pair. Training is
reward-based, not density-fitting: short pilot runs (the same
~4000-sweep, 60×15×3 scale the efficiency test used) measure ESS/sec on
`tau_h`, `Delta_h` mixing, and `AlphaInd` switch rate — the rotation/scale-
*sensitive* scalars — explicitly **not** `trace(Lambda^T Lambda)` or any
function of `Lambda^T Lambda`, since the cheap test already proved that
quantity is exactly invariant to the entire move family
(`Lambda'^T Lambda' = Lambda^T Q^T Q Lambda = Lambda^T Lambda` for any
orthogonal `Q`). Optimize with CMA-ES or REINFORCE over the categorical
pair-choice plus a reparameterized continuous head.

**Why this was judged cutting-edge.** First proposal in the project's
twelve-failure history to use reward-based (policy-gradient / blackbox)
training targeted directly at the deployment objective rather than
maximum-likelihood density fitting — the mechanism common to 8 of the 12
prior failures (1, 2, 3, 4, 7, 8, 9, 11). First to turn the cheap test's
own empirical "softness map" finding into a *training signal* for a
learned selection policy rather than a fixed hand-picked heuristic. It
never asks a network to model a density over `Eta`/`Lambda` — the thing
that exploded with dimension in failure 1 and collapsed on the
rotation/sign group in failures 2-4 — the only learned object is a
selection+amplitude policy over an `nf(nf-1)/2`-sized feature space,
wrapped by the same exact closed-form-Jacobian MH correction that let
Lie-Jump pass its own correctness test in two tournament rounds.

**Identifiability handling.** Unchanged from Lie-Jump, not reinterpreted:
both arms move strictly within the known residual-symmetry orbit, every
proposed move passes through exact MH with the closed-form Jacobian, so
the stationary distribution is provably unchanged regardless of policy
quality. The policy decides *which* member of an already-valid move
family to attempt; it does not touch the group structure and makes no
claim about the larger-than-`(Z_2)^nf` residual symmetry confirmed in
failure 12.

## 2. The diagnosed shortcoming

Lie-Jump (the mechanism this method reuses) passed its own cheap
correctness/acceptance-rate test but failed the real efficiency gate at
0.789× ESS/sec vs. plain classical Gibbs
(`docs/lie_jump_mcmc_efficiency_test_result_2026-10-02.md`), with per-sweep
overhead ruled out (1.04×). Two causes were named but neither had been
tested further:

- **(a)** the tracked scalar, `trace(Lambda^T Lambda)`, is exactly
  invariant under the rotation arm by construction, so the single
  efficiency number could not show that arm's effect at all;
- **(b)** the scaling arm's closed-form-optimal-scale rule was derived by
  analogy to exact-gradient HMC's funnel pathology (failure 5) — a
  fixed-step discretized integrator — and may not describe a problem that
  classical Gibbs's own exact conjugate draws actually have.

Compatibility-Gated Lie-Jump was written specifically to attack these two
causes (metric retargeting for (a), reward-fit-to-Gibbs's-own-dynamics
for (b)). **That is precisely the claim three independently commissioned
fixes were asked to stress-test**, and the fix that won did so by
re-running the falsified efficiency test's own harness and discovering
a problem upstream of both causes: the harness that produced the 0.789×
number, and that all three fixes still proposed to build on, has no
seeded randomness anywhere in the classical-Gibbs sweep itself.

## 3. Consensus process — honest account

**Stage 1 (method selection).** 5 independent nominations were reduced by
3 electors to a single method, recorded unanimously in the ballot as
"Exact Pairwise-Rotation Gibbs (EPRG)" but corresponding, per the full
text handed down with the vote, to Compatibility-Gated Lie-Jump as
described in Section 1 above. (See the naming-inconsistency note in
Section 1 — this is reported, not resolved, because the underlying
mechanism text is unambiguous even though the shorthand label is not
traceable to it in the record as received.)

**Stage 2 (fix selection).** Three independent fixes to Compatibility-
Gated Lie-Jump's self-identified shortcomings were written and scored by
3 judges on a 0-10 scale. **All three judges' written reasoning explicitly
and unanimously top-picked the same fix: "Seeded, Common-Random-Number,
Replicated Reward Estimation"** (a measurement fix, not a mechanism
change) — each judge independently verified its central factual claim by
grepping the repo (`updateZ.py`, `updateBetaLambda.py`,
`updateLambdaPriors.py`, `updateEta.py`, and
`examples/run_lie_jump_mcmc_efficiency_test.py` — confirmed again
directly for this document, see Section 5 — never call
`tf.random.set_seed` or pass an explicit seed to any `tf.random.*` op),
and each cited the same reproduced evidence: re-running the falsified
efficiency-test harness unmodified gave the *opposite sign* on the
headline metric across reruns (sealed: 0.789× regression; reruns: 2.175×,
4.708×, 2.093×, all gains), and the proposal's own designated reward
targets (`tau_h`, `Delta_h`) flipped sign in 5 of 6 per-factor series
across those same three reruns.

**The numeric score table, reported honestly, does not cleanly
corroborate that unanimity and should not be oversold as doing so:**

| Fix (as logged) | Score |
|---|---|
| Compatibility-Gated Lie-Jump: reward-trained pair/amplitude policy | 12 |
| Seeded, CRN, Replicated Reward Estimation (measurement fix) | 9 |
| Seeded, CRN, Replicated Reward Estimation | 9 |
| Seeded, CRN, Replicated Reward Estimation for Compatibility-Gated Lie-Jump (measurement fix, not a mechanism change) | 8.5 |
| Oracle-Ceiling Pre-Gate: greedy policy-free upper bound | 7.5 |
| Oracle-Ceiling Pre-Gate | 6.5 |
| Oracle-Ceiling Pre-Gate (greedy policy-free upper bound) | 6 |
| Compatibility-Gated Lie-Jump (reward-trained pair/amplitude policy) | 3 |

Eight rows for what should be 3 fixes × 3 judges = 9 scores, with the
same fix recorded under three slightly different title strings per row
(apparently because each judge typed the title independently and the
aggregation step matched by exact string rather than by content) —
one score is simply missing from the table as received, and the
Compatibility-Gated Lie-Jump row spans a 12-to-3 range depending on which
judge's title string it fell under, which is not a usable number on its
own. **The decision below follows the judges' unanimous *written* top-pick
statements, not this fragmented numeric tally**, because the written
reasoning is internally consistent, cites verifiable evidence, and all
three judges reached it independently; the numeric table is reported for
transparency about a real defect in how the vote was tabulated, not
because it changes the outcome.

**Why the two mechanism-level fixes lost.** Both the metric-retargeting
test (swap `trace(Lambda^T Lambda)` for `tau_h`/`Delta_h`/`AlphaInd`
using the existing fixed schedule) and the Oracle-Ceiling Pre-Gate
(greedy, policy-free upper bound on the same metrics) are well-posed,
cheap, and directly address causes (a) and (b) respectively — but both
are single-run point estimates on the exact same unseeded harness whose
single-run point estimate (0.789×) the fix-selection process had just
shown to be untrustworthy. Running either of them once more, however
cleverly targeted, inherits the identical noise floor that already
reversed Lie-Jump's sealed conclusion once. All three judges made this
same argument independently.

## 4. Winning fix, with grafted elements named by source

**Winner: Seeded, Common-Random-Number, Replicated Reward Estimation for
Compatibility-Gated Lie-Jump** (a measurement fix, not a mechanism
change) — unanimous top pick, 3/3 judges.

**Root cause, confirmed directly for this document** (not merely
inherited from the fix write-up): `grep -rn "set_seed\|seed=" hmsc/updaters/*.py`
and the same over `examples/run_lie_jump_mcmc_efficiency_test.py` return
no matches for `tf.random.set_seed` or any explicit `seed=` kwarg on a
`tf.random.*` call. Only the Lie-Jump move's own jitter uses a seeded
local `numpy` RNG. The ~9000-sweep classical-Gibbs sweep that dominates
both branches' runtime and randomness is therefore unseeded and
irreproducible run to run — exactly the defect the measurement fix names.

**The fix itself, as specified by its authors:**

1. Explicitly seed TF's global RNG per replicate (`tf.random.set_seed`),
   threading an explicit op-level seed through updaters that call
   stateful `tf.random.*` ops.
2. Use common random numbers: share the identical seeded baseline
   trajectory/seed across the plain-Gibbs control and every policy
   variant evaluated within one CMA-ES generation, so only the move's
   incremental effect differs, not confounding baseline-chain noise.
3. Replace every single-run point estimate (both the historical Lie-Jump
   efficiency gate and any future per-generation policy reward) with a
   multi-replicate estimate (N=10-20 seeded reps), reporting mean and a
   95% CI, and run a power analysis before writing any CMA-ES/policy code
   to establish how many replicates a real between-policy effect would
   need to be distinguishable at the stated 4000-sweep budget.

**Grafted from the losing fixes, named by source, rather than discarded:**

- *From Compatibility-Gated Lie-Jump's own cause-(a) diagnosis* (retained,
  not re-litigated): the reward/evaluation target stays `tau_h`,
  `Delta_h`, and `AlphaInd` switch rate, never `trace(Lambda^T Lambda)` or
  any function of it — the measurement fix does not reopen this question,
  it only insists the *measurement* of those targets be trustworthy
  before anything is trained on them.
- *From the Oracle-Ceiling Pre-Gate proposal*: its mechanism (replace the
  learned policy with a deterministic, exhaustive per-sweep argmax over
  the same closed-form MH acceptance probability, as a strict upper bound
  on anything a trained policy could discover) is retained as **the
  mandatory next step after the measurement fix passes its own gate**,
  not run in parallel with it and not run on the still-unseeded harness.
  Sequencing it this way repairs the Oracle-Ceiling proposal's own
  weakest point (it was, as submitted, itself a single uncontrolled run
  on the same unseeded harness) at zero extra mechanism cost, since it
  reuses the same seeded + CRN + replicated protocol the measurement fix
  builds.

**Resulting sequence, in order, each gated on the previous step:**

1. Run the measurement fix's cheap test (below). If the CI on
   `tau_h`/`Delta_h`/`AlphaInd` excludes 1.0× with width small relative to
   this project's usual 2-3× practical bar → proceed to step 2. If the CI
   still spans a multiple-fold range → the reward-based-training premise
   is falsified at the measurement level; stop, do not write CMA-ES code,
   report a null result (matching the shape of failure 10).
2. Re-run the Oracle-Ceiling Pre-Gate (greedy, policy-free, exhaustive
   per-sweep argmax) *using the now-seeded, CRN, replicated protocol*,
   scored on the same `tau_h`/`Delta_h`/`AlphaInd` targets. This bounds
   the best any policy could ever do. If the properly-measured oracle
   ceiling is ≤~1.0×, Compatibility-Gated Lie-Jump is killed outright —
   no amount of policy training can manufacture a gain the exhaustive
   search itself cannot find. If the ceiling is clearly >1×, it both
   licenses and sizes the CMA-ES/REINFORCE investment.
3. Only if step 2 clears a decisive bar, build the MLP policy and train
   it with CMA-ES/REINFORCE against the now-trustworthy reward, per
   Section 1's mechanism.

## 5. Cheap first test to run before any real investment

This is step 1 of the sequence above, and the one to run next — before
any CMA-ES/policy code is written.

**Protocol.** Extend
`/private/tmp/claude-501/-Users-anisr-Documents-hmsc-hpc/dc72c8f0-65ee-483c-8fd0-be4bf6b7ef2d/scratchpad/run_compat_gated_cheap_test.py`
(already implements the metric-retargeting swap — `tau_h`, `log(tau_h)`,
`Delta_h`, `AlphaInd` switch-rate/sec in place of
`trace(Lambda^T Lambda)`, same 60-site/15-species/3-factor,
1000-sweep-burn-in + 4000-sweep-branch scale as the falsified efficiency
test) to:

- call `tf.random.set_seed(seed)` once per replicate, before the shared
  burn-in and before each of the two branches;
- run branch A (plain Gibbs) and branch B (classical Gibbs + fixed,
  non-learned Lie-Jump matched-pair/closed-form-scale schedule) from the
  identical seeded trajectory (common random numbers) for each of
  N=10-20 independent seeds;
- compute the empirical mean and 95% CI of the paired ESS/sec ratio
  (B/A) for `trace(Lambda^T Lambda)` (retained only as a continuity
  check against the sealed/rerun numbers below, not as a decision
  metric), each `tau_h`, each `Delta_h`, and `AlphaInd` switch rate.

**Decision rule** (as specified by the fix's authors, adopted unchanged):
if the CI for the `tau_h`/`Delta_h` targets excludes 1.0× with width
small relative to the 2-3× effect sizes this project has used as its
practical bar elsewhere, the measurement is trustworthy and the sequence
in Section 4 proceeds. If the CI still spans multiple-fold ranges, the
reward-based-training premise is falsified at the measurement level
before any policy code is written.

**Status: partially run, not yet decisive.** Two of the required N=10-20
seeded replicates already exist (reruns at non-sealed seeds, saved at
`rep1.log` and `rep2.log` in the scratchpad directory above) and already
illustrate exactly the problem the fix targets rather than resolving it:

| metric | rep1 (wall A=58.9s/B=64.7s) | rep2 (wall A=55.5s/B=58.6s) |
|---|---|---|
| `trace(Lambda^T Lambda)` ratio | 4.708× (gain) | 2.093× (gain) |
| `tau[0]` / `Delta[0]` ratio | 0.747× (regression) | 0.886× (regression) |
| `tau[1]` ratio | 2.344× (gain) | 0.906× (flat) |
| `Delta[1]` ratio | 0.253× (regression) | 1.762× (gain) |
| `Delta[2]` ratio | 0.863× (regression) | 0.658× (regression) |
| `AlphaInd[0..2]` switch-rate/sec | all slightly lower in B (0.87-0.98×) | all slightly lower in B (0.89-0.95×) |

These two reps alone already reproduce the headline finding that
justified the fix (the `trace` ratio swings 2-5× across reruns, and the
proposal's own reward targets `tau[0]`/`Delta[0]` disagree in sign with
`Delta[1]` within the same two runs) — they are not yet the N=10-20
replicate, CI-reported, power-analyzed result the decision rule requires,
and no go/no-go call should be made from N=2. Completing this to N=10-20
with the TF seeding added is the literal next action.

## 6. Residual risks (honest, not hedged into meaninglessness)

Carried forward from the fix write-up, unresolved by this synthesis:

1. **CRN may not buy much here.** Lie-Jump's moves perturb `Eta`/`Lambda`
   directly, so branch A and B trajectories likely decorrelate within a
   few sweeps regardless of shared TF seeding, limiting the variance
   reduction CRN is supposed to provide. If so, the fix could cost real
   engineering effort (seeding stateful ops across 7 updater modules,
   possibly requiring TF deterministic-ops mode with its own overhead)
   for a disappointing reduction in noise, leaving the reward still too
   noisy to train on at this chain length — in which case the honest
   next step is longer pilot chains or a different reward proxy, not
   abandoning the measurement-first discipline.
2. **A clean measurement can still be a confident null.** Fixing the
   instrumentation does not change whether the `GL(nf)` move family has
   any real exploitable gain for an *exact*-conjugate sampler. It is
   entirely possible the correctly-measured, tight-CI verdict is a
   confident null (the shape of failure 10's Stein control variate,
   1.0014× with a tight CI) — i.e. hypothesis (b) (the funnel premise
   does not transfer from fixed-step HMC to exact-conditional Gibbs) was
   right all along, and better measurement will say so more precisely
   rather than reverse it.
3. **Compute cost may exceed any plausible payoff regardless of sign.**
   N replicates × CMA-ES population × generations, at ~55-65s per
   replicate at this toy 60×15×3 scale (certainly more at production
   LUMI scale), may cost more than any realistic ESS/sec win could ever
   recoup — a risk independent of whether the measurement itself is
   trustworthy.
4. **Factor-identity drift.** Not previously flagged: which index is
   "factor h" can drift sweep to sweep under the MGP prior's own
   relabeling dynamics and the residual symmetry already shown larger
   than `(Z_2)^nf` (failure 12). This could make the policy's per-factor
   input features non-stationary targets for the same fixed network
   weights in step 3 of the sequence — not an issue for the measurement
   fix itself, but worth checking for before attributing any future
   CMA-ES non-convergence to reward noise alone.

## 7. Decision

Proceed with step 1 of Section 4 (complete the seeded/CRN/replicated
cheap test to N=10-20 reps with a reported CI) as the immediate next
action. Do not write CMA-ES or policy code, and do not treat the
Oracle-Ceiling Pre-Gate as run, until that CI is in hand. This document
makes no claim that Compatibility-Gated Lie-Jump will ultimately succeed
— only that the question of whether it has a real chance cannot yet be
answered from the evidence collected so far, because that evidence was
produced by an unseeded harness now independently confirmed (Section 5)
to lack any `tf.random.set_seed` call anywhere in its dominant source of
randomness.
