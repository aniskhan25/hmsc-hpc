# Neural-HMSC Prover-vs-Tester Tournament, Round 3: Result

Date: 2026-10-06

Decision: **no winner.** All four proposals tested this round are falsified.
This document reports the 14th-17th data points in the neural-HMSC research
line, consistent with this project's practice of recording honest negative
results rather than forcing a winner.

## Scope and verification method

Four proposals were submitted this round, each with a real (not predicted)
cheap-test result from an adversarial tester. As final synthesis judge, I did
not take the testers' reports at face value. For each proposal I read the
cited test script in full (`examples/run_intercept_sweep_gibbs_cheap_test.py`,
`examples/run_collapsed_holmes_held_probit_z_test.py`,
`examples/run_nf_schedule_cmaes_cheap_test.py`) side by side with the real
production updater(s) it claims to match
(`hmsc/updaters/updateEta.py`, `hmsc/updaters/updateBetaLambda.py`,
`hmsc/updaters/updateZ.py`, `hmsc/updaters/updateNf.py`), and independently
re-derived the exactness claim behind each proposal by hand against this
repo's actual tensor conventions, rather than trusting the write-up.

**Verification outcome: no fabrication or mocking found in any of the three
tested scripts.** All three genuinely import and call the real production
updaters for every step not under test, use the established two-subprocess
compile/sample pattern correctly, and the one patched function in each case
(`intercept_sweep_move`, `z_collapsed`, `patched_updateNf`) is a faithful,
traceable implementation of the claimed mechanism -- in the `updateNf` case
literally byte-for-byte identical to the production function body except for
parameterizing `(c0, c1)`. My own hand-derivation of proposal A's closed-form
Gaussian full conditional for the shared Eta/Beta[0,:] null direction `v`
(`P_eta`, `Q_eta`, `P_beta`, `Q_beta`, and the resulting mean/precision)
independently reproduces the tester's formulas exactly, confirming `iV` and
`iWg` are genuinely precision matrices and `Mu = Gamma @ T.T` is Beta's real
prior mean, as claimed. No corrections to any tester's reported numbers were
needed; my disagreements below are about how to weigh and interpret results
they measured correctly, not about whether those numbers are real.

## Result A: Intercept-Sweep Gibbs Move (Eta-Beta recentering) -- falsified as a mechanism claim

Script: `examples/run_intercept_sweep_gibbs_cheap_test.py`. Targets a new
block pairing (the Eta random-effect / Beta fixed-effect intercept interface)
untouched by any of the 13 prior failures, exploiting the classical spatial-
confounding / centering-parameterization degeneracy: a joint translation
`Eta_r[:,h] -> Eta_r[:,h] - v*1`, `Beta[0,:] -> Beta[0,:] + v*Lambda_r[h,:]`
leaves the linear predictor exactly invariant, so the true full conditional
of the scalar `v` is closed-form Gaussian -- an exact Gibbs draw, not an MH
move, with zero rejection risk.

25 sites / 8 species / 2 factors, 100 burn-in + 400 sweeps, N=5 seeded
replicates, AlphaInd pinned to the smoothest (config A) vs roughest (config
B) grid point. Pre-registered bars: config A (predicted real effect) ESS
ratio >= 1.3x; config B (predicted null effect, since the confounding the
mechanism targets should vanish without spatial smoothness) in [0.9, 1.1].

- Config A: median ESS ratio (move/baseline) = **3.781x**. Passes.
- Config B: median ESS ratio = **2.020x**, overlapping heavily with config
  A's own replicate range (1.37-5.39 vs 1.89-9.56). Fails the proposal's own
  null-effect prediction outright.
- Correctness: no bias detected in either regime (pooled posterior mean of
  `Beta[0,:]` matched the unmodified-Gibbs chain within 2x MCSE in both
  configs) -- the exact-Gibbs claim held up empirically as well as
  analytically.

**My independent judgment, confirming the tester's verdict:** this is a real,
exactly-correct move that produces a substantial, reproducible ESS gain --
larger, in fact, than Lie-Jump's own validated 2.5-3.8x. But the proposal did
not just claim "this helps"; it made a falsifiable, mechanism-level claim
with its own internal control (gain should track spatial-confounding
severity and vanish in the rough regime), and that control failed. Per the
proposal's own pre-registered rule, this is falsified as a *mechanism claim*,
not merely a weak result. The project's standing discipline (ILRE-v2's
"genuinely informative but still 500x off its own bar," SEC-FM's "symmetry
empirically larger than assumed") is to take self-imposed falsification
bars seriously rather than grade on a curve once a large number appears.
Severity: serious, not fatal -- the measured $P_\mathrm{eta}$ contrast
between the two configs was weak (2.06 vs 1.72, only ~20%) at this model's
actual compiled alpha grid, so the control itself may have been underpowered
rather than the mechanism being wrong. The most likely alternative
explanation, consistent with both configs showing a similar large gain, is a
generic two-block decorrelation benefit (interweaving any near-degenerate
Eta/Beta direction helps regardless of how confounded it currently is) --
a real but different, less novel, and currently unvalidated-at-scale finding
than the one claimed. This is not re-litigated or adopted as a new baseline
in this round; it is flagged as the most promising lead to come out of this
tournament for a future, sharper test (see below).

## Result B: Collapsed (Rao-Blackwellized) Holmes-Held probit Z-augmentation -- falsified, fatal

Script: `examples/run_collapsed_holmes_held_probit_z_test.py`. Targets the
Z-augmentation block (`updateZ.py`), unexplored by all 13 prior attempts.
Marginalizes `Beta_j` out of its own conjugate prior to draw `Z_j` from a
collapsed truncated-multivariate-normal conditional (Holmes & Held 2006),
then redraws `(Beta_j, Lambda_j)` via the existing unmodified conjugate step.
The exactness claim is a legitimate partially-collapsed-Gibbs (PCG)
construction: the two-step cycle implements the ancestral factorization
`pi(Z,B,L) = pi(Z) * pi(B,L|Z)` of the true per-sweep conditional target, and
holds regardless of where the previous iterate's `Beta_j`/`Lambda_j` came
from. I confirmed this reading against `updateZ.py`'s actual
`calculate_z_probit` and `updateBetaLambda.py`'s conjugate draw and found no
flaw in the exactness argument.

25 sites / 8 species / 2 factors, beta_scale=1.6 to induce class imbalance,
300 burn-in + 800 kept sweeps, 3 most-imbalanced non-degenerate species
tested. One of 5 planned replicate chains completed before time-truncation
(honestly reported by the tester as an infrastructure limitation, not
concealed).

- Collapsed sampler cost **6.17x** more wall-clock per sweep than baseline
  (an `ny x ny` matrix build/inversion plus an `ny`-length sequential
  truncated-normal Python loop per species per sweep -- exact simulation
  from a correlated truncated MVN has no closed form, so the "collapsed"
  step is itself an inner Gibbs scan, heavier than the proposal's own
  "O(ny^2-3) vs O(ny)" framing implied).
- Net ESS/sec ratios (collapsed/baseline): **0.116, 0.495, 0.144** (median
  0.144) -- a real slowdown for all three species tested, and for 2 of 3,
  raw ESS (ignoring cost) was also lower than baseline, directly
  contradicting the proposal's own prediction that gains would be largest
  for exactly these class-imbalanced columns.

**My independent judgment:** the magnitude (median ratio ~9x below the
proposal's own 1.3x bar, in the wrong direction, with directional
consistency including the one species that gained on raw ESS still netting
negative after cost) makes it very unlikely the remaining 4 chains would
flip this conclusion. Falsified, fatal. A real failure mode distinct from
all 13 prior ones (exact Rao-Blackwellization whose own overhead swamps any
mixing gain), closest in outcome-shape to failure #6 (exact-but-costly) but
arrived at via a different, genuinely novel mechanism.

## Result C: "Learned mass-matrix metric, stronger theoretical framing" -- null proposal, no test, not a candidate

This submission is explicitly not a new mechanism: it offers a theoretical
argument for why failures #5 and #6 landed where they did (an
information-theoretic ceiling on proposal-shaping relative to an
already-exact conjugate draw on the same conditional), and concludes this
closes the "learned metric" direction rather than leaving it open. No code
was written, no cheap test was run, and the agent's own conclusion is that
nothing is justified. This is correctly treated as a withdrawal, not a
survivor -- there is no mechanism here to independently verify or falsify.

## Result D: NF-Schedule CMA-ES (per-random-level adaptation-rate tuning) -- falsified, serious

Script: `examples/run_nf_schedule_cmaes_cheap_test.py`. Targets `updateNf.py`
(the trans-dimensional factor-count growth/shrinkage schedule), a genuinely
different choice-point from all 13 prior attempts (which only touched values
at fixed `nf`). Proposes CMA-ES tuning of `(c0, c1)` per random level within
the functional family `prob(it) = 1/exp(c0 + c1*it)`, claiming validity is
"preserved by construction, by the same logic that made Lie-Jump's MH step
preserve validity regardless of its CMA-ES-trained selection policy."

I confirmed `patched_updateNf` in the test script is a faithful,
parameter-exposed copy of the real `updateNf.py` body (compared line by
line -- identical move mechanics, add/prune conditions, and exact MGP-prior
draw for new columns). But the proposal's central validity analogy does not
hold at the strength claimed, and this is visible by inspection alone,
independent of any empirical run: Lie-Jump's guarantee is an exact, per-step
Metropolis-Hastings correction, valid for any finite chain length regardless
of policy. `updateNf`'s diminishing-adaptation argument (Bhattacharya-Dunson
/ Legramanti) is an *asymptotic-in-iteration-count* argument with no
accept/reject anywhere -- whatever bias exists while `prob(it)` is still
appreciable is merely argued to vanish as `it -> infinity`, and the
production sampler only ever calls `updateNf` during a *finite* burn-in
(confirmed at `hmsc/gibbs_sampler.py` line 222: `while n < sample_burnin`).
A CMA-ES objective built purely from fast-stabilization/low-churn (as
proposed, with no nf-correctness term) is structurally adversarial to the
thing that keeps this scheme trustworthy in finite time -- it can reward a
schedule that freezes `nf` quickly without ever finding the correct value, a
failure mode that cannot happen to Lie-Jump by construction but can happen
here by construction. The proposal's optional extension to tune the
deterministic prune threshold (`epsilon`, `prop`) per level falls entirely
outside even the asymptotic validity argument it leans on.

The run crashed after 5/20 planned (config, seed) cells (an honestly-reported
infrastructure bug: `nohup ... &` instead of the Bash tool's
`run_in_background`, reaped between tool calls). The partial real data
obtained corroborates the inspection-level concern rather than contradicting
it: the current production default (`c0=1, c1=0.0005`) failed to recover the
true `nf=3` in 4/4 real seeds at this scale (saturating at the `nfMax=6`
ceiling, zero prune events every time), and the one alternative schedule
tested showed no measurable differentiation from default.

**My independent judgment:** falsified, serious. The reasoning flaw in the
proposal's own validity analogy is real and sufficient on its own; the
partial empirical data (while incomplete) points the same direction and does
not rescue it. The narrower claim that `prob(it)` still formally decays to
zero for any `c0, c1 > 0` remains true, so a corrected, narrower version of
this proposal (CMA-ES objective penalized against an nf-correctness
reference, excluding epsilon/prop from the tunable set) is conceivable but
is a materially different proposal than the one submitted.

## What this round adds to the project's understanding

- **No proposal reached the "validated positive" bar this round** (clean
  pass of its own pre-registered falsification criteria, as Lie-Jump and its
  CMA-ES policy did). This brings the neural-HMSC line to 16 negative/
  falsified results against 2 validated positives (both still the Lie-Jump
  family).
- **The research line's central lesson is reinforced from a new angle.**
  Proposal B (Z-augmentation) reconfirms that an exact, valid move can still
  lose decisively to its own computational overhead (echoing failure #6, but
  more severely -- a net slowdown, not merely a capped gain). Proposal D
  surfaces a new, generalizable caution for this project: "diminishing
  adaptation" and "exact MH correction" are *not* interchangeable validity
  guarantees for the purpose of safely handing a move's tuning to a
  black-box optimizer -- only the latter is free of a reward-hacking risk by
  construction. Any future proposal in trans-dimensional/adaptive territory
  (not just `updateNf`) should be checked against this distinction before
  being escalated to a cheap test.
- **Two blocks outside Eta/Lambda were tested for the first time this round**
  (Z-augmentation, and Eta/Lambda's trans-dimensionality via `updateNf`),
  continuing the structural expansion started implicitly by proposal A's
  Eta-Beta interface target. Both were falsified, but for different,
  independently-diagnosed reasons (cost-swamped-by-overhead vs.
  adaptive-schedule/correctness tension) -- this is useful negative coverage
  of previously-unexplored territory, not a redundant re-run of prior
  failures.
- **Proposal A is the most promising unresolved lead from this round**,
  despite being falsified as submitted. The underlying move (exact Gibbs
  draw interweaving a random-effect level's constant component with the
  model's intercept) is real, unbiased, and produced a large ESS gain in
  both tested regimes -- the open question is whether that gain is
  mechanism-specific (spatial confounding, as claimed) or a generic
  two-block-decorrelation effect (as the heavily overlapping A/B ranges
  suggest). A follow-up test that varies the true spatial range in the
  data-generating process directly (rather than pinning one compiled
  alpha-grid's two extremes, which gave only a ~20% contrast in `P_eta`
  here) would be needed to resolve this before any production claim, and
  should also re-litigate against Lie-Jump's own validated numbers at full
  scale/replication since the raw magnitude looks competitive or better.

## Scripts and raw data referenced

- `examples/run_intercept_sweep_gibbs_cheap_test.py`,
  `examples/intercept_sweep_cheap_test_results.json`
- `examples/run_collapsed_holmes_held_probit_z_test.py`
- `examples/run_nf_schedule_cmaes_cheap_test.py`
- Production code cross-checked: `hmsc/updaters/updateEta.py`,
  `hmsc/updaters/updateBetaLambda.py`, `hmsc/updaters/updateZ.py`,
  `hmsc/updaters/updateNf.py`, `hmsc/gibbs_sampler.py`
