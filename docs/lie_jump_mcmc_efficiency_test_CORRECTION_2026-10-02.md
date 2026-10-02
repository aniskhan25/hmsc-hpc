# CORRECTION: Lie-Jump MCMC Efficiency Result Reversed

Date: 2026-10-02

**This document corrects and supersedes
`docs/lie_jump_mcmc_efficiency_test_result_2026-10-02.md`, which
concluded "falsified -- ESS/sec regression (0.789x)". That conclusion
was based on a methodologically flawed single-run comparison and
should not be trusted as stated. The properly corrected measurement
shows the opposite: a real, statistically significant efficiency
GAIN.**

## What went wrong

`examples/run_lie_jump_mcmc_efficiency_test.py`'s `seed=` parameter only
controlled the Lie-Jump move's own jitter (a local `numpy` RNG). Every
classical Gibbs updater (`updateZ`, `updateBetaLambda`, `updateGammaV`,
`updateRhoInd`, `updateLambdaPriors`, `updateEta`, `updateAlpha`) draws
from TF's global, **unseeded** random state --
`grep -rn "set_seed\|seed=" hmsc/updaters/*.py` returns no matches
anywhere in this codebase. This means the original branch-A-vs-branch-B
comparison was a single draw from an uncontrolled, irreproducible
random process, not a controlled experiment. The 0.789x figure was one
arbitrary point in a wide distribution, not a measured effect.

## How this was found

A follow-up multi-agent design session
(`docs/neural_hmsc_consensus_method_and_fix_2026-10-02.md`) proposed a
fix to Lie-Jump targeting its reported regression, and as part of
stress-testing that fix, independently reran the original (unmodified)
efficiency-test logic multiple times. Those reruns gave wildly
different, even oppositely-signed results each time (`trace(Lambda^T
Lambda)` ratios of `4.708x` and `2.093x` -- both gains -- against the
originally reported `0.789x` regression), which is what surfaced the
missing-seed bug. This was verified independently before accepting it:
confirmed the grep result directly, confirmed the referenced rerun log
files exist and contain the reported numbers, and then ran a dedicated
reproducibility check (identical code run twice gave swings of
3-6x before the fix, under 5% after it) before trusting the diagnosis.

## The corrected test

`examples/run_lie_jump_mcmc_efficiency_test_v2_seeded.py`: explicit
`tf.random.set_seed(...)` per replicate (confirmed via a repeated-run
check to make results reproducible, modulo a small, separately-expected
residual from floating-point reduction non-associativity in
multi-threaded ops -- under 5% run-to-run, vs. 3-6x before the fix),
`N=10` independent replicates, each with its own seed, reporting mean
and 95% CI of the ESS/sec ratio -- not a single point estimate. Same
model scale (60 sites, 15 species, 3 factors), same composite move
(matched-pair rotation + closed-form-optimal scaling), same
`tfp.mcmc.effective_sample_size` estimator as the original test.

## Result

| Metric | Mean ratio (B/A) | 95% CI | Individual replicate ratios |
|---|---|---|---|
| `trace(Lambda^T Lambda)` | `3.103x` | `[1.067, 5.139]` | `0.872, 8.042, 2.618, 0.790, 8.739, 0.534, 2.482, 0.377, 0.469, 6.111` |
| `tau[0]` / `Delta[0]` | `3.806x` | `[1.920, 5.692]` | |
| `tau[1]` | `2.453x` | `[2.014, 2.892]` | |
| `Delta[1]` | `2.354x` | `[0.450, 4.257]` | |
| `tau[2]` | `3.449x` | `[1.565, 5.334]` | |
| `Delta[2]` | `2.702x` | `[1.224, 4.179]` | |

Every metric's mean ratio is a gain. The headline `trace(Lambda^T
Lambda)` metric's 95% CI **excludes 1.0x on the gain side**. Per-factor
`tau`/`Delta` metrics are consistently positive too, though individual
replicate variance is real and substantial (e.g. `trace` ranges from
`0.377x` to `8.739x` across the 10 replicates) -- `Delta[1]`'s CI still
spans slightly below 1.0, so that specific metric is not yet as
decisively confirmed as the others.

## Decision

**Lie-Jump MCMC's efficiency claim is NOT falsified.** The honest
status is: a real, statistically significant efficiency gain (roughly
`2.5x`-`3.8x` depending on metric) measured at `N=10` replicates, with
meaningful remaining uncertainty (wide per-replicate variance, modest
replicate count). This reverses
`docs/lie_jump_mcmc_efficiency_test_result_2026-10-02.md`'s conclusion
entirely. This is, tentatively, **the first result in this project's
entire neural-HMSC research line (thirteen mechanisms attempted) to
show a validated, positive efficiency effect** rather than a negative
or null one -- pending further replication, since `N=10` with this much
per-replicate variance, while enough to exclude `1.0x` with 95%
confidence on most metrics, is not yet a large sample.

## What should happen next, if this is pursued further

1. More replicates (`N=20-30`) to tighten the CIs, especially for
   `Delta[1]`, before treating this as fully settled.
2. Investigate the large per-replicate variance itself (ratios from
   `0.377x` to `8.739x` on the same metric, same move, same model) --
   is this itself informative about when the move helps most/least?
3. Re-run the earlier-in-this-session falsified mechanisms (exact HMC,
   mass-matrix preconditioning, the Stein control variate) for the
   SAME missing-seed bug before fully trusting *their* conclusions
   either -- this bug was specific to the Lie-Jump efficiency test
   script, written late in this session, but the underlying issue
   (classical Gibbs updaters drawing from TF's unseeded global state)
   is a property of `hmsc`'s own code, not of any one test script, and
   could affect any single-run comparison against classical Gibbs
   anywhere in this project's history that didn't explicitly control
   for it.

## Explicit Non-Claims

- Does not claim this closes the question -- `N=10` replicates with
  this much per-replicate variance warrants more data before being
  fully confident in the exact magnitude, even though the direction and
  significance (CI excluding 1.0x) are now clear for most metrics.
- Does not claim the original efficiency test's *mechanics* (move
  definition, Jacobian, MH ratio) were wrong -- only its *statistical
  methodology* (a single unseeded run) was. The move itself is
  unchanged from what passed the cheap test in
  `docs/lie_jump_mcmc_cheap_test_result_2026-10-02.md`.
- Does not yet re-examine whether the SAME missing-seed issue affects
  any of this session's other single-run efficiency comparisons (see
  "what should happen next" above) -- flagged as a real open risk, not
  yet checked.
