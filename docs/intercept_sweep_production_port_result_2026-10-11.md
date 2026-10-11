# Intercept-Sweep Production Port: Result

Date: 2026-10-11

Step 4 (final step) of the approved plan
(`/Users/anisr/.claude/plans/this-is-a-repo-soft-turtle.md`) to port the
validated Intercept-Sweep Gibbs move out of this research line's eager-mode
test scripts and into the actual production `hmsc` Gibbs sampler, mirroring
`docs/lie_jump_production_port_result_2026-10-05.md`'s own confirmation
step exactly in method (real `python -m hmsc.run_gibbs_sampler` CLI path,
N=10 replicates, same 60/15/3 scale).

## What was built (prior steps, committed `29459c1`)

- **`hmsc/updaters/updateInterceptSweep.py`** (new): graph-mode port of
  the validated closed-form Eta-Beta recentering move. One real bug was
  caught by this step's own pre-registered graph-trace smoke test (not by
  the efficiency run): a one-hot-broadcast column update
  (`Eta = Eta - v * col_onehot[None, :]`) lost `Eta`'s static shape under
  AutoGraph whenever `nf==1`, tripping a `tf.while_loop` shape-invariant
  error specifically when the traced function was called with a varying
  `nf` across calls (mimicking `updateNf` shrinking/regrowing factor
  count between sweeps) -- fixed by switching to
  `tf.tensor_scatter_nd_update`, matching the precedent already used for
  `Beta`'s own row-0 update and `updateLambdaPriors.py`'s established
  idiom. All 17 new unit/integration tests pass locally and (re-verified
  independently, see below) on LUMI's own TF build.
- **`hmsc/gibbs_sampler.py`** / **`hmsc/run_gibbs_sampler.py`**: new
  `intercept_sweep_thin=0` parameter, eager
  `validate_intercept_sweep_supported_params` check (eligibility +
  `ncsel==0` + genuine all-ones intercept column), new `--interceptsweep`
  CLI flag -- threaded through exactly as Lie-Jump's own `lie_jump_thin`/
  `--liejump` were.
- **Graph-trace integration smoke test**
  (`examples/run_intercept_sweep_graph_trace_smoke_test.py`, small scale,
  20 sites/6 species/3 factors, 20+20 sweeps): baseline, `--interceptsweep
  1` alone, and `--liejump 1 --interceptsweep 1` together all ran without
  error through the real CLI, 2100 scalar output values checked per
  scenario, zero non-finite -- no tracing conflict between the two moves
  sharing the same sweep.
- Before any of the above: re-ran the full existing `hmsc/test/` suite
  (64 tests) after each change, including after the shape-invariant fix --
  no regressions.

## This step: full production-scale efficiency re-validation on LUMI

`examples/run_intercept_sweep_production_path_efficiency_test.py`. Run on
LUMI from the start (not locally), per this session's own clamshell-sleep
corruption experience with a similarly-shaped long local run earlier in
this research line, and per the plan's explicit instruction. Checked
project budget before sizing (94.3% of `project_462000131`'s allocated
CPU core-hours already used at the time of this run, ~57k core-hours
remaining) -- the prior Intercept-Sweep LUMI jobs this research line ran
cost under 9 core-hours each, so this was not a binding constraint.

Same scale as the validated eager-mode confirmation
(`docs/intercept_sweep_mcmc_efficiency_CONFIRMATION_2026-10-11.md`): 60
sites, 15 species, 3 factors, `"~ x1 + x2"` formula (genuine all-ones
intercept column), 1000-sweep burn-in, 4000 retained sweeps, N=10
replicates, through the real production CLI path -- not the hand-rolled
eager updater loop used for every prior measurement of this move.
Production's RNG seeding path remains unwired (commented out, a
pre-existing gap unchanged by this work), so each of the 20 subprocess
invocations is an independent, unseeded run -- sufficient for independent
replicates, consistent with the Lie-Jump production-path confirmation's
own documented practice.

LUMI job `22709577`, small partition, 4 cpus-per-task (8 allocated),
16G, completed in 9m44s. **The measurement run itself completed in
full and printed all results; the job's exit code was `1` only because
of a trivial, purely cosmetic bug discovered at the very last step** --
the script's own correctness-check result (a `numpy.bool_`) was passed
directly to `json.dump`, which doesn't accept it, and the artifact-write
crashed after all measurement, printing, and analysis had already
finished successfully. Fixed (`bool(ok)` cast) in the committed script.
The numbers below come directly from the completed run's captured stdout,
not from a rerun -- consistent with this project's practice of not
discarding real, already-measured results.

### Correctness: OK on all four checks

| Quantity | Base mean (MCSE) | Move mean (MCSE) | \|diff\| | Tolerance (1.96x combined SE) |
|---|---|---|---|---|
| `Beta[0,:]` | -0.0489 (0.0020) | -0.0492 (0.0009) | 0.0002 | 0.0043 |
| `Eta[:,0]` | -0.0003 (0.0158) | 0.0172 (0.0181) | 0.0175 | 0.0470 |
| `Eta[:,1]` | 0.0145 (0.0137) | -0.0083 (0.0194) | 0.0228 | 0.0467 |
| `Eta[:,2]` | 0.0223 (0.0174) | 0.0022 (0.0180) | 0.0201 | 0.0490 |

All diffs are well inside tolerance -- the move remains exact in the
production path, same as every prior measurement.

### Efficiency: a weaker, noisier reproduction than the eager-mode result

| Quantity | Mean ratio (move/baseline) | 95% CI | Decisive? | Eager-mode result for comparison |
|---|---|---|---|---|
| `Beta[0,:]` | `1.640x` | `[1.495, 1.784]` | **Yes**, excludes 1.0x | `2.840x [1.944, 3.737]` |
| `Eta[:,0]` | `1.902x` | `[0.857, 2.947]` | No | `2.740x [1.318, 4.162]` |
| `Eta[:,1]` | `4.132x` | `[0.549, 7.714]` | No | `3.127x [0.771, 5.483]` |
| `Eta[:,2]` | `5.149x` | `[0.949, 9.348]` | No | `2.565x [1.174, 3.955]` |

Per-replicate wall-clock (both branches use the real, graph-traced CLI
path, confirming Lie-Jump's own observation that this path is much faster
in absolute terms than the eager test harness): baseline `~12.1-12.5s`,
move `~15.6-15.9s` per branch, for the full 1000+4000-sweep run.

**This is only a partial reproduction of the eager-mode result, and it
should be reported as such rather than rounded up to a clean
confirmation:**

- `Beta[0,:]` -- the quantity most directly and simply tied to the move's
  mechanism -- does show a real, decisive gain (CI excludes 1.0x cleanly),
  consistent in direction with the eager-mode result, but **smaller in
  magnitude** (`1.640x` here vs `2.840x` in eager mode; the production CI
  `[1.495, 1.784]` doesn't even overlap the eager CI `[1.944, 3.737]`).
- All three `Eta[:,h]` metrics, which eager mode found decisive for 2 of
  3 factors, are **not decisive here** -- all three CIs include 1.0x.
  Per-replicate ratios are far noisier than anything seen in this
  research line so far: individual values ranging from `0.089x` to
  `19.296x` across just 10 replicates (e.g. `Eta[:,1]`'s raw ratios:
  `[1.987, 1.629, 19.296, 1.184, 4.376, 3.802, 0.396, 0.397, 0.725,
  7.524]`), versus the eager-mode run's comparatively tight spread.

## Open question: why is the production-path Eta variance so much higher?

Not resolved by this step -- flagged honestly rather than investigated
further, since the plan's scope for this step was confirmation/correction,
not a new research question. Plausible, not-yet-distinguished
explanations:

1. **Genuine between-dataset variance.** This run used a different
   simulated dataset (`SEED_SIMULATE=81800001`) than the eager-mode
   confirmation (`SEED_SIMULATE=99500001`) -- different realized spatial
   structure per factor could plausibly produce a noisier per-factor ESS
   landscape by chance, independent of any port issue. `AlphaInd` is left
   unpinned in both measurements (matching real deployment), which is
   already known throughout this research line to be a source of
   run-to-run variance.
2. **ESS/sec ratio sensitivity at much smaller absolute wall-clock.** The
   production CLI path's per-branch wall-clock (`~12-16s` for the full
   run) is roughly `5-15x` smaller than the eager harness's
   (`~65-250s` per branch, per the Lie-Jump production-port doc). If
   timer granularity or incidental process-level jitter contributes a
   roughly constant absolute noise term to the measured wall-clock, that
   noise is a much larger fraction of a `12-16s` measurement than of a
   `65-250s` one, which would inflate the ESS/sec ratio's variance
   specifically in the production-path measurement -- consistent with
   what was observed, but not confirmed here.
3. **Not a correctness or tracing problem**: all four correctness checks
   pass cleanly, and the graph-trace smoke test (including the
   shape-invariant bug fix) independently confirms the port's mechanics
   are sound. The noise is in the efficiency *measurement*, not in the
   move's execution.

## Decision

**The production port is correct** (clean correctness checks, clean smoke
tests, bug caught and fixed before this run) **and reproduces a real,
decisive efficiency gain on at least one of the four tracked quantities**
(`Beta[0,:]`, `1.640x`, CI excludes 1.0x) through the actual production
CLI path -- the move is a genuine, working, opt-in production feature
(`--interceptsweep N` / `intercept_sweep_thin=N`), not merely a research
artifact. This mirrors Lie-Jump's own production port in kind, but not in
degree: Lie-Jump reproduced 5 of 6 tracked metrics decisively with point
estimates closely matching its eager-mode result; Intercept-Sweep
reproduces only 1 of 4 decisively here, at roughly half the eager-mode
magnitude on that one metric, with the other three substantially noisier
than any prior measurement of this move.

This is not a falsification -- correctness is clean, and the one decisive
metric's gain is real -- but it is a **weaker and less complete
confirmation than Lie-Jump's own production port**, and should not be
cited as having reproduced the full `2.57x-2.84x` eager-mode gain across
all four quantities. A natural follow-up (not undertaken here, outside
this step's scope) would be a larger-N or common-random-numbers-paired
re-measurement to determine whether the Eta metrics' high variance
reflects genuine between-run noise or a systematic gap between the
eager-mode and production-path measurements.

## Explicit Non-Claims

- Does not claim the full `2.57x-2.84x` eager-mode gain is reproduced
  across all four tracked quantities through the production path -- only
  `Beta[0,:]` clears a decisive bar here, at a smaller magnitude
  (`1.640x`) than eager mode's `2.840x`.
- Does not claim the three `Eta[:,h]` metrics' gains are disconfirmed --
  their point estimates are still positive (`1.9x-5.1x`), consistent with
  (not contradicting) a real effect, but the CIs are too wide at `N=10`
  to call decisive, and this run's variance is notably higher than any
  prior measurement of this move.
- Does not resolve why the production-path Eta variance is higher than
  eager mode's -- flagged as an open question, not investigated further
  in this step.
- Does not claim this result invalidates the move's correctness or the
  graph-mode port's mechanics -- both are independently and cleanly
  confirmed (all four correctness checks pass; the graph-trace smoke test,
  including the real shape-invariant bug this step's own testing caught
  and fixed, passes against both fixed and varying `nf`).
- Does not claim combined Lie-Jump + Intercept-Sweep efficiency was
  measured -- only that running both together produces no crash or
  tracing conflict (the graph-trace smoke test's own scope).
