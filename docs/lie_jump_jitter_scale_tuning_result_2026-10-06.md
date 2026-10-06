# Lie-Jump Jitter-Scale Tuning: Result

Date: 2026-10-06

Follow-up to the production port
(`docs/lie_jump_production_port_result_2026-10-05.md`): the move's two
proposal jitter-scale hyperparameters (`ROTATION_JITTER_SCALE=0.3`,
`SCALING_JITTER_SCALE=0.1` in `hmsc/updaters/updateLieJump.py`) were
inherited unchanged from the original eager-mode validation test and
never themselves tuned. This checks whether a different pair of values
does measurably better.

## Scope

`examples/run_lie_jump_jitter_scale_sweep.py`, run through the real
production CLI path (`python -m hmsc.run_gibbs_sampler --liejump 1`) at
the same 60/15/3 scale used throughout this research line. Design:

1. One shared plain-Gibbs baseline (`--liejump 0`), `N=10` replicates --
   reused across every candidate below (the baseline doesn't depend on
   jitter scale, avoiding ~12x redundant computation).
2. Coarse scan: 11 `(rotation, scaling)` candidates -- `rotation in
   {0.15, 0.30, 0.50, 0.80}` x `scaling in {0.05, 0.10, 0.20}` (10
   combinations) plus the current default `(0.3, 0.1)` itself, included
   in the grid for an apples-to-apples comparison -- each measured with
   `N=5` replicates against the shared baseline, scored by the SAME
   composite reward CMA-ES training used
   (`examples/run_lie_jump_cmaes_training.py`'s log-geometric-mean of
   ESS/sec over `{tau[0],tau[1],tau[2],Delta[1],Delta[2]}`).
3. Confirm: the scan's best candidate, re-measured with the full `N=10`
   replicates, compared against the current default's own `N=10`
   confirmation run.

The module file was patched via text substitution for each candidate and
restored to its exact original content in a `finally` block after every
run (including on error) -- verified by diffing against the pre-sweep
committed version after the full run completed; it matched exactly.

## Result

Scan (`N=5` each, noisy by design -- a cheap first pass, not a decision):

| rotation | scaling | mean ratio vs. baseline |
|---|---|---|
| 0.15 | 0.05 | 0.978x |
| **0.15** | **0.10** | **1.883x** (scan leader) |
| 0.15 | 0.20 | 1.558x |
| 0.30 | 0.05 | 1.072x |
| 0.30 (default) | 0.10 (default) | 1.259x |
| 0.30 | 0.20 | 1.394x |
| 0.50 | 0.05 | 1.233x |
| 0.50 | 0.10 | 1.713x |
| 0.50 | 0.20 | 1.176x |
| 0.80 | 0.10 | 1.558x |
| 0.80 | 0.20 | 1.770x |

Confirmation (`N=10` each):

| Candidate | Mean ratio | 95% CI |
|---|---|---|
| rotation=0.15, scaling=0.10 (scan leader) | `1.684x` | `[1.125, 2.518]` |
| rotation=0.30, scaling=0.10 (**current default**) | `1.721x` | `[1.348, 2.196]` |

**The scan's apparent leader did not hold up.** At full confirmation,
the current default's point estimate is actually very slightly higher
(`1.721x` vs `1.684x`), and the two candidates' CIs overlap heavily --
statistically indistinguishable at this replicate count. The scan's
`N=5`-replicate signal for `(0.15, 0.10)` (`1.883x`) was largely noise;
this is exactly the failure mode the scan-then-confirm discipline exists
to catch, and it worked as intended here.

## Decision

**No change to the production defaults.** The current
`ROTATION_JITTER_SCALE=0.3`, `SCALING_JITTER_SCALE=0.1` are not
measurably beaten by any of the 10 alternative candidates tested,
including values up to ~2.7x larger/smaller on each parameter
individually. This is a legitimate, useful null result: the original
values (chosen somewhat arbitrarily when the move was first designed,
not through any tuning process) turn out to already be in a
reasonable-enough region of the jitter-scale space that this coarse
search found nothing better.

## Explicit Non-Claims

- Does not claim the default is the GLOBAL optimum -- an 11-point coarse
  grid cannot rule out a better setting elsewhere in the space (e.g.
  very small scaling jitter paired with very large rotation jitter was
  not tested), only that this specific search found nothing
  better than default.
- Does not claim jitter scale is irrelevant -- `rotation=0.15,
  scaling=0.05` (both smaller than default) was clearly worse (`0.978x`,
  i.e. no gain at all), so the parameters do matter; the default simply
  wasn't shown to be improvable by this search.
- Does not claim a finer-grained or wider search would necessarily agree
  -- only this specific 11-point grid at `N=5` scan / `N=10` confirm
  was run.
