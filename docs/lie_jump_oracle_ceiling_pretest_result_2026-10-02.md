# Oracle-Ceiling Pre-Gate: Is There Headroom for a Learned Lie-Jump Policy?

Date: 2026-10-02/03

Step: 2 of the sequence specified in
`docs/neural_hmsc_consensus_method_and_fix_2026-10-02.md` Section 4, for
the "Compatibility-Gated Lie-Jump" idea (a learned pair/amplitude
selection policy, trained via CMA-ES/REINFORCE, to replace Lie-Jump's
fixed matched-pair/cycling-factor schedule). Step 1
(`docs/lie_jump_mcmc_efficiency_test_CORRECTION_2026-10-02.md`) already
confirmed the fixed schedule itself gives a real `2.5x`-`3.8x` efficiency
gain over plain Gibbs. This step asks: is there *more* on the table that
a learned policy could capture?

## Scope

`examples/run_lie_jump_oracle_ceiling_pretest.py`. Three branches share
one seeded burn-in per replicate (`60` sites, `15` species, `3` factors,
`1000`-sweep burn-in, `4000` retained sweeps, `N=10` replicates):

- **A**: plain classical Gibbs.
- **B**: classical Gibbs + the existing, already-measured fixed-schedule
  Lie-Jump move (heuristic matched-pair rotation + cycling-factor
  scaling).
- **C**: classical Gibbs + an **oracle** move -- same two closed-form
  moves, but instead of the heuristic/cycling selection, exhaustively
  evaluates the exact MH acceptance probability for every candidate
  (all `3` factor pairs for rotation, all `3` factors for scaling, under
  one shared per-sweep jitter so the comparison isolates candidate
  choice, not jitter luck) and greedily applies the best one. This is a
  strict per-sweep upper bound on what any trained selection policy over
  the same move family could achieve -- B's own choice is always one of
  the candidates C considers.

Reported: `C/A` (is there any ceiling above plain Gibbs at all) and `C/B`
(how much headroom above what the existing fixed schedule already
achieves), for `trace(Lambda^T Lambda)`, `tau[0..2]`, `Delta[0..2]`
(`tau[h]=Delta[0]` is not independent of `Delta[0]`; `Delta[1]`, `Delta[2]`
are the genuinely distinct additional quantities).

**Explicit caveat, carried from the script's own docstring**: the
oracle's greedy, acceptance-probability-dependent selection is a
stronger form of state-dependence than B's heuristic rule, and its exact
measure-preservation is not separately proven here (a rigorous treatment
would need a Multiple-Try-Metropolis-style importance correction for the
selection step). This test bounds best-case ESS/sec achievable by a
selection policy, per the consensus document's own framing as a pre-gate
diagnostic -- it is not a claim that branch C's chain exactly targets the
posterior.

## Operational saga: four attempts, three real bugs found along the way

This result required four attempts because of a genuinely new
methodological lesson, not a repeat of the earlier unseeded-RNG bug
(that was already fixed in this script from the start):

1. **Attempt 1**: corrupted by the Mac genuinely going to sleep
   overnight. Confirmed via `pmset -g log`: repeated real `Sleep`/
   `DarkWake` cycles between `03:24` and `08:28`, exactly matching two
   replicates that showed impossible multi-hour branch timings (one
   branch took `4.4` hours; another replicate showed two different
   branches each taking over an hour). Non-invasive stack sampling
   (`sample <pid> 3`, not a kill) during the anomaly confirmed the
   process was NOT deadlocked -- it was genuinely executing, just with
   huge, unaccounted gaps from `time.time()`-based wall-clock
   measurement spanning real system sleep.
2. **Attempt 2**: relaunched wrapped in `caffeinate -s`. Still
   corrupted, for a subtler reason: `caffeinate -s` ("prevent system
   sleep") only has effect while on **AC power**, per its own man page.
   `pmset -g batt` showed the machine was on **battery** (`44%`,
   discharging) -- so `-s` silently did nothing, and the Mac kept
   cycling through `~15`-`17` minute "Power Nap"/"Sleep Service"
   dark-sleep intervals throughout the run.
3. **Attempt 3**: relaunched with `-i -d -m` (idle/display/disk-sleep
   prevention), which DO work on battery. `pmset -g assertions`
   confirmed these assertions were genuinely held (`PreventUserIdleSystemSleep=1`
   for over an hour) -- yet the Mac STILL entered a real `Sleep` state
   (`pmset -g log` showed a `~21`-minute gap), because macOS's
   periodic Power Nap maintenance-sleep cycling is a separate mechanism
   that ordinary idle-prevention assertions do not block; only full
   `PreventSystemSleep` does, which (per point 2) requires AC power.
   Three clean replicates were salvaged from this attempt before it was
   stopped, but `N=3` was too few to report.
4. **Attempt 4**: user plugged in the charger. Confirmed via
   `pmset -g batt` ("Now drawing from 'AC Power'") before relaunch with
   `caffeinate -s`, now actually effective. Completed cleanly: all `10`
   replicates x `3` branches landed in a consistent `~62`-`73` second
   range (notably faster than the battery-power runs too, plausibly CPU
   throttling being lifted on AC), confirmed via `pmset -g log` showing
   no new `Sleep` entries during the run's window.

**Generalizable lesson for this project**: any wall-clock-based
efficiency measurement launched as a long, detached background process
on this machine is at risk of silent corruption from system sleep --
`time.time()` includes suspended time, with no exception or signal.
`caffeinate -i -d -m` is NOT sufficient on battery power (Power Nap
defeats it); only `caffeinate -s` on confirmed AC power reliably
prevents this. Before launching any future long background wall-clock
measurement: check `pmset -g batt` first, and if not on AC power, either
get on AC power or budget for discarding/flagging any replicate whose
branch timings look like order-of-magnitude outliers relative to that
replicate's own other branches. The two already-reported results this
session that used this pattern (`run_lie_jump_mcmc_efficiency_test_v2_seeded.py`,
`run_eta_lambda_zv_control_functional_test_v2_seeded.py`) were both run
during active daytime/evening hours with no sleep events in their
windows (spot-checked via `pmset -g log` for the relevant time ranges)
and are not believed to be affected, but this is the kind of risk that
is easy to miss without an explicit check.

## Result (attempt 4, clean, `N=10`)

| Metric | C/A mean | C/A 95% CI | C/B mean | C/B 95% CI | Verdict |
|---|---|---|---|---|---|
| `trace(Lambda^T Lambda)` (sanity only -- rotation-invariant) | `1.799` | `[1.251, 2.346]` | -- | -- | positive, as expected (scaling-arm-only effect) |
| `tau[0]` / `Delta[0]` | `3.593` | `[2.258, 4.928]` | `2.070` | `[1.063, 3.076]` | ceiling clear; headroom above B clear |
| `tau[1]` | `2.459` | `[1.614, 3.303]` | `1.726` | `[1.056, 2.397]` | ceiling clear; headroom above B clear |
| `tau[2]` | `2.508` | `[0.706, 4.311]` | `1.720` | `[1.046, 2.394]` | ceiling positive but not yet significant at N=10; headroom above B clear |
| `Delta[1]` | `5.559` | `[2.689, 8.429]` | `1.602` | `[0.680, 2.524]` | ceiling very clear; but little extra headroom above B (B already captures most of it) |
| `Delta[2]` | `1.296` | `[0.483, 2.110]` | `2.389` | `[0.101, 4.677]` | too noisy at N=10 to resolve either way |

(Per-replicate ratios, the fixed-schedule `B/A` result from this same
run for context: `trace` mean `1.522` CI `[0.883, 2.161]` -- notably
weaker and less decisive than the `3.103x` CI `[1.067, 5.139]` reported
in the correction doc from a different `N=10` seed set. This is not a
contradiction: it is further, direct evidence of the wide per-replicate
variance already flagged there (individual replicate ratios there ranged
`0.377x`-`8.739x`) -- two independent `N=10` samples from the same noisy
process landing at different points within a wide, overlapping
distribution, not two measurements of two different effects.)

## Interpretation

This is a genuinely mixed, metric-dependent picture, not a clean kill
or a clean green light:

- **A real ceiling above plain Gibbs exists for this move family** --
  every metric's `C/A` point estimate is `>1x`, and it is statistically
  decisive (CI excludes `1.0x`) for `4` of `6` metrics.
- **Real headroom above the EXISTING fixed schedule exists for at least
  3 of the 6 metrics** (`tau[0]`/`Delta[0]`, `tau[1]`, `tau[2]`) --
  the oracle's `C/B` CI excludes `1.0x` on the gain side for all three,
  meaning a smarter selection policy could plausibly do better than the
  current heuristic specifically, not just better than doing nothing.
- **For `Delta[1]`, the one metric where the fixed-schedule's own
  measured gain was strongest in both this run and the original
  correction, the existing heuristic already captures most of the
  achievable ceiling** -- `C/B`'s CI includes `1.0x`, so there is little
  evidence a learned policy would add much here specifically.
- **`Delta[2]` is too noisy at `N=10` to say anything decisive** in
  either direction (`C/B` CI `[0.101, 4.677]` is driven by one extreme
  replicate ratio of `12.599`).

## Decision

Per the consensus document's own decision rule ("if the properly-measured
oracle ceiling is `<=~1.0x`, kill outright... if clearly `>1x`, it both
licenses and sizes the investment"): **this does not kill
Compatibility-Gated Lie-Jump outright.** There is statistically real,
if modest (`~1.7x`-`2.1x` on the metrics where it's clear, not an
order-of-magnitude ceiling), headroom above the current fixed schedule
on `3` of `6` tracked metrics. This tentatively licenses proceeding to
size a CMA-ES/REINFORCE investment per the consensus document's Section
4 step 3 -- but the magnitude is modest enough, and `Delta[1]`/`Delta[2]`
show so little or no clear extra headroom, that this should not be read
as a strong, unambiguous green light. A learned policy's realistic
upside here is bounded by `~2x` on roughly half the tracked quantities,
not a large multiple.

## Explicit Non-Claims

- Does not claim the oracle branch's chain exactly targets the true
  posterior -- its greedy, acceptance-probability-dependent candidate
  selection is a form of state-dependence whose exact measure-
  preservation is not proven here (see caveat above). The `C/A` ratios
  are a ceiling/diagnostic bound on achievable ESS/sec, not a validated
  sampler's measured efficiency.
- Does not claim a trained CMA-ES/REINFORCE policy would actually reach
  this ceiling in practice -- an oracle with full per-sweep foresight is
  an upper bound, not a target a gradient-free or policy-gradient
  optimizer is guaranteed to approach within any practical training
  budget.
- Does not claim this resolves `Delta[2]` -- more replicates would be
  needed to determine whether there is real headroom there or not.
- Does not revisit or reopen any sealed seed-ledger block -- all seeds
  used here are non-ledger (`99800001`+, `99900001`+).
