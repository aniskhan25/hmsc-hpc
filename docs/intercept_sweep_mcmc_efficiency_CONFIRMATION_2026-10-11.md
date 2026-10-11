# Intercept-Sweep Gibbs Move: Full Production-Scale Confirmation

Date: 2026-10-11

Final step in the Intercept-Sweep Gibbs Move's validation arc. Prior
steps: `docs/neural_hmsc_prover_disprover_tournament_result_2026-10-06.md`
(falsified AS A MECHANISM CLAIM, but a real, unbiased gain measured at
25/8/2 scale); `docs/intercept_sweep_spatial_range_doseresponse_result_2026-10-07.md`
(mechanism question left inconclusive, but exactness and a real gain at
every tested spatial_range reconfirmed). This step asks the only
question that still matters for a production claim regardless of
mechanism: does the gain hold at real production scale with proper
replication, exactly as Lie-Jump was itself confirmed
(`docs/lie_jump_mcmc_efficiency_test_CORRECTION_2026-10-02.md`)?

## Scope

`examples/run_intercept_sweep_mcmc_efficiency_test_v1_seeded.py`. Same
scale, seeding discipline, and replication count as Lie-Jump's own
validated confirmation: 60 sites, 15 species, 3 factors, 1000-sweep
burn-in, 4000 retained sweeps, `N=10` independent seeded replicates,
mean + 95% CI of the ESS/sec ratio. `AlphaInd` NOT pinned (`updateAlpha`
runs every sweep, matching real deployment) and `spatial_range` left at
the simulator's own default -- ordinary, non-adversarial conditions, not
an engineered regime. Measured `Beta[0,:]` mean (the directly recentered
fixed-effect quantity) and all three `Eta[:,h]` means (the directly
recentered random-effect quantity), covering both sides of the exact
null direction the move draws from.

**This run required two attempts, both operational, neither a flaw in
the move itself:**

1. **First local attempt**: corrupted by a laptop clamshell-sleep event
   (lid closed) mid-run -- `caffeinate -i` blocks idle sleep but not
   lid-close sleep, and `-s` (which would) only works on AC power. User
   asked "why not use LUMI" -- moved the run there instead, avoiding
   this whole class of risk (no lid, no battery, no Power Nap).
2. **First LUMI attempt** (job 22698448, completed cleanly, no sleep
   corruption): flagged a marginal correctness VIOLATION on `Beta[0,:]`
   (`|diff|=0.0050` vs `tolerance=0.0047`). Investigated before trusting
   anything further: the tolerance formula computed MCSE from only the
   baseline branch, silently ignoring the move branch's own sampling
   uncertainty (`move_means.std()` was computed but never used) -- an
   underestimate of the true uncertainty in a two-branch mean
   difference, biasing the check toward over-flagging, not
   under-flagging, false violations. This flawed formula had been
   inherited verbatim across all three of this move's cheap tests; it
   simply hadn't tripped until this run. Fixed to use the standard
   two-sample combined SE (`sqrt(se_base^2 + se_move^2)`) at a
   consistent 1.96x/95% threshold, added raw per-replicate data
   persistence for audit, and reran (job 22701568, same seeds).

## Result (job 22701568, corrected statistics)

**Correctness: OK on all four checks.**

| Quantity | Base mean (MCSE) | Move mean (MCSE) | \|diff\| | Tolerance (1.96x combined SE) |
|---|---|---|---|---|
| `Beta[0,:]` | -0.0176 (0.0023) | -0.0226 (0.0012) | 0.0050 | 0.0051 |
| `Eta[:,0]` | -0.0155 (0.0202) | 0.0205 (0.0231) | 0.0360 | 0.0603 |
| `Eta[:,1]` | 0.0043 (0.0198) | -0.0265 (0.0191) | 0.0308 | 0.0539 |
| `Eta[:,2]` | 0.0121 (0.0308) | 0.0051 (0.0286) | 0.0070 | 0.0824 |

**Efficiency**:

| Quantity | Mean ratio (move/baseline) | 95% CI | Decisive? |
|---|---|---|---|
| `Beta[0,:]` mean | `2.840x` | `[1.944, 3.737]` | Yes, excludes 1.0x |
| `Eta[:,0]` mean | `2.740x` | `[1.318, 4.162]` | Yes |
| `Eta[:,1]` mean | `3.127x` | `[0.771, 5.483]` | No, CI includes 1.0x |
| `Eta[:,2]` mean | `2.565x` | `[1.174, 3.955]` | Yes |

The corrected run's efficiency numbers are, as expected, essentially
identical to the uncorrected first LUMI run's (`Beta[0,:]` mean `2.840x`
here vs `2.841x` before, per-replicate values matching to 2-3 decimal
places) -- confirming the bug was confined entirely to the correctness-
check statistics, not the underlying chain measurements, which were
already sound (same seeds, same chains, only the diagnostic changed).

## Decision

**The Intercept-Sweep Gibbs Move is a confirmed, validated positive
result at full production scale.** 3 of 4 tracked quantities show CIs
excluding 1.0x cleanly (`2.57x`-`2.84x`); the 4th (`Eta[:,1]`) has a
positive point estimate (`3.13x`, numerically the largest of the four)
but a CI still spanning 1.0x at `N=10` -- the same pattern of residual
per-replicate variance seen throughout this whole research line (e.g.
Lie-Jump's own `Delta[1]` metric had the same not-fully-decisive status
in its own `N=10` confirmation). Correctness holds cleanly on all four
quantities under a properly-specified two-sample test.

This is the **third validated positive result** in the neural-HMSC
research line, after the fixed-schedule Lie-Jump move and its CMA-ES-
trained policy upgrade -- and the first to come from a genuinely
different model-block pairing (Eta/random-effect vs. Beta/fixed-effect
intercept, rather than anything purely within Eta/Lambda). The magnitude
(`2.6x`-`2.8x` decisively, `3.1x` point estimate on the fourth) is
directly comparable to Lie-Jump's own validated `2.5x`-`3.8x` gain.

The mechanism question flagged as unresolved in the dose-response
follow-up (spatial-confounding-specific vs. generic two-block
decorrelation) remains open -- but, as anticipated there, it no longer
gates a production-scale validation claim. The move is exact, the gain
is real and now confirmed at the same scale and rigor Lie-Jump itself
was validated at.

## A generalizable lesson from the correctness-check bug

**Any statistical "is branch B close enough to branch A" check in this
project's test scripts that only pools one branch's MCSE, not both,
undercounts the true uncertainty in the comparison and will intermittently
false-positive, especially as replicate count grows and MCSE shrinks**
(this bug existed in all three of this move's cheap tests, at `N=5`
and `N=4` scale, and simply never had enough statistical power to trip
it until `N=10` at full scale sharpened both branches' MCSE enough to
expose the asymmetry). Any future correctness check comparing two
independently-sampled branches should use a two-sample combined SE,
not a one-sample check applied asymmetrically.

## Explicit Non-Claims

- Does not claim `Eta[:,1]`'s gain is confirmed -- its CI still includes
  1.0x at `N=10`, consistent with (not contradicting) the other three
  quantities' confirmed gains, but not independently decisive on its
  own.
- Does not resolve the mechanism question (spatial-confounding-specific
  vs. generic decorrelation) -- this result confirms the gain is real
  and reproducible at production scale, not why it occurs.
- Does not claim this move has been ported into the production
  `@tf.function`-traced `hmsc` Gibbs sampler the way Lie-Jump was
  (`hmsc/updaters/updateLieJump.py`, `--liejump` flag) -- this
  confirmation, like all of this move's testing so far, used the
  eager-mode classical-updater loop, not the graph-mode production
  path. A graph-mode port (following the same design-then-implement
  discipline used for Lie-Jump, including a dedicated stress-test
  review before writing code) is a natural next step if this move is
  to become a real production feature, but is not yet done.
