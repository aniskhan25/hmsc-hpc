# Collapsed Variable-Selection Indicator: Escalation Test Result (Test N+1) — FALSIFIED

Supersedes the "survives, authorized for one escalation" status in
`docs/neural_hmsc_dynamic_discovery_round_2_winner.md` for proposal #25
(Collapsed Variable-Selection Indicator). That document's own pre-registered
Decision section specified this exact test before any production-port
discussion; it has now been run and the move does not clear its own bar.

Script: `examples/run_collapsed_betasel_probit_spatial_production_sweep_confirmatory_test.py`
Raw data: `examples/collapsed_betasel_probit_spatial_confirmatory_results.json`

## Scope

Round 2's winner (Rao-Blackwellizing `Beta[covGroup,:]` out of `updateBetaSel`'s
Bernoulli conditional, then redrawing it exactly) was validated only on a
NumPy-only, Gaussian-link, no-random-effects cheap test, and the round-2
synthesis judge explicitly flagged this as insufficient and pre-registered a
decisive follow-up: run the move through the real compiled sweep, under
probit with a genuine spatial random-effect block, at `|covGroup|` in
`{1, 3, 6}`, N=10 seeds, serialized, before any production-port discussion.
This document reports that test, run exactly as specified.

**Implementation notes** (both are filling documented gaps, not touching any
updater): `export_native_utils.py` hardcodes `ncsel=0`/`XSel=[]`, so
`modelDims`/`modelData` were patched post-compile with the omitted
`XSel`/`covGroup` fields, following the precedent the winner doc pointed to
in `import_utils.py`. The dataset simulator supports only 2 covariates, so
`|covGroup|` extra iid covariates (true coefficient 0.25/species, same regime
as the original cheap test) were added on top of the simulator's own real
`x1` column and real spatial random effect, with `Y` regenerated through the
simulator's own `Bernoulli(Phi(linear))` mechanism.

Scale: 25 sites, 10 species, 2 factors, 150 burn-in + 500 recorded sweeps,
N=10 seeds per `|covGroup|` value. Run on AC power (`pmset -g batt` checked
before and during), `caffeinate -s`, one TF process at a time (serialized,
never >1 concurrent) — the round-1 host-contention lesson applied correctly
this time.

## Result

**Correctness** (two-sample combined-MCSE gate, `|C|=1`, mandatory before any
efficiency claim): **PASS** on all 5 reported scalars (worst case `iV[0,0]`:
diff 0.094 vs. tolerance 0.391).

**ESS/sec ratio (collapsed/baseline), median of N=10 seeds, 90% bootstrap CI:**

| scalar | \|C\|=1 | \|C\|=3 | \|C\|=6 |
|---|---|---|---|
| `Beta[covGroup0,:]` mean | 1.84x (CI 1.35–4.20) | 0.97x (CI 0.76–1.75) | 0.44x (CI 0.31–1.24) |
| `Beta[intercept,:]` mean | 1.22x (CI 1.07–1.85) | 0.70x (CI 0.60–0.78) | 0.85x (CI 0.66–1.18) |
| `Gamma[0,0]` | 1.12x (CI 1.02–1.38) | 0.65x (CI 0.59–0.82) | 0.78x (CI 0.66–1.18) |
| `iV[0,0]` | 1.25x (CI 0.93–1.62) | 1.13x (CI 0.97–1.29) | 0.97x (CI 0.75–1.27) |
| `tau[0]` | 1.06x (CI 0.46–1.52) | 1.50x (CI 0.93–2.04) | 0.57x (CI 0.42–0.94) |

Pre-registered pass bar (median >= 1.5x on at least 2 scalars, CI excluding
1.0, AND wall-clock <= 1.10x, AND correctness clean at `|C|=1`): **scalars
clearing the ratio+CI bar: 1/5 at `|C|=1`, 0/5 at `|C|=3`, 0/5 at `|C|=6`.**
The gain shrinks and reverses as `|C|` grows — the opposite of the original
cheap test's dose-response, where variance reduction rose from 7.5x
(`|C|=1`) to 109x (`|C|=6`).

**Wall-clock** (median s/sweep, collapsed/baseline): `|C|=1` 0.74x (faster),
`|C|=3` 1.01x, `|C|=6` **1.33x — violates the 1.10x bar on its own.**

**Flip rate** (secondary, non-gating): collapsed move still flips 1.4x-2.6x
more often than baseline at every `|C|` — the indicator-level mechanism this
move targets still works exactly as designed.

**Verdict: does not clear the pre-registered bar at any tested scale.**

## Interpretation

The round-2 winner doc named six risks before this test ran, in descending
order of the judge's own estimated likelihood. Two materialized decisively:

1. **"Wall-clock in TF, not FLOPs."** The cheap test's 0.82x (cheaper) NumPy
   figure did not transfer; it flipped sign and got worse with scale
   (0.74x -> 1.01x -> 1.33x).
2. **"The indicator may not be what limits anything reportable" — this is
   the dominant failure mode.** Flip rate improved at every scale exactly as
   predicted, while ESS/sec on every reported `Beta`/`Gamma`/`iV`/`tau`
   scalar was flat-to-negative at `|C|>=3`. With a real spatial `Eta`/`Lambda`
   block present, that block dominates the mixing of everything actually
   reported — fixing the indicator's own mixing does not propagate upstream.

One named risk did not materialize as predicted: probit's `iD` stayed exactly
1 here (fully observed `Y`, `sigma` pinned at 1 for probit per
`updateSigma.py`), so the feared loss of the `P_lik` fast path did not
happen — the regime shift that hurt the move was Albert-Chib's own
sweep-to-sweep `Z` noise and the real random-effect residual injecting enough
extra variance to erase the gain, not the cost-path argument.

The truth-anchored RMSE-vs-exact-posterior gate (the judge's own
reverification instrument) is **not computable** at this scale: it requires
a closed-form Gaussian marginal, which does not exist under probit's binary
link with a real spatial random effect (a genuine multivariate-probit
orthant integral). This is reported honestly as a gap, not silently skipped
or faked with an approximation — exactly the discipline this project
requires.

This is the project's now-familiar canonical failure mode (named explicitly
in the round-2 winner doc with reference to ledger #22, MGP Ladder-Shear): an
exact, mechanistically-confirmed move whose clean, isolated gain does not
survive contact with the full chain once the blocks that actually dominate
reported-quantity mixing are present.

## Decision

**Closed as falsified at the escalation gate, per the winner doc's own
pre-registration.** No production port is authorized, and the move's cost
figure (0.82x) is now confirmed NOT to transfer from NumPy to the real sweep
even before any TF-graph-mode question is reached.

What remains genuinely reusable: the collapsed-indicator derivation itself is
correct (independently confirmed twice now, by the round-2 judge and by this
test's clean correctness gate), it is the first exact move in this research
line to touch a discrete selection block, and the diagnosis of *why* it fails
(local mixing gain doesn't propagate past a dominant spatial random-effect
block) is a reusable lesson for any future proposal touching a
"local-conditional-only" block in a model that also has `Eta`/`Lambda`.

## Explicit non-claims

- Not claiming the collapsed move is wrong or non-exact — correctness is
  independently confirmed twice.
- Not claiming anything about `ncsel>1` with overlapping `covGroup`s,
  non-trivial `spGroup`, or phylogeny (`C is not None`) — explicitly out of
  scope and not attempted, per the winner doc's own risk list.
- Not claiming the TF/graph-mode cost would behave identically to this
  NumPy-vs-NumPy-through-real-updaters comparison — that question is now
  moot since the move did not clear this earlier, cheaper gate.
- The `RuntimeWarning: overflow encountered in exp` seen in 3/10 seeds at
  `|C|=6` in the collapsed branch's `p_on` computation is mathematically
  benign (correct limiting behavior), not a correctness bug, but is flagged
  as a numerical-robustness gap worth a log-sum-exp-style guard if this move
  is ever revisited for a different reason.

## Scripts and raw data referenced

- `examples/run_collapsed_betasel_probit_spatial_production_sweep_confirmatory_test.py`
- `examples/collapsed_betasel_probit_spatial_confirmatory_results.json`
- `examples/run_collapsed_variable_selection_indicator_rao_blackwellize_beta_s_selected_rows_out_of_updatebetasel_s_bernoulli_conditional_then_redraw_them_partially_collapsed_gibbs__cheap_test.py` (original cheap test)
- `examples/run_dynamic_discovery_round2_judge_reverification.py` (truth-anchored instrument, not computable at this scale)
- `docs/neural_hmsc_dynamic_discovery_round_2_winner.md` (pre-registration source)
