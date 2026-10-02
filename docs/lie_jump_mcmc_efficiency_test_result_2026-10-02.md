# Lie-Jump MCMC: Efficiency Test Result (ESS/sec vs. Plain Gibbs)

> **SUPERSEDED -- see `docs/lie_jump_mcmc_efficiency_test_CORRECTION_2026-10-02.md`.**
> This result was based on a single unseeded run (every classical Gibbs
> updater draws from TF's global, unseeded random state, confirmed via
> `grep -rn "set_seed\|seed=" hmsc/updaters/*.py` returning no matches).
> A properly seeded, `N=10`-replicate rerun gives the OPPOSITE
> conclusion: a real, statistically significant efficiency GAIN
> (`trace(Lambda^T Lambda)` mean ratio `3.103x`, 95% CI `[1.067,
> 5.139]`, excluding `1.0x`). Do not treat the "falsified" decision
> below as current -- read the correction document first.

Date: 2026-10-02

Proposal: round-2 tournament winner,
`docs/neural_hmsc_tournament_round2_winning_proposal_2026-10-01.md`.
Cheap test (correctness/acceptance): `docs/lie_jump_mcmc_cheap_test_result_2026-10-02.md`
(not falsified).

Decision: ~~falsified at the efficiency gate~~ **SUPERSEDED, see correction above.**

## Scope

The cheap test's own stated caveat ("necessary-not-sufficient... a
follow-up ESS/sec-vs-plain-Gibbs comparison is required before claiming
the composite move clears the efficiency bar") is the test run here.
Ran `examples/run_lie_jump_mcmc_efficiency_test.py`: from a shared
`1000`-sweep real classical-Gibbs burn-in (`60` sites, `15` species,
`3` factors), two branches of `4000` further sweeps each -- (A) plain
classical Gibbs, no moves; (B) classical Gibbs plus one composite
Lie-Jump move (structurally-matched-pair rotation, then closed-form-
optimal scaling on a cycling factor) every sweep, the same two
best-performing categories from the cheap test. Same scalar summary
used throughout this whole research line for comparability (`trace(Lambda^T
Lambda)`, i.e. sum of squared `Lambda` entries), same
`tfp.mcmc.effective_sample_size` estimator used for the HMC and
preconditioning results.

## Result

| | ESS | Wall-clock | ESS/sec |
|---|---|---|---|
| Branch A: plain classical Gibbs | `24.9` | `75.94s` | `0.3278` |
| Branch B: classical + Lie-Jump moves | `20.5` | `79.14s` | `0.2585` |

Per-sweep overhead is minimal (`B` is `1.04x` `A`'s per-sweep
wall-clock cost -- the moves themselves really are cheap, as designed).
**ESS/sec ratio, B/A: `0.789x` -- a regression, not a gain.** Adding the
moves makes this chain mix *worse* on this summary, not better.

## Interpretation

The regression is not a computational-overhead story (overhead is only
`4%`) -- it is that the moves measurably reduce effective sample size
on this scalar. Two likely, non-exclusive explanations:

1. **The tracked summary is structurally blind to half of what
   Lie-Jump does.** `trace(Lambda^T Lambda)` is exactly invariant under
   rotation (`Lambda'^T Lambda' = Lambda^T Q Q^T Lambda = Lambda^T
   Lambda` for any orthogonal `Q`) -- the cheap test already proved
   this directly. The rotation move cannot show up as helping (or
   hurting) this specific metric's own ESS at all; only the scaling
   move could, and whatever it contributes is evidently outweighed by
   something else in the chain's dynamics.
2. **The scaling move's motivating diagnosis may not transfer from HMC
   to classical Gibbs.** Lie-Jump's scaling move was designed to attack
   the "vertical" shrinkage-funnel direction diagnosed from *exact-
   gradient HMC's* 193x efficiency shortfall -- a fixed-step-size,
   gradient-based integrator. Classical Gibbs's own `Lambda` update is
   an *exact* conditional draw (via Cholesky, not discretized
   integration) for whatever `Eta`/`Psi`/`Delta`/`tau` currently are --
   it has no step-size-vs-curvature mismatch to begin with. The funnel
   pathology that cripples HMC's fixed-step dynamics may simply not
   afflict an exact conjugate sampler in the same way, meaning the
   problem the scaling move was built to solve may not be classical
   Gibbs's actual bottleneck at all.

## Decision

**Falsified.** This closes Lie-Jump MCMC as a negative result at the
efficiency gate -- the one gate this project's own history has
repeatedly shown to be the real bar (exact HMC passed an equivalent-
or-harder correctness bar at `0.9999` posterior correlation and still
lost by `193x` here; this is the fourth distinct augmentation mechanism
-- HMC, mass-matrix preconditioning, the Stein control variate, and now
Lie-Jump -- to pass an easier gate and then fail this one).

This completes empirical testing of every proposal produced across
both tournament rounds. Lie-Jump is notable for having been the first
and only one to clear its own cheap test -- a real, if ultimately
insufficient, result -- rather than failing at the first empirical
check like every other tournament finalist tested this session.

## Explicit Non-Claims

- Does not claim the rotation move contributes nothing -- only that its
  contribution is invisible to this specific scalar summary by
  mathematical necessity (rotation-invariance), and untested on any
  summary it could plausibly affect (e.g. a specific off-diagonal
  association entry, or downstream predictive quantities).
- Does not claim a differently-weighted composite move, a different
  move-selection schedule, or the proposal's own planned online-
  adaptive calibration loop could not close this specific gap -- only
  that the single configuration tested (matched-pair rotation + cycling
  closed-form-optimal scaling, applied once per sweep) does not.
- Does not revisit or reopen any sealed seed-ledger block -- all seeds
  used here are non-ledger (`99400001`+).
