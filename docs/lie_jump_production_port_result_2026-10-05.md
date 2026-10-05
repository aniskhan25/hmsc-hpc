# Lie-Jump Production Port: Result

Date: 2026-10-05

Step: final step of the approved plan (`/Users/anisr/.claude/plans/this-is-a-repo-soft-turtle.md`)
to port the validated fixed-schedule Lie-Jump move
(`docs/lie_jump_mcmc_efficiency_test_CORRECTION_2026-10-02.md`, real
2.5x-3.8x ESS/sec gain) out of this session's eager-mode test scripts and
into the actual production `hmsc` Gibbs sampler.

## Scope

Ported the move exactly as validated (heuristic matched-pair rotation +
closed-form-optimal cycling-factor scaling) -- not the separately-trained
CMA-ES policy variant from the same research line, which remains a
standalone experimental result, not integrated here. Applies only to
random levels with `sDim>0`, `spatialMethod=="Full"`, `xDim==0` (exactly
the configuration validated all session); other levels pass through
unchanged, and an eager (pre-trace) `ValueError` is raised if the new
`--liejump`/`lie_jump_thin` flag is requested but no level in the model
qualifies, or an eligible level has `nfMin<1`.

## What was built

- **`hmsc/updaters/updateLieJump.py`** (new): graph-mode (`tf.function`/AutoGraph-compatible) implementation of both arms. Key design points, found via two rounds of dedicated research (two Explore agents covering `updateNf`'s graph-mode mechanism and the config/flag pipeline, one Plan-agent stress-test of the graph-mode design) before any code was written:
  - **Caught before being written**: the eager-mode reference script's local variable convention (`ns`=sites, `nsp`=species) is the *opposite* of production's (`modelDims["ns"]`=species, `npVec[r]`=sites) -- copying the reference's `exponent = ns - nsp` verbatim would have silently flipped the sign of the scaling arm's Jacobian correction, a bug that passes shape/dtype checks and doesn't crash. Fixed by renaming everything locally to unambiguous `n_sites`/`n_species`.
  - Matched-pair selection vectorized for dynamic `nf` (the eager reference's nested Python double-loop only worked because `nf` was a fixed Python int there) via a masked `[nf,nf]` score-matrix argmin, with a scale-adaptive tie-break penalty (not a hardcoded magic constant) and explicit upper-triangle masking (not relying on `argmin` tie-break behavior, which isn't guaranteed consistent across backends).
  - The `nf>=2` rotation-arm guard uses a plain Python `if` on a tensor condition -- confirmed (and empirically verified, see below) that AutoGraph converts this into a real `tf.cond` automatically, the same pattern already used throughout `updateNf.py`.
  - Branchless MH accept/reject via a one-hot/matmul reconstruction (`Eta_out = Eta + delta_eta @ onehot`), which handles `Eta`'s trailing factor axis and `Lambda`'s leading factor axis uniformly without needing an axis-dependent transpose.
  - Pure (RNG-free) `_rotation_log_ratio`/`_scaling_log_alpha` helpers extracted specifically so the acceptance-ratio math is independently unit-testable against hand-computed numpy references.
- **`hmsc/gibbs_sampler.py`**: new `lie_jump_thin=0` parameter on `sampling_routine`; call inserted immediately after `updateAlpha` and before `updateSigma`, exactly reproducing the eager reference's within-sweep ordering. No changes to the existing `shape_invariants` declarations (the move is shape-preserving by construction).
- **`hmsc/run_gibbs_sampler.py`**: `lie_jump_thin` threaded through both `sampling_routine` call sites (warm-up + real), new `validate_lie_jump_supported_params` eager check, new `--liejump` CLI flag (default `0`, mirrors the `--hmcthin` idiom).
- **`hmsc/test/updateLieJump_test.py`** (new, 9 tests, all passing): matched-pair selection vs. an independently-reimplemented brute-force reference (including a 30-trial randomized sweep), `_solve_c_star`/`_rotation_log_ratio`/`_scaling_log_alpha` vs. hand-computed numpy, and a targeted regression test proving the `nf==1` edge case is a genuine no-op for the rotation arm (verified by checking `_lie_jump_one_level(nf=1)` produces bit-identical output to calling the scaling arm alone with the same seed -- a corrupted rotation would change the scaling arm's own inputs and hence its random draws, making this a strong, specific check). Full existing `hmsc/test/` suite (53 tests total) still passes.
- **`examples/run_lie_jump_production_path_efficiency_test.py`** (new): the N=10-replicate confirmation described below.

## Graph-trace integration smoke tests (pre-registered in the plan, run before the efficiency test)

1. Standalone `tf.while_loop` with varying `nf` across iterations, including a deliberate shrink to `nf=1` and regrowth to `nf=3` mid-loop (mimicking `updateNf`'s real behavior) -- traced and ran correctly, all outputs finite.
2. Real `python -m hmsc.run_gibbs_sampler --liejump 1` end-to-end on a small compiled model (20 sites/6 species/3 factors, 20 burn-in + 20 retained sweeps) -- ran without error; **2100 scalar output values checked (Beta/Eta/Lambda/Gamma/sigma across all retained samples), zero non-finite**. `--liejump 0` baseline confirmed unaffected (no regression).
3. `validate_lie_jump_supported_params` directly unit-checked against 4 scenarios (no eligible levels, one eligible among a mixed model, `nfMin=0`, GPP-only model) -- all raised/passed exactly as designed.

## Efficiency re-validation result (N=10, full 60/15/3 production scale)

Ran through the **real production CLI path** (`python -m hmsc.run_gibbs_sampler --liejump 1` vs. `--liejump 0`), not the hand-rolled eager test-script loop used for every prior efficiency measurement this session. Same model scale as throughout this research line (60 sites, 15 species, 3 factors, 1000-sweep burn-in, 4000 retained sweeps), N=10 replicates (independent process invocations; production's RNG seeding path is still commented out, which is sufficient for independent replicates though not point-for-point reproducible, consistent with the session's established practice).

| Metric | Mean ratio (B/A) | 95% CI | Decisive? |
|---|---|---|---|
| `trace(Lambda^T Lambda)` | `2.534x` | `[1.441, 3.628]` | Yes, excludes 1.0x |
| `tau[0]` / `Delta[0]` | `2.473x` | `[1.470, 3.475]` | Yes |
| `tau[1]` | `2.942x` | `[1.188, 4.696]` | Yes |
| `Delta[1]` | `2.535x` | `[1.266, 3.805]` | Yes |
| `tau[2]` | `2.802x` | `[1.331, 4.273]` | Yes |
| `Delta[2]` | `1.997x` | `[-0.104, 4.099]` | No, CI includes 1.0x |

Notably, this production-path run was also **much faster in absolute terms** than the eager-mode test scripts at the same scale: ~11-25s per branch (including the full 1000+4000-sweep sampling loop) versus the eager scripts' ~65-250s per branch, since TF graph tracing/compilation amortizes the per-sweep Python-interpreter overhead that the eager test harness paid on every single sweep.

## Decision

**The graph-mode production port reproduces the validated efficiency gain.** 5 of 6 tracked metrics show a 95% CI excluding 1.0x on the gain side, with point estimates (`2.0x`-`2.9x`) and the headline `trace` metric's CI (`[1.441, 3.628]`) closely overlapping the original eager-mode validated result (`3.103x`, CI `[1.067, 5.139]`, `docs/lie_jump_mcmc_efficiency_test_CORRECTION_2026-10-02.md`). `Delta[2]` remains the one metric that hasn't cleared a decisive bar in any measurement of this move so far (also true in the oracle-ceiling test and the original correction), consistent with it being a genuinely noisier quantity at this `N`, not a sign the port itself is flawed.

The Lie-Jump move is now a real, opt-in production feature (`--liejump N` / `lie_jump_thin=N` on `sampling_routine`), not just a validated research result sitting in test scripts.

## Explicit Non-Claims

- Does not claim the move is validated for GPP/NNGP spatial methods, non-spatial levels, or random-slope (`xDim>0`) levels -- explicitly out of scope, with a clear eager error if requested against an ineligible-only model.
- Does not claim `Delta[2]`'s positive point estimate (`1.997x`) is a confirmed effect -- its CI includes 1.0x at this replicate count, same inconclusive status this specific metric has had throughout this research line.
- Does not claim the CMA-ES-trained policy variant (`pyhmsc/neural/lie_jump_policy.py`) is part of this production integration -- only the plain fixed-schedule move.
- Does not claim multi-random-level (`nr>1`) or multi-chain interaction effects were tested -- the efficiency re-validation used a single-random-level, single-chain model, matching every other measurement in this research line; the per-level independence of the implementation (the unrolled `for r in range(nr)` loop, mirroring `updateNf`/`updateEta`/`updateAlpha`'s own established pattern) was reasoned about and precedented but not separately load-tested at `nr>1`.
- Does not claim production RNG seeding was fixed or improved -- `rng_seed` remains unwired (commented out) in `hmsc/gibbs_sampler.py`/`hmsc/run_gibbs_sampler.py`, unchanged by this work; independent process invocations were sufficient for this confirmation's purposes but production reproducibility-on-demand remains a separate, pre-existing gap.
