# CMA-ES-Trained Compatibility-Gated Lie-Jump Policy: Result

Date: 2026-10-05

Step: 3 (final) of `docs/neural_hmsc_consensus_method_and_fix_2026-10-02.md`
Section 4's sequence. Step 1
(`docs/lie_jump_mcmc_efficiency_test_CORRECTION_2026-10-02.md`) confirmed
the existing fixed-schedule Lie-Jump move gives a real `2.5x`-`3.8x`
gain over plain Gibbs. Step 2
(`docs/lie_jump_oracle_ceiling_pretest_result_2026-10-02.md`) found a
modest, metric-dependent ceiling above that fixed schedule (`~1.7x`-
`2.1x` on `3` of `6` tracked metrics). This step trains an actual
learned policy and asks: did it capture any of that predicted headroom?

## Scope

`pyhmsc/neural/lie_jump_policy.py`: a tiny (`75`-parameter) per-factor
scoring MLP replaces Lie-Jump's heuristic matched-pair rule and
cycling-factor schedule. Top-2 factors by score chosen for rotation,
top-1 for scaling; the policy's continuous outputs are bounded offsets
on the existing good defaults (zero rotation jitter, closed-form-optimal
scale), with a full Metropolis-Hastings correction for the now
state-dependent proposal mean (see the module docstring for the exact
design and interpretive choices made where the consensus document's own
spec was imprecise).

`examples/run_lie_jump_cmaes_training.py`: CMA-ES (`cma` package,
population `16`) trained this policy on LUMI at full production scale
(`60` sites, `15` species, `3` factors, `1000`-sweep burn-in, `4000`
training sweeps, `N_EVAL=25` replicates averaged per candidate
evaluation, shared/common-random-number burn-in states across every
candidate and generation, `60` generations). Reward: log-geometric-mean
`ESS` over `{tau[0],tau[1],tau[2],Delta[1],Delta[2]}` (never
`trace(Lambda^T Lambda)`, proven rotation-invariant). Ran on LUMI's
`largemem` partition (`4`-`8TB`/node; a first attempt on the regular
`small` partition was OOM-killed -- `256` parallel TensorFlow worker
processes each independently initialize a full TF runtime, exceeding a
`200GB`/`224GB` node). Completed in `~14.4` hours wall-clock,
best-ever log-reward `4.317` (see `generations.log`).

`examples/run_lie_jump_trained_policy_confirmation.py`: the real test --
`N=10` seeded replicates, three branches sharing one burn-in each
(plain classical Gibbs / existing fixed-schedule Lie-Jump / the
CMA-ES-trained policy), same scale as every other confirmation test
this session. Reports `C/A` (trained policy vs. plain Gibbs) and `C/B`
(trained policy vs. the existing fixed schedule -- did training
actually help) for `trace`, `tau[0..2]`, `Delta[0..2]`.

## Result

| Metric | C/A mean | C/A 95% CI | C/B mean | C/B 95% CI |
|---|---|---|---|---|
| `trace(Lambda^T Lambda)` (sanity only) | `2.435` | `[1.476, 3.394]` | `1.282` | `[0.835, 1.730]` |
| `tau[0]` / `Delta[0]` | `2.247` | `[0.705, 3.789]` | `1.210` | `[0.767, 1.652]` |
| `tau[1]` | `2.345` | `[1.479, 3.212]` | `2.260` | `[1.178, 3.341]` |
| `tau[2]` | `3.453` | `[0.495, 6.411]` | `1.456` | `[0.860, 2.052]` |
| `Delta[1]` | `4.652` | `[-0.536, 9.840]` | `1.671` | `[0.530, 2.812]` |
| `Delta[2]` | `8.102` | `[-0.375, 16.579]` | `3.638` | `[0.319, 6.956]` |

**`tau[1]` is the one metric with a statistically clear win on both
comparisons**: the trained policy beats plain Gibbs (`C/A` excludes
`1.0x`) AND beats the existing fixed schedule (`C/B` excludes `1.0x`,
mean `2.26x`). Every other metric's `C/B` point estimate is `>1x`
(consistent with training having helped, not hurt), but none of the
other CIs exclude `1.0x` at `N=10` -- the same wide per-replicate
variance seen throughout this whole research line (e.g. one `Delta[1]`
replicate showed a raw `C/A` ratio of `28.07`, one `Delta[2]` replicate
showed `45.3`).

## Interpretation

This is a genuine, if modest, positive result, and it is mechanistically
consistent with step 2's prediction rather than a surprise: the
oracle-ceiling test found statistically clear headroom above the fixed
schedule specifically on `tau[0]`/`Delta[0]`, `tau[1]`, and `tau[2]`
(`C/B` CIs `[1.063,3.076]`, `[1.056,2.397]`, `[1.046,2.394]`
respectively). The actual trained policy captured that headroom clearly
on exactly one of those three (`tau[1]`), with positive-but-undecisive
point estimates on the other two. Plausible, non-exclusive
explanations: (a) a single static `75`-parameter policy, evaluated once
per sweep with no per-sweep foresight, is not expected to fully reach an
oracle's per-sweep exhaustive-search ceiling; (b) `60` generations /
`N_EVAL=25` may not be enough to converge fully given the measured noise
level (the sizing document's own power analysis flagged this as a real
risk, not a guarantee); (c) `N=10` confirmation replicates, consistent
with every other test in this line, may simply be too few to resolve a
real but smaller effect on the noisier metrics.

## Decision

**Compatibility-Gated Lie-Jump, as actually trained, is a confirmed
(if narrow) positive result on `tau[1]`, and a plausible-but-unresolved
positive on the remaining metrics.** This is the second validated
positive result in the entire neural-HMSC research line (after the
plain fixed-schedule Lie-Jump move itself) and the first involving a
genuinely learned component. Given the modest, partial nature of the
win and the substantial compute already invested (training + two
confirmation attempts, ~`15` LUMI-hours total), this closes the
Compatibility-Gated Lie-Jump line as tested, rather than motivating
immediately scaling up the CMA-ES budget further -- any further
investment (more generations, more replicates per evaluation, more
confirmation replicates) should be weighed against this already-modest
measured effect size, not assumed to yield a proportionally larger win.

## Explicit Non-Claims

- Does not claim the policy's internal mechanism (top-2/top-1 selection
  by a shared per-factor score, bounded continuous offsets) is the only
  or best way to parameterize this idea -- only that this specific,
  documented design was trained and tested.
- Does not claim CMA-ES converged to a global optimum -- `60`
  generations with a noisy, `N_EVAL=25`-averaged reward is a bounded
  budget, and the training log's own best/mean reward trend was gently
  improving but noisy throughout, not clearly plateaued at a hard
  ceiling.
- Does not claim `tau[0]`/`Delta[0]`, `tau[2]`, `Delta[1]`, `Delta[2]`
  show no real effect -- only that `N=10` replicates were not enough to
  distinguish their positive point estimates from noise, consistent
  with the wide per-replicate variance already documented for this
  model's Eta/Lambda conditional geometry throughout this research line.
- Does not revisit or reopen any sealed seed-ledger block -- all seeds
  used here are non-ledger (`99940001`+, `99950001`+, `99960001`+,
  `99970001`+).
