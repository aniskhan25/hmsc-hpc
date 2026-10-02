# CONFIRMATION: Zero-Variance Control Functional Falsification Holds Under Proper Replication

Date: 2026-10-02

**This document checks
`docs/neural_zero_variance_control_functionals_cheap_test_result_2026-09-30.md`
("falsified at Tier 0", variance-reduction ratio `1.0014`, block-bootstrap
90% CI `[0.9988, 1.0034]`) for the same methodological bug that was found
and corrected in
`docs/lie_jump_mcmc_efficiency_test_CORRECTION_2026-10-02.md`. Unlike that
case, the bug is present here too, but fixing it does NOT reverse the
conclusion -- it confirms it, now on firmer footing.**

## What was checked

`examples/run_eta_lambda_zv_control_functional_test.py` never calls
`tf.random.set_seed`. Its `rng = np.random.default_rng(SEED_SAMPLER)`
seeds only the Hutchinson divergence probe vectors (numpy); every
classical Gibbs updater call (`updateZ`, `updateBetaLambda`,
`updateGammaV`, `updateRhoInd`, `updateLambdaPriors`, `updateEta`,
`updateAlpha`) still draws from TF's global, unseeded random state --
the same bug class confirmed via `grep -rn "set_seed\|seed=" hmsc/updaters/*.py`
returning no matches anywhere in this codebase. The original test
therefore analyzed one uncontrolled, irreproducible chain realization,
and its block-bootstrap CI only characterizes uncertainty *within* that
one arbitrary chain (from resampling the held-out evaluation half), not
between independent chain realizations.

This test's risk shape differs from the Lie-Jump efficiency test's: it
is a single chain split into a fit half and a held-out evaluation half,
not two separately-generated branches being compared. The correction
needed is therefore to replicate the *whole* chain-generation-plus-fit-
plus-evaluation procedure independently, not to pair seeds across
branches.

## The corrected test

`examples/run_eta_lambda_zv_control_functional_test_v2_seeded.py`:
explicit `tf.random.set_seed(replicate_seed)` per replicate (verified
reproducible: identical reruns at smoke scale gave identical results),
`N=10` independent replicates, each generating its own full `1000`-burn-in
+ `4000`-retained-sweep chain, fitting the Tier-0 OLS gain on its own
first half and evaluating variance-reduction ratio and IAT ratio on its
own held-out second half (exactly the original procedure, run once per
replicate), then reporting the between-replicate mean and 95% CI --
not a single chain's internal bootstrap CI. Same model scale (`60`
sites, `15` species, `3` factors) as the original test. A second,
incidental bug was found and fixed while writing this script: the
subprocess calls lacked `PYTHONPATH`, so `cwd=REPO_ROOT` alone did not
make `pyhmsc`/`hmsc` importable in the child process (a child's `sys.path[0]`
is its own script directory, not the parent's cwd) -- fixed by passing
an explicit `env` with `PYTHONPATH` set.

## Result

| Metric | Mean ratio | 95% CI | Individual replicate values |
|---|---|---|---|
| Variance-reduction ratio | `1.0037` | `[1.0002, 1.0072]` | `1.0079, 0.9998, 1.0014, 1.0005, 1.0173, 0.9995, 0.9993, 1.0040, 1.0009, 1.0061` |
| IAT ratio | `0.9966` | `[0.9887, 1.0045]` | `1.0142, 0.9720, 1.0058, 1.0054, 0.9782, 1.0000, 0.9959, 1.0001, 0.9997, 0.9948` |

The variance-ratio CI technically excludes `1.0`, but only barely (lower
bound `1.0002`) and on the side where the control variate very slightly
*increases* variance rather than reducing it -- a `0.02%`-`0.72%` effect,
not a practically meaningful one. The IAT-ratio CI spans `1.0`
comfortably. Both metrics agree with the original single-chain result
to within sampling noise: `1.0037` vs. the original `1.0014`, `0.9966`
vs. the original `0.9985`.

## Decision

**The original falsification holds.** This is not a reversal like the
Lie-Jump case -- proper replication puts the same substantive conclusion
("no measurable variance reduction from this Tier-0 control functional")
on much firmer ground: `N=10` independent chain realizations instead of
one uncontrolled realization, with a between-replicate CI instead of a
within-chain bootstrap CI, and the two agree almost exactly. The
Stein-identity zero-variance control functional (round-1 tournament
winner) remains a negative result; Tier 1 (the neural upgrade) remains
correctly not built.

This also means the broader concern raised in
`docs/lie_jump_mcmc_efficiency_test_CORRECTION_2026-10-02.md`'s "what
should happen next" list -- that the missing-seed bug could be silently
flipping conclusions throughout this project's history -- is not
universally true. It flipped Lie-Jump's result (negative-to-positive,
practically significant). It does not flip this one (negative holds,
now more precisely characterized). Each prior single-run result affected
by this bug class needs its own check; the direction and magnitude of
the correction is not predictable in advance from the bug alone.

## Explicit Non-Claims

- Does not claim the original test's *point estimate* was wrong -- `1.0014`
  from the single uncontrolled chain and `1.0037` from the properly
  replicated mean are statistically indistinguishable at this precision;
  the correction is about trustworthiness of the uncertainty
  quantification, not about the point estimate having been inaccurate.
- Does not re-examine Test 0 (the short/long-lag ACF decomposition,
  already separately flagged as numerically unreliable in the original
  document) -- this correction concerns Test 1 only, which was already
  the sole basis for the falsification decision.
- Does not claim every other single-run result in this project's history
  is now checked -- only this one and the Lie-Jump efficiency test have
  been verified for this bug class so far. The mass-matrix preconditioning
  and exact-gradient HMC results referenced in the original document's
  "Interpretation" section remain unverified against this bug class.
