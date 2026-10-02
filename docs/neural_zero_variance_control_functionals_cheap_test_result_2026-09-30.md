# Neural Zero-Variance Control Functionals: Cheap First Test Result

> **Methodological note (2026-10-02)** -- this test's single chain was
> generated from TF's unseeded global random state (same bug class as
> `docs/lie_jump_mcmc_efficiency_test_CORRECTION_2026-10-02.md`). A
> properly seeded, `N=10`-replicate rerun
> (`docs/neural_zero_variance_control_functionals_cheap_test_CONFIRMATION_2026-10-02.md`)
> **confirms** this document's falsification decision -- mean variance-
> reduction ratio `1.0037`, 95% CI `[1.0002, 1.0072]`, in close agreement
> with the `1.0014` reported below. Unlike the Lie-Jump case, this is not
> a reversal, just firmer footing for the same conclusion.

Date: 2026-09-30

Proposal: `docs/neural_zero_variance_control_functionals_proposal_2026-09-30.md`
(tournament winner, 2026-09-30)

Decision: **falsified at Tier 0** -- do not build the Tier-1 neural upgrade.

## Scope

Ran the proposal's own Section 5 "Test 0" / "Test 1" exactly as specified,
via `examples/run_eta_lambda_zv_control_functional_test.py`. No network
was built -- this is Tier 0 only (one scalar gain per factor, fit by
closed-form OLS on the exact score already available from the same
machinery the closed `eta_lambda_hmc_v0_1` protocol used).

No existing LUMI chain data with the required per-sweep traces (Z, Beta,
Psi, Delta, AlphaInd alongside Eta/Lambda) was available to reuse, so a
fresh classical-Gibbs chain was generated locally: `n_sites=60,
n_species=15, n_factors=3`, `1000` burn-in + `4000` retained sweeps, via
the same unmodified classical updaters (`updateZ`, `updateBetaLambda`,
`updateGammaV`, `updateRhoInd`, `updateLambdaPriors`, `updateEta`,
`updateAlpha`) called directly and in the same order as
`eta_lambda_augmented_sampler.py`'s own classical-only path -- a fresh,
non-invasive caller, no modification to any closed-protocol code. At
each retained sweep, computed the exact score via
`eta_lambda_exact_conditional_log_target` and a per-factor Hutchinson
divergence estimate (one random-probe Hessian-vector product per
factor), matching the proposal's own Tier-0 formula
`g_phi[:,h] = a[h]*s_t[:,h]`.

## Result

**Test 1 (OLS fit on first 2000 sweeps, evaluated on held-out 2000):**

| Quantity | Value |
|---|---|
| Fitted per-factor gains | `[-0.0011, -0.00006, 0.0020]` (all ~0) |
| Variance-reduction ratio | `1.0014` |
| Block-bootstrap 90% CI | `[0.9988, 1.0034]` |
| Raw IAT (held-out) | `186.0` sweeps |
| Corrected IAT (held-out) | `185.8` sweeps |
| IAT ratio | `0.9985` |

A tight, confident result, not a noisy/inconclusive one: the bootstrap CI
sits entirely around `1.0`, meaning the correction reliably achieves
essentially **zero** variance reduction. Per the proposal's own bar
(ratio `>= 0.9` counts as negligible), this clears the falsification
threshold with room to spare.

**Test 0** (short-lag vs. long-lag autocorrelation decomposition) was run
but its implementation has a real flaw, disclosed rather than hidden: the
raw IAT estimate came out negative (`-167.3` sweeps), which is
mathematically impossible for a proper IAT and indicates the naive
unbounded-lag ACF summation (lags up to `1000` on a `4000`-sweep series)
is numerically unstable -- a known pitfall in MCMC diagnostics (sample
autocorrelation estimates at long lags relative to chain length are
unreliable; a truncated/monotone estimator, e.g. Geyer's initial
monotone sequence, should be used instead). Test 0's result is therefore
**not trusted** and is not part of this test's conclusion -- Test 1's
bootstrap-confirmed result stands on its own and is sufficient for the
falsification call per the proposal's own stated bar (either test
failing is sufficient to falsify).

## Interpretation

The proposal's own Risk #1 anticipated this exact failure mode: "if poor
ESS/sec is driven by genuine long-range drift in `f` ... a smooth
per-sample correction has structurally little to correct against."
That is a coherent, mechanistically sensible explanation here. This is
now the *third* independent mechanism in this research line to hit
essentially the same wall on this specific model's Eta/Lambda
conditional geometry:

- Exact-gradient HMC (sampling dynamics): 193x short of the efficiency
  bar.
- Learned/analytic mass-matrix preconditioning (local geometry
  correction): ~1.3x gain, far short of closing the gap.
- Stein-identity zero-variance control functional (estimator-side
  correction): ~1.0x gain -- no measurable improvement at all.

Three structurally different levers -- how the chain moves, how it's
locally reshaped, and how the estimator built from its output is
corrected -- have now all been tried against the same funnel-shaped,
strongly-correlated geometry (driven by the MGP shrinkage prior's
scale-changing-across-sweeps structure), and none has produced a
material efficiency gain. That convergence across independently-designed
mechanisms is itself informative: this specific geometry appears
genuinely resistant to local/smooth correction methods, not merely
under-engineered in any one of the three attempts.

## Decision

Per the proposal's own stated sequencing ("Test 0 and Test 1 must both
be run, and both must clear their bars, before Tier 1 is built"): Tier 1
(the species/site-indexed neural upgrade) is **not built**. This closes
the tournament-winning proposal's core mechanism as tested -- a ninth
result in this general vein (eighth original plus this tournament
winner), falsified at the cheap-test stage exactly as the project's
discipline intends, before any network training investment.

## Explicit Non-Claims

- Does not claim the proposal's identifiability argument or theoretical
  correctness properties (§2 of the proposal) are wrong -- unbiasedness
  of the Stein control variate for any `phi` remains a theorem,
  independent of this result. Only the *variance-reduction* premise
  (always the proposal's own stated empirical burden, not its
  correctness) is falsified here.
- Does not claim a larger-scale or longer-chain test would necessarily
  agree -- this was run at a moderate, locally-tractable scale (`60`
  sites, `15` species, `3` factors, `4000` retained sweeps), smaller
  than real production HMSC models. The tight bootstrap CI suggests this
  is a real effect at this scale, not sampling noise, but scale
  sensitivity was not separately tested.
- Does not claim Tier 1 (the neural, richer-basis upgrade) would
  necessarily fail if built anyway -- only that the proposal's own
  pre-specified promotion bar was not met, and per its own sequencing
  discipline, that is sufficient reason not to proceed.
