# ILRE-v2 (Local Neural Ratio Estimation): Cheap First Test Result

Date: 2026-10-01

Proposal: ILRE-v2, tournament runner-up (score 16),
`docs/neural_zero_variance_control_functionals_proposal_2026-09-30.md`'s
provenance section.

Decision: **falsified** -- do not build the classifier-based ratio
estimator.

## Scope

Chosen as a follow-up to the tournament-winning proposal's falsified
Tier-0 control variate, specifically because ILRE-v2 is not a *local*
correction (unlike the three mechanisms -- exact HMC, mass-matrix
preconditioning, Stein control variate -- that have now all failed on
the same funnel-shaped Eta/Lambda geometry): it evaluates a proposal
*globally* via importance weights against the exact target.

Ran ILRE-v2's own specified zero-training cheap test via
`examples/run_eta_lambda_nre_ratio_overlap_test.py`: build a closed-form
Gaussian product proposal `q(Eta,Lambda) = q_Eta(Eta) * q_Lambda(Lambda)`
by freezing the exact conditional Gaussians after ~2 alternating
micro-draws from a cold start (mean/precision recovered via automatic
differentiation of the already-validated, unmodified
`eta_lambda_exact_conditional_log_target` oracle -- exactly quadratic in
each argument given the other fixed, so autodiff gives the exact
closed form with no hand-derived conjugate-Gaussian algebra). Drew
`K=5000` candidates from `q` per context, computed exact self-normalized
importance weights against the oracle's exact log-density (no learned
approximation anywhere), across `10` held-out contexts (`n_sites=24,
n_species=12, nf=2`). No preregistration, no ledger seeds (seed
`98000001`).

## Result

| Quantity | Median | Range across 10 contexts |
|---|---|---|
| ESS/K | `0.0213%` | `0.0200%` - `0.0327%` |
| `q`'s log-density gap vs. gold-standard HMC | `-233.6` nats | `-101.8` to `-378.6` |
| naive random-baseline gap vs. gold-standard | `-649.3` nats | `-491.2` to `-980.9` |

Per ILRE-v2's own falsification bar (median ESS/K `< 0.1%`), this is
**falsified**, consistently across all 10 contexts (tight range, not one
outlier driving the result).

## Interpretation: a genuinely different failure signature from diffusion

Unlike the closed diffusion-SBI result (where draws were statistically
*indistinguishable* from random noise, median gap `-324` vs. baseline's
`-305` nats), `q` here carries real information -- consistently about
`3x` closer to the gold-standard's typical set than the naive baseline
(`-233.6` vs. `-649.3` nats). The proposal is not uninformative; it is
a closed-form, cheap, exact-conditional-based Gaussian that genuinely
captures real structure about the target.

The failure is specifically that **raw importance-sampling efficiency
collapses in this dimensionality regardless of how good the proposal
is in an aggregate sense** -- `ESS/K ~ 0.02%` means roughly `1` in
`5000` draws carries essentially all the weight, the classic
curse-of-dimensionality signature of importance sampling (weight
variance grows, in the worst case, exponentially with the KL divergence
between proposal and target, and even a "pretty good" proposal's
residual per-dimension mismatch compounds multiplicatively across
~`70` dimensions here, `eta_dim=48 + lambda_dim=24`). This is the same
underlying phenomenon, now directly confirmed for a *cheap closed-form*
proposal, that gave the closed independence-M-H attempts `0%`
acceptance with a *trained* proposal -- reinforcing that the obstacle is
dimensionality/geometry itself, not proposal quality in either case.

## Decision

Per ILRE-v2's own test design ("only if ESS/K is non-negligible... does
building and training the actual classifier become justified"): the
classifier-based ratio estimator is **not built**. A learned ratio
estimator on top of this same `q` could not fix a fundamental
proposal/target overlap problem at this scale -- the classifier can only
ever re-weight samples `q` actually produces, and at `ESS/K ~ 0.02%`
there is essentially nothing informative in the sample set to
re-weight.

This is the tenth negative/falsified result in the neural-HMSC line
overall, and the second this session to directly confirm (for a
different mechanism than independence-M-H) that raw proposal/target
overlap, not proposal sophistication, is the binding constraint at this
problem's dimensionality.

## Explicit Non-Claims

- Does not test whether a *much better* proposal `q` (e.g., a full
  short MCMC run, or a trained generative model as `q` instead of a
  frozen 2-step Gaussian) would clear the bar -- only that the cheapest,
  specified version does not, by a wide margin (`500x` short of the
  `0.1%` threshold).
- Does not claim SIR/importance-sampling-based methods can never work
  for this block -- only that this specific cheap proposal construction
  does not provide adequate overlap, consistent with (not independently
  proving) the general curse-of-dimensionality explanation.
- Does not revisit or reopen any sealed seed-ledger block -- all seeds
  used here are non-ledger (`98000001`+).
