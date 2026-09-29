# Amortized Mass-Matrix Preconditioning for HMC: Cheap Diagnostic Result

Date: 2026-09-29

## Purpose

Before scoping any preregistration or training any network, test the
premise behind a proposed new idea directly: is `eta_lambda_hmc_v0_1`'s
193x efficiency shortfall (vs. the required `0.361` ESS/sec,
`docs/neural_hmsc_eta_lambda_hmc_v0_1_fixed_validation_plan_2026-09-20.md`)
substantially explained by poor conditioning from the `Lambda`
multiplicative-gamma-process shrinkage prior (`Lambda[h,j]`'s prior
precision `Psi[h,j] * cumprod(Delta)[h]`, which varies by >20x across
factors under HMSC's real default hyperparameters `nu=3, a1=2, a2=3`)?
If so, even a **non-learned, hand-derived diagonal mass matrix** built
directly from that known closed-form structure should show a
substantial efficiency gain over the identity mass matrix
`eta_lambda_hmc_v0_1` used -- no training required to test this.

Matches this project's established "Milestone 0" discipline (measure
the premise cheaply before committing to a protocol). No
preregistration, no ledger seeds (seed `90000001`, well below any real
seed-ledger prefix), no neural network. Reuses
`neural_hmsc_eta_lambda_hmc_v0_1`'s own already-validated, unmodified
`oracle_hmc_target_log_prob_fn` and the exact conditional oracle --
that protocol is closed, and nothing in `eta_lambda_hmc.py` or
`eta_lambda_oracle.py` was modified.

## Method

Synthetic non-ledger fixture (`n_sites=48, n_species=30, nf=4`,
`float64`), `Delta`/`Psi` drawn from HMSC's real default shrinkage
prior (`Delta[0] ~ Gamma(2,1)`, `Delta[h>0] ~ Gamma(3,1)`, `Psi ~
Gamma(1.5, 1.5)`), `Eta`'s spatial prior left at identity (this
fixture's simplification -- no analogous closed-form anisotropy
exploited there). Ran the identical target twice with
`tfp.experimental.mcmc.PreconditionedHamiltonianMonteCarlo` (a drop-in
superset of the `HamiltonianMonteCarlo` class `eta_lambda_hmc_v0_1`
actually used -- TFP 0.25.0 doesn't expose `momentum_distribution` on
the non-experimental class), `DualAveragingStepSizeAdaptation`
wrapping both, `1000` burn-in + `2000` sampling steps, `8` chains,
`10` leapfrog steps, identical everywhere except the momentum
distribution:

- **Baseline**: `momentum_distribution=None` (identity mass, matching
  `eta_lambda_hmc_v0_1`'s actual setup).
- **Preconditioned**: diagonal mass = `1.0` for every `Eta` coordinate,
  `Psi[h,j] * tau[h]` for every `Lambda[h,j]` coordinate (the exact
  analytic prior precision -- the theoretical best case for a
  *diagonal, prior-only* preconditioner; a trained network conditioned
  on the same inputs could not systematically beat this by much, since
  it already uses the true closed-form structure exactly).

Sanity check: the preconditioned run's empirical `Lambda` sample
variance per factor (`[0.96, 0.32, 0.14, 0.04]`) is the same order of
magnitude and shows the same decreasing-with-shrinkage pattern as the
analytic prior-only prediction (`[1.88, 0.88, 0.09, 0.05]`) -- the
diagnostic's mechanics are trustworthy.

## Result

| Metric | Baseline | Preconditioned | Ratio |
|---|---|---|---|
| Acceptance rate | 0.809 | 0.811 | -- |
| Final adapted step size | 0.0493 | 0.0470 | -- |
| Whitened ESJD (all 312 dims) | 64.50 | 41.51 | 0.644x (worse) |
| ESS/sec (Lambda-block scalar summary) | 97.60 | 126.00 | **1.29x** |

Acceptance rates and adapted step sizes are nearly identical between
runs, so the comparison isn't confounded by the step-size adapter
converging to very different regimes. The two efficiency metrics
disagree in direction: whitened ESJD (summed across all 312
dimensions, `Eta` and `Lambda` together) gets *worse*; ESS/sec on a
`Lambda`-focused scalar (the block the preconditioner actually targets)
gets modestly *better*. The `Lambda`-focused metric is the more
relevant one for this hypothesis and is trusted here -- but even taking
the more favorable reading, the improvement is **~1.3x**.

## Decision

**Does not support proceeding to a full preregistration.** The premise
was that shrinkage-driven conditioning is a major contributor to the
193x gap; this diagnostic used the *exact* closed-form prior-precision
structure (not an approximation a network would have to learn) and
still only recovered ~1.3x. Since this is close to a ceiling on what
diagonal, prior-only preconditioning of `Lambda` alone could plausibly
achieve, an amortized/learned version of the same idea has no
plausible path to closing anywhere near a 193x gap on its own. Per this
project's own "measure cheaply before committing" discipline, this
closes the "amortized mass-matrix preconditioning" idea at the
diagnostic stage -- no preregistration, no seed ledger opened, no
network trained.

## What this does and doesn't rule out

- Does not rule out preconditioning combined with `Eta`'s own
  (unexploited-here) spatial-covariance anisotropy, or a full
  Riemannian-metric (non-diagonal, state-dependent-within-trajectory)
  treatment -- both are higher-implementation-risk escalations this
  diagnostic didn't test, and neither seems justified by how small the
  diagonal-only effect was.
- Does not identify what the other ~150x+ of the original gap is
  actually coming from -- possibly per-step computational cost
  (leapfrog re-evaluating expensive quantities), not sampling
  inefficiency at all; this diagnostic only measured statistical
  efficiency (ESS/sec, controlling for wall-clock), not a decomposition
  of where `eta_lambda_hmc_v0_1`'s own wall-clock time went.
- Reconfirms the pattern from every prior result in this research line:
  targeted, low-risk fixes building on an already-correct mechanism
  (this diagnostic) are cheap to falsify and did get falsified quickly
  -- consistent with, not contradicting, the broader pattern of
  difficulty this whole neural-HMSC effort has hit.
