# Eta/Lambda Joint-Proposal Milestone 1a: Exact Conditional Oracle Complete

Date: 2026-09-08

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `milestone_1a_oracle_validated`

## Scope

Implements and validates the exact conditional log-target oracle named as
a prerequisite in
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_preregistration_2026-09-07.md`'s
Milestone 1a section:
`pyhmsc.neural.eta_lambda_oracle.eta_lambda_exact_conditional_log_target`,
evaluating the unnormalized joint conditional
`log p(Eta, Lambda | Beta, Z, AlphaInd, Psi, Delta, X, Y)` for this
protocol's frozen scope (fixed effects `~ x1 + x2`, one `spatial_full`
random level, probit response). Purely classical/mathematical -- no
neural network anywhere in this milestone. Uses only non-ledger,
below-one-million seeds; no seed from the sealed `840M` block is opened.

## Derivation

Built directly from the same generative structure HMSC's own classical
conjugate Gibbs updates are constructed from (not independently guessed,
and not reusing the closed `generative-neural-hmsc` protocol's
`exact_model_log_joint`, which targets a materially simpler iid-Eta,
single-scale-Lambda model):

- **Likelihood**: given `Z` (the Albert-Chib probit latent variable), the
  model is Gaussian: `Z = X @ Beta + Eta @ Lambda + noise`, `noise ~
  N(0, 1/iD)`, `iD = Yo * sigma^-2` (`hmsc/updaters/updateZ.py`). `sigma`
  is fixed at `1` for probit (`hmsc/updaters/updateSigma.py`'s
  `indVarSigma` flag), so `iD == Yo` for this scope's fully-observed data.
- **Eta's prior**: independent per factor column `h`: `Eta[:, h] ~
  N(0, Wg[AlphaInd[h]])`, using the same `iWg`/`detWg` precision/
  log-determinant convention `hmsc/updaters/updateAlpha.py`'s `"Full"`
  branch itself uses for its own categorical log-likelihood over the
  alpha grid.
- **Lambda's prior**: the Dunson/Legramanti multiplicative-gamma-process
  shrinkage prior, `Lambda[h, j] ~ N(0, 1 / (Psi[h, j] *
  cumprod(Delta)[h]))`, matching
  `hmsc/updaters/updateBetaLambda.py`'s `LambdaPriorPrec` construction
  exactly.

## Validation

`tests/test_neural_hmsc_eta_lambda_oracle.py`, three ordinary-fixture
tests, all passing reliably (confirmed on two independent full runs,
`76.87s` and `116.50s`):

1. **`test_eta_given_lambda_matches_classical_conjugate_update`**: holds
   `Lambda` (and every other block) fixed at a concrete value, draws
   `3000` samples directly from HMSC's real `updateEta` (never reimplemented
   or copied into the test), and compares their empirical mean/covariance
   against the Gaussian implied by the oracle's own log-target at that same
   fixed point -- derived via a finite-difference gradient and Hessian, not
   by re-deriving `updateEta`'s own posterior-mean/precision formulas. Max
   absolute mean difference `0.029`-`0.15` range (test tolerance `0.15`);
   relative covariance difference `3.66%` (test tolerance `15%`), both
   comfortably inside Monte Carlo noise for `3000` draws of a `12`-dimensional
   Gaussian.
2. **`test_beta_lambda_given_eta_matches_classical_conjugate_update`**:
   `updateBetaLambda` draws `Beta` and `Lambda` jointly and never holds
   `Beta` fixed, so this test compares against the full joint `(Beta,
   Lambda)` distribution instead of a `Beta`-fixed conditional -- combining
   the oracle's likelihood + Lambda-prior terms with Beta's own prior
   (`Beta[:, j] ~ N(Gamma @ T[:, j], iV^-1)`, matching
   `hmsc/updaters/updateGammaV.py`'s convention, added only for this
   validation, not part of the frozen oracle itself since Beta is always
   "given" from the Milestone 1b joint move's perspective). Max absolute
   mean difference `0.014`, relative covariance difference `3.25%`.
3. **`test_log_target_is_finite_and_shape_correct`**: basic batch-shape and
   finiteness smoke check.

Neither empirical check reuses or copies HMSC's own `mu0`/`iUEta`
(Eta) or `A`/`iU` (Beta+Lambda) posterior-parameter formulas into the test
or the oracle -- the oracle's log-target is derived independently from the
generative model, and TensorFlow's/NumPy's own finite-difference machinery
extracts its implied Gaussian, so a match is real evidence of correctness,
not circular confirmation of a shared bug.

## Conclusion

`milestone_1a_oracle_validated`. Per the preregistration's stop rules,
Milestone 1b (encoder, flow-matching vector field, and Metropolis-Hastings
joint-move machinery) was blocked until this passed. It has now passed,
under a separate authorization decision to proceed. Milestone 1b's
ordinary-fixture implementation (non-ledger seeds only, per that
milestone's own disposable-gate discipline) is the next step.
