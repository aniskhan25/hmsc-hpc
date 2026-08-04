# Amortized Neural-HMSC Implementation Roadmap

> **Status (2026-08-01): two branches closed, one active pivot in
> preregistration.** `feature/neural-hmsc` and `feature/generative-neural-hmsc`
> are both closed. Neither delivered a neural replacement, or summary-level
> near-equivalent, of HMSC/MCMC. Qualified Python MCMC (`pyhmsc`) remains the
> statistical and structural reference and required fallback. The only
> currently active neural work is `feature/neural-transport-hmsc`
> (Milestones 78-82 below), which no longer attempts to *replace* the HMSC
> posterior — it attempts to accelerate an unchanged, exact, Metropolis-
> corrected sampler via a neural warm start and transport. It is preregistered
> but unimplemented.
>
> A candidate alternative/companion approach — amortized neural importance
> sampling over identifiable HMSC summaries — was proposed and fully run
> (`docs/neural_hmsc_importance_sampling_roadmap.md`,
> preregistered in
> `docs/neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md`).
> **It is closed (2026-08-04): every Fixed Validation Gate failed** (ESS
> ratio `0.0005`, Pareto `k̂` `1.265`, zero interval overlap with MCMC — see
> `docs/neural_hmsc_importance_sampling_v0_1_fixed_validation_terminal_result_2026-08-04.md`).
> The failure was traced to a correctness mechanism (one-shot self-
> normalized importance sampling) that requires the trained proposal to be
> globally accurate at a fixed draw budget, which it was not.
>
> A redesigned successor —
> attention-conditioned flow matching used as a Metropolis-corrected HMC
> transport rather than an importance-sampling proposal, so correctness no
> longer depends on the proposal being globally right in one shot — is
> preregistered in
> `docs/neural_hmsc_flow_transport_v0_1_preregistration_2026-08-04.md`. No
> implementation is authorized and no seed has been opened.
>
> This document was rewritten on 2026-08-01 to replace a 5,367-line
> append-only log with a closure summary. The full day-by-day history (every
> milestone, negative result, and preregistration) remains available via git
> history and the ~150 dated reports in `docs/`; see the Document Index below.

This roadmap describes the staged plan for the first deep learning research
direction selected from `docs/deep_learning_jsdm_directions.md`:

```text
Amortized Neural-HMSC posterior inference
```

The goal was never to replace HMSC with a black-box neural predictor. The goal
was to train a neural inference engine that could approximate HMSC-shaped
posterior quantities much faster than repeated MCMC runs, while preserving the
parameters and summaries that make HMSC scientifically useful.

## Research Question

Can a neural model learn to map compiled HMSC data artifacts to calibrated
posterior distributions over HMSC-like parameters?

```text
(Y, X, traits, phylogeny, study design, random levels)
    -> neural inference model
    -> approximate samples for Beta, Gamma, Eta, Lambda, Sigma
    -> existing pyhmsc summaries, predictions, PPCs, diagnostics
```

The first implementation targeted a narrow, testable subset (fixed-effect
Beta), with traits, random effects, latent associations, and spatial
structure intended to follow only once that subset was qualified.

## Expected Outcome and Meaning of MCMC Equivalence

The neural method is amortized approximate inference. It does not reproduce
the MCMC algorithm, finite-chain draws, or exact Bayesian posterior. Four
claims must not be collapsed into one:

1. **Interface equivalence** — neural output uses the existing HDF5 schema and
   can be consumed by `HmscFit` summaries and prediction APIs. Achieved for the
   supported fixed-effect `Beta` path.
2. **Operational equivalence** — a pretrained checkpoint accepts the same
   supported compiled model boundary, emits the same named parameter families,
   and provides materially faster inference with explicit compatibility
   rejection outside its scope. Close for fixed effects only.
3. **Summary-level near-equivalence** — predeclared posterior and predictive
   summaries remain within quantitative tolerances of qualified MCMC over
   independent simulations and real-data diagnostics, earned separately per
   model family. **Not established for any family** (see Final Status below).
4. **Joint-posterior equivalence** — matching posterior dependence,
   multimodality, latent-factor uncertainty, and all derived HMSC semantics.
   Not promised by any architecture tried, and never a v0.1 goal.

The frozen thresholds for a future fixed-effect summary-level near-equivalence
decision, for reference by any future attempt:

- posterior-mean correlation with qualified MCMC at least `0.95`, truth RMSE no
  more than `1.10`x the MCMC truth RMSE on simulations;
- 95% SBC coverage between `0.925` and `0.975`, normalized-rank mean and
  variance error no greater than `0.025` each;
- median MCMC/neural marginal interval-width ratio between `0.80` and `1.25`,
  median 95% interval overlap at least `0.80`;
- held-out proper-score ratios no greater than `1.05` relative to qualified
  MCMC on every declared real-data benchmark;
- inference-only speedup at least `10x`, reported with training cost and
  amortization break-even.

These thresholds must be frozen before the qualifying evaluation and may not be
weakened after observing outcomes. **No attempt has met this bar.** Big
Spatial neural/MCMC proper-score ratios remained about `1.079`/`1.073`, and the
measured 95% coefficient-interval overlap was `0.1648` despite useful
posterior-mean correlation — i.e., point estimates were usable, calibrated
uncertainty was not.

## Non-Goals

- Do not build a generic neural SDM as the primary contribution.
- Do not remove or weaken the existing Gibbs sampler path.
- Do not claim exact Bayesian equivalence to HMSC MCMC.
- Do not make neural predictions the only validation target.
- Do not target raw, rotationally non-identifiable `Eta`/`Lambda` coordinates
  directly as a posterior parameterization (added after generative iid v1;
  see Root Causes).
- Do not substitute post-hoc calibration (scale, router, selector) for a
  representation change after a family has already failed once (added after
  the Milestone 12 calibration saga; see Root Causes).

## Final Status by Branch

| Branch | Scope attempted | Outcome |
|---|---|---|
| `feature/neural-hmsc` (2026-06-26 → 07-27) | Amortized posterior for fixed-effect Beta; later traits (M53/53A), variable-design generalization (M54), learned covariance (M56), joint Student-t posterior (M57) | Only a bounded fixed-effect probit surrogate (`neural_hmsc_v0_1`) and a variable-shape probit surrogate (`neural_hmsc_variable_probit_v1`) qualified for predictive-only use. Trait-Gamma, variable-design v2.1, covariance overlay, and joint Student-t all reached **terminal failure**. Closed per `docs/neural_hmsc_branch_closure_audit_2026-07-27.md`. |
| `feature/generative-neural-hmsc` (2026-07-27 → 08-01) | Structured fixed-effect + iid latent-factor ("generative iid") posterior, two representations | v1 (raw joint Gaussian over Eta/Lambda): trained but structurally collapsed — behaved like its no-latent ablation, association truth correlation ≈ 0. v2 (O(2)-orbit + Student-t + IWAE): never produced a finite gradient or a training checkpoint. Closed per `docs/generative_neural_hmsc_branch_closure_audit_2026-08-01.md`. |
| `feature/neural-transport-hmsc` (2026-08-01 →, current HEAD) | Neural warm-start + affine transport wrapped around an exact, Metropolis-corrected HMC/Gibbs sampler (the network accelerates mixing; it does not define the posterior) | Preregistered (Milestone 79 below); **no implementation exists yet**. |

None of this work has merged to `main`.

## What Is Supported Today

- `neural_hmsc_v0_1`: fixed-shape probit surrogate (40 sites, 75 species, 2
  coefficients), marginal-only, predictive-only deployment boundary.
- `neural_hmsc_variable_probit_v1`: bounded variable-shape probit surrogate
  (12-48 sites, 2-10 species), marginal-only.
- A manifest-backed predictive-only affine ensemble for two named real
  datasets (Whittaker, Big Spatial).

None of this is a joint posterior, structural HMSC, or an MCMC replacement.
Users requiring traits, phylogeny, iid/spatial latent effects, or species
associations must use qualified Python MCMC. Unsupported neural inputs must
reject or use an explicit MCMC fallback — they must never silently return
fixed-effect neural posterior semantics.

## Root Causes (why no attempt qualified as a replacement)

1. **Identifiability.** Raw `Eta`/`Lambda` latent factors are rotationally
   non-identifiable. Generative iid v1 parameterized a posterior directly over
   them and collapsed rather than learned structure.
2. **Calibration cannot substitute for missing generative structure.**
   Milestone 12 alone spent roughly 2,000 lines and several weeks on post-hoc
   calibration heads (IRLS/Laplace anchors, rank-aware scaling, OOD inflation,
   router/selector logic) attempting to fix a representation that structurally
   lacked HMSC's generative form. Selectors kept choosing the unchanged
   baseline even as candidate diagnostics looked better in isolation. Verbatim
   self-diagnosis at the time: "Local correction was asked to solve global
   posterior structure."
3. **Numerical fragility increased with representational sophistication.**
   The more statistically careful generative-iid-v2 redesign (O(2)-orbit +
   Student-t + IWAE) never finished a single training run
   (`FloatingPointError: non-finite v2 gradient`) — no checkpoint was ever
   produced.
4. **Ambition outran validation.** Trait, spatial, and covariance milestones
   were opened before the simple fixed-effect case was fully qualified,
   compounding failures across an increasingly complex stack.
5. **Real-data proper scores never favored the neural surrogate.** MCMC beat
   the neural approximation on Brier/log-loss in every reported real-data
   comparison (Whittaker, Big Spatial, multiple seeds).

## Active Milestones: Neural-Transport HMSC (frozen, in force)

The remainder of this section is the frozen, currently-in-force milestone
text for the active pivot. It is preserved verbatim from the prior version of
this document — do not edit without a corresponding update to the
preregistration and to `tests/test_neural_transport_hmsc_go_no_go.py` and
`tests/test_neural_transport_hmsc_preregistration.py`, which assert exact
substrings of it.

78. Conduct a bounded no-seed go/no-go review for any future generative family.
    Status: complete, reviewed, and accepted with a scoped pivot. Do not build
    a third standalone amortized posterior. Proceed only to preregistration for
    `neural_transport_hmsc_iid_probit_v0_1`: a neural warm start and frozen
    data-conditioned affine transport around the existing corrected HMC/Gibbs
    target. The network may improve initialization and geometry but may not
    define the accepted posterior.

    The decision is recorded in
    `docs/neural_transport_hmsc_go_no_go_2026-08-01.md`, SHA-256
    `135adb8b2614d75f1aab17f2fbe0d2d379b9c971aec62e2fbfa5968acb6fc887`.
    The first scope is fixed at probit, two covariates, 40 sites, 12 species,
    two latent factors, and one iid site-level random intercept. Exact posterior
    parity is a prerequisite to scoring time-to-convergence or ESS/second. The
    identity transport, warm-start-only path, and ordinary Python MCMC are
    mandatory controls.

    The acceptance record is
    `docs/neural_transport_hmsc_milestone_78_acceptance_2026-08-01.md`, SHA-256
    `85940ebda51bbb3e4892f931c9d3beec041afd1c80ccebe4ae35bdf072174f61`.
    The new branch was created directly from clean accepted commit
    `253e7802642192b0d72427b461bf9fc9cc30fa99`.

79. Preregister Neural-Transport HMSC on a new branch.
    Status: complete on `feature/neural-transport-hmsc`; no implementation or
    simulation generation occurred. The complete preregistration is
    `docs/neural_transport_hmsc_iid_probit_v0_1_preregistration_2026-08-01.md`,
    SHA-256
    `6badb6391af537ec4d8886d08e76ef6e000766f492d333628cf1441db165ec89`.
    The unopened seed audit is
    `docs/neural_transport_hmsc_iid_probit_v0_1_seed_audit_2026-08-01.json.md`,
    SHA-256
    `cf876a599ce93ed807dc8c939b7c3fca4b6168f716c71bc94d03fdeb0b227330`.

    The preregistration freezes the native HMSC prior-predictive law, target and
    kernel composition, two-stream DeepSets encoder, deterministic rank-two
    warm start, positive affine transport, exact Jacobian, supervised robust
    center/scale objective, four controls, MCMC settings, 18-cell factorial,
    exactness and efficiency gates, artifact semantics, fallbacks, and stop
    rules. Fresh 711M-717M, 719M, and 791M-792M roles remain sealed. Retired
    511M-515M remains forbidden.

80. Implement the ordinary-fixture transport kernel.
    Status: pending separate implementation authorization. Extract the reusable
    HMC target/state adapter, then implement the frozen simulator, context
    encoder, warm start, positive affine bijector, transformed corrected HMC,
    artifact schema, and explicit Gibbs fallback using only ordinary fixtures
    below one million. All prior-law, target/Jacobian, identity,
    finite-gradient, stationary-moment, permutation, compatibility, fallback,
    checkpoint, and immutable-regression tests must pass before a disposable
    seed is considered. No seed or scheduler is authorized by Milestone 79.

81. Run fresh disposable exactness and efficiency qualification.
    Status: blocked by Milestones 79-80. Compare ordinary Python MCMC,
    warm-start-only MCMC, and corrected neural-transport HMC/Gibbs. Every
    posterior-parity gate must pass before scoring the proposed 25% reduction
    in time to convergence and 1.25x median ESS/second target.

82. Run fixed validation and bounded real-data confirmation.
    Status: blocked by Milestone 81. Open fixed validation only after a complete
    disposable pass. Real ecological outcomes are last and may evaluate the
    frozen transport but may not train or select it. Traits, phylogeny, spatial
    effects, broader likelihoods, and variable shapes remain out of scope.

### Active Stop Rules

- A failed candidate family may receive one representation-level redesign and
  one fresh independent evaluation. A second failure pauses the family.
- Identity fallback counts as safety, not improvement.
- Real ecological outcomes may evaluate a frozen candidate but may not train or
  select target-specific movement.
- No new five-seed LUMI comparison follows a failed local or compact gate.
- Post-hoc scale, cap, router, and selector changes cannot substitute for a
  representation change after repeated failures.
- Every active step must end in a frozen artifact, a qualified capability, or a
  documented negative result; experiment plumbing alone is not a milestone.

## Testing Strategy

Unit tests cover generated dataset shapes/metadata, posterior head output
shapes, posterior sample writer/loader compatibility, permutation
invariance/equivariance, and calibration math. Integration tests cover a tiny
train/infer loop, `HmscFit` readability of neural posterior samples, and
benchmark script output. Slow tests cover simulated fixed-effect recovery
across seeds, MCMC comparison on small datasets, and (where implemented) iid
and spatial recovery.

## Evaluation Metrics

Posterior parameter metrics: posterior mean RMSE against truth and against
MCMC mean, interval coverage of truth, interval width ratio against MCMC, SBC
rank diagnostics. Predictive metrics: held-out log likelihood,
distribution-appropriate RMSE/classification metrics, species and site PPC
coverage, occurrence calibration curves. Latent/random-effect metrics:
recovery of `Eta @ Lambda`, recovery of `Lambda.T @ Lambda`, association sign
probability agreement, residual spatial autocorrelation. Operational metrics:
training time, inference time per dataset, memory usage, speedup over the
MCMC baseline.

## Document Index

Full day-by-day history lives in git and in dated `docs/` reports, kept as
negative-evidence/reusable-infrastructure records per the project's retention
policy (nothing is deleted; failed representations are sealed against retry).
Representative entry points:

- Closure audits: `neural_hmsc_branch_closure_audit_2026-07-27.md`,
  `generative_neural_hmsc_branch_closure_audit_2026-08-01.md`.
- Terminal failures: `neural_hmsc_trait_gamma_m53a_terminal_result_2026-07-22.md`,
  `neural_hmsc_m54_v2_1_terminal_result_2026-07-23.md`,
  `neural_hmsc_m56_fixed_validation_terminal_result_2026-07-24.md`,
  `neural_hmsc_m57_fixed_validation_terminal_result_2026-07-26.md`,
  `generative_neural_hmsc_iid_v1_502m_failure_2026-07-30.md`,
  `generative_neural_hmsc_iid_v2_final_disposable_failure_2026-08-01.md`,
  `neural_hmsc_importance_sampling_v0_1_fixed_validation_terminal_result_2026-08-04.md`.
- Real-data comparator evidence: `neural_hmsc_whittaker_validation_2026-06-29.md`,
  `neural_hmsc_big_spatial_transfer_validation_2026-07-01.md`.
- Release/qualification records: `neural_hmsc_v0_1_release.md`,
  `neural_hmsc_variable_shape_probit_v1.md`, `neural_hmsc_benchmark_protocol.md`.
- Active pivot: `neural_transport_hmsc_go_no_go_2026-08-01.md`,
  `neural_transport_hmsc_iid_probit_v0_1_preregistration_2026-08-01.md`.
- Closed alternative (importance sampling): `neural_hmsc_importance_sampling_roadmap.md`,
  preregistered at `neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md`,
  closed at `neural_hmsc_importance_sampling_v0_1_fixed_validation_terminal_result_2026-08-04.md`.
- Proposed successor (flow transport): `neural_hmsc_flow_transport_v0_1_preregistration_2026-08-04.md`.
