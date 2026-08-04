# Neural-HMSC Flow-Transport v0.1 Preregistration

Date: 2026-08-04

Protocol: `neural_hmsc_flow_transport_v0_1`

Decision: `preregister_flow_matching_transport_hmc_before_implementation`

## Authorization Boundary

This document preregisters Milestone 1 of a new candidate, superseding
`neural_hmsc_importance_sampling_v0_1` for the fixed-effect-only scope after
its terminal failure
(`docs/neural_hmsc_importance_sampling_v0_1_fixed_validation_terminal_result_2026-08-04.md`).
It does not authorize model implementation, simulator execution, MCMC
generation, scheduler submission, or opening any seed. No implementation
begins until this preregistration, its seed audit, and static seal tests
are hash-frozen in a clean commit, matching every prior protocol on this
branch.

## Scientific Question

Can an attention-conditioned continuous normalizing flow, trained by
conditional flow matching and used as a Metropolis-corrected HMC transport
(not as an importance-sampling proposal), produce a posterior for the
fixed-effect-only probit HMSC submodel that passes the Fixed Validation
Gates that a mean-pooling-encoder, autoregressive-flow, one-shot-SNIS
candidate (`neural_hmsc_importance_sampling_v0_1`) failed on all eight?

The candidate is successful only if it passes:

1. numerical, HMC-diagnostic, and posterior-parity gates; and
2. efficiency gates scored only after every parity gate passes.

Posterior parity without efficiency improvement is a documented negative
result, not a qualified feature (unchanged from every prior protocol).

## Claim If Successful

Success would support only this statement:

> A frozen attention-conditioned flow-matching bijector, used to transport
> Hamiltonian Monte Carlo with an exact Metropolis correction, produces a
> `Beta` posterior for a bounded 40-site, 75-species, fixed-effect-only
> probit HMSC submodel that is statistically indistinguishable from qualified
> Python MCMC on the frozen tolerances below, at a material efficiency gain.

It would not support: any claim about random effects, latent factors,
traits, phylogeny, or spatial structure (out of scope); a standalone
amortized posterior (the flow is a transport, never the accepted posterior);
or superiority to MCMC outside this exact bounded scope.

## Why This Design, Given What Just Failed

`neural_hmsc_importance_sampling_v0_1`'s fixed validation
(`docs/neural_hmsc_importance_sampling_v0_1_fixed_validation_terminal_result_2026-08-04.md`)
failed every gate. The two most severe numbers -- ESS ratio `0.0005` and
Pareto `k̂` `1.265` -- mean the self-normalized importance weights collapsed:
the trained flow's proposal was far enough from the true posterior that
one-shot reweighting of a fixed draw set could not correct it. Point
estimates retained real signal (posterior-mean correlation `0.848`); the
joint/uncertainty structure did not (median interval overlap `0.0`, SBC
coverage `0.010`).

Three changes, each addressing a specific piece of that evidence:

1. **Attention-based (Set Transformer) encoder, replacing mean-pooling
   DeepSets.** Mean pooling collapses all per-site and per-species
   information into a single averaged vector before the flow ever sees it.
   This is the most direct candidate explanation for weak context-
   conditioning: point estimates transferred (some information got through)
   while distributional shape did not (not enough of it did).
2. **Conditional flow matching, replacing the 4-step masked autoregressive
   flow.** Not chosen for novelty: flow matching's training objective is a
   direct vector-field regression with no autoregressive ordering
   dependency, which is easier to optimize reliably under conditioning than
   an autoregressive flow's density objective. SBI-specific work (Dax et
   al., "Flow Matching for Scalable Simulation-Based Inference", NeurIPS
   2023) reports better calibration than normalizing-flow NPE on comparable
   benchmarks -- calibration is exactly where the prior candidate failed
   most severely.
3. **Metropolis-corrected HMC transport, replacing one-shot SNIS.** This is
   the change that most directly targets *why* the prior candidate failed
   rather than only *how well*: one-shot SNIS requires the proposal to be
   globally close to the target at a fixed draw budget, or the estimator
   collapses exactly as measured. HMC transport (Hoffman et al., "NeuTra-
   lizing Bad Geometry in Hamiltonian Monte Carlo Using Neural Transport",
   2019) needs the transport to be merely *helpful*, not *sufficient*:
   correctness comes from the Metropolis accept/reject step against the
   exact target, evaluated via the ordinary change-of-variables formula. A
   poor transport lowers acceptance and slows mixing; it cannot produce a
   silently wrong posterior, and it does not require evaluating any
   separately-normalized flow density -- only the transport's forward map
   and its exact log-determinant-Jacobian, both available from the same
   continuous-flow machinery used for sampling.

This combines three changes into one redesign rather than three sequential
single-variable tests, which is a deliberate tradeoff (see Non-Goals and
Stop Rules): the failure mode just measured is reasonably well localized
(weak conditioning; a correctness mechanism that cannot degrade gracefully),
and this project's "one permitted redesign per family" discipline favors one
decisive attempt over three more incremental ones after a clear terminal
result.

## Non-Goals

- Do not change the model scope from `neural_hmsc_importance_sampling_v0_1`'s
  (fixed-effect-only, no random effects, no latent factors, no traits, no
  phylogeny, no spatial structure). Holding scope fixed isolates the effect
  of the mechanism redesign and keeps this result directly comparable to the
  closed M1 result on identical data-generating settings.
- Do not weaken any Fixed Validation Gate threshold relative to
  `neural_hmsc_importance_sampling_v0_1` -- the same bars apply verbatim
  (see Fixed Validation Gates below), since the simulator, factorial, and
  `native_gibbs` reference are frozen identical to that protocol.
- Do not attribute a pass or fail to any single one of the three changed
  components in isolation; this is one combined redesign, evaluated as one
  candidate.
- Do not reopen or reuse any seed from `neural_hmsc_importance_sampling_v0_1`
  (`810M`-`813M`, closed) or any other protocol's sealed range.
- Do not build a general-purpose CNF/flow-matching library; the vector
  field, encoder, and integrator are frozen to the narrow scope below.

## Frozen Model Scope

Identical to `neural_hmsc_importance_sampling_v0_1`
(`docs/neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md`):

| Item | Frozen value |
|---|---|
| response | probit occurrence |
| sites | 40 |
| species | 75 |
| fixed covariates | `Intercept`, `x1`, `x2` (formula `~ x1 + x2`) |
| random levels | none |
| latent factors | none |
| trait design | none |
| numeric target dtype | float64 |
| unsupported | every scope not listed above |

## Frozen Generative Law, Simulation Factorial, and Statistical Target

Unchanged from `neural_hmsc_importance_sampling_v0_1`: the same
`simulate_fixed_effect_dataset` call (`beta_scale=0.75`), the same 9-cell
covariate-shift x prevalence factorial and concrete values fixed in
`examples/run_nis_hmsc_v0_1_disposable_gate.py` (`none`/`moderate`/`strong`
covariate shift; `rare`/`moderate`/`common` prevalence), and the same exact
oracle, `pyhmsc.neural.fixed_effect_probit_oracle.fixed_effect_exact_log_target`.
Reusing these unchanged is deliberate: it keeps the comparison to the closed
M1 result exact, not approximate.

## Frozen Candidate and Controls

Four algorithms are mandatory, mirroring
`neural_transport_hmsc_iid_probit_v0_1`'s control discipline:

| ID | Initialization | Transport | Purpose |
|---|---|---|---|
| `native_gibbs` | existing native initializer | disabled | statistical and operational baseline (identical to M1's reference) |
| `identity_hmc` | existing native initializer | identity bijector | isolates the benefit of HMC alone from the learned transport |
| `warm_start_only` | flow-pushforward mean, native HMC disabled | disabled | isolates initialization benefit from transport benefit |
| `flow_transport_hmc` | flow-pushforward mean | frozen flow-matching bijector | only promotion candidate |

All four target the frozen fixed-effect-only posterior exactly (no other
parameter block exists in this scope, so there is no Gibbs interleaving of
the kind `neural_transport_hmsc_iid_probit_v0_1` needed for `Eta`/`Lambda`/
`Gamma`/`iV` -- this scope's posterior is a pure HMC target). Because the
prior and likelihood are both independent across species given shared `X`,
the joint posterior factorizes exactly across the 75 species; all four
algorithms operate on the full flattened `(3, 75)` state at once rather than
per-species, matching how `native_gibbs` already updates all species
jointly via one conjugate step.

## Frozen Neural Representation

### Encoder: Set Transformer (Lee et al., 2019)

Replaces the DeepSets mean-pooling encoder used by
`neural_hmsc_importance_sampling_v0_1`.

- **Site tower**: per-site features (`x1`, `x2`, observed richness fraction)
  embedded by a two-layer width-64 `swish` MLP; 2 self-attention blocks (4
  heads, key/value dimension 64) over the site axis (permutation-
  equivariant); pooled to one global site-summary vector via Pooling by
  Multihead Attention (PMA) with 1 seed vector (permutation-invariant).
- **Species tower**: per-species features (observed prevalence, cross-moment
  with each covariate) embedded by a two-layer width-64 `swish` MLP; the
  global site-summary vector is concatenated onto every species embedding;
  2 self-attention blocks (4 heads, dimension 64) over the species axis
  (permutation-equivariant -- species may share information with each
  other, which mean-pooling could not represent at all).
- Output: one context vector per species, dimension 64. No IDs, positional
  embeddings, recurrence, dropout, or batch normalization.

### Flow: conditional flow matching (Lipman et al., 2023)

A time-conditioned vector field `v_theta(t, z, context)` over `R^3` (one
per species, sharing weights across species exactly as
`FixedEffectFlowProposal` did), parameterized by a three-layer width-64
`swish` MLP taking `(t, z, context)` as input.

- **Training** (rectified/linear conditional flow matching): for each
  teacher draw `x1` (a pooled `native_gibbs` `Beta` draw) and
  `x0 ~ Normal(0, I_3)`, `t ~ Uniform(0, 1)`, define
  `x_t = (1 - t) x0 + t x1` and regress
  `L = E[|| v_theta(t, x_t, context) - (x1 - x0) ||^2]` -- a direct
  regression loss, not a density objective, so training does not require
  the Jacobian machinery below at all.
- **Sampling**: integrate `dz/dt = v_theta(t, z, context)` forward from
  `z(0) ~ Normal(0, I_3)` to `z(1) = T_context(z(0))` via a fixed-step RK4
  solver (16 steps; frozen, no adaptive step-size control, for determinism).
- **Exact log-determinant-Jacobian**: for the HMC change-of-variables
  correction, jointly integrate the augmented ODE
  `d(log|det J|)/dt = tr(dv_theta/dz)` alongside `z(t)` (the instantaneous
  change-of-variables identity; Chen et al., "Neural Ordinary Differential
  Equations", 2018). The trace is computed exactly (not via a stochastic
  Hutchinson estimator), since the per-species dimension is only 3.

### Transport-HMC mechanics

For state `z` in the transformed space, the target log-density is
`log_target_z(z) = fixed_effect_exact_log_target(T_context(z)) + log|det J_{T_context}(z)|`.
HMC leapfrog steps and the Metropolis accept/reject operate on
`log_target_z`, so correctness holds with respect to the true `Beta`-space
target regardless of transport quality; `T_context` need not be, and is not
claimed to be, a normalized probability density in its own right.

Frozen HMC settings: 10 leapfrog steps; target acceptance `0.80`;
dual-averaging step-size adaptation during the first 80% of warmup only; no
adaptation after warmup.

## Frozen Training Objective

Reuses the same production-training corpus scale and teacher-MCMC settings
as `neural_hmsc_importance_sampling_v0_1` (72 contexts, `transient=40000,
thin=80, samples=500, chains=4`) -- already proven to reach the eligibility
bar (`72/72`) across this exact factorial. Frozen optimizer: Adam, 200
epochs, batch size 12 contexts, initial learning rate `1e-3` with cosine
decay to `1e-5`, global gradient-norm clip `5.0`. These optimizer values are
carried over from M1 as a starting point, not re-validated for this
different training objective; the disposable gate must reconfirm finite,
non-degenerate training before any production run, exactly as it did for
M1's `@tf.function` compilation fix.

## Frozen Seed Roles

A fresh, previously unused block (verified absent everywhere in this
repository before this preregistration). Does not overlap `511M-515M`
(retired), `711M-719M`/`791M-792M` (neural-transport-hmsc), or `810M-813M`
(closed, `neural_hmsc_importance_sampling_v0_1`).

| Role | Range | Status |
|---|---|---|
| disposable training contexts | `820000001-820000009` | sealed |
| disposable training teacher chains | `820100001-820100036` | sealed |
| production training contexts | `821000001-821000072` | sealed |
| production training teacher chains | `821100001-821100288` | sealed |
| fixed validation contexts | `822000001-822000027` | sealed |
| fixed validation teacher chains | `822100001-822100108` | sealed |
| reserved evaluation contexts | `823000001-823000027` | sealed |
| reserved evaluation teacher chains | `823100001-823100108` | sealed |
| flow network/shuffle | `820900001-820900002` | sealed |
| HMC momentum/warmup | `820900003-820900004` | sealed |

The full ledger, marked unopened, is
`docs/neural_hmsc_flow_transport_v0_1_seed_audit_2026-08-04.json.md`, sha256
`7c6bd336b98348277cdac062de0fdb0cef13385cdca0af7da048d84135405dbd`. No role
may borrow, replace, or recycle a seed from this or any other protocol's
range.

## Disposable Gate

Operational only, mirroring every prior protocol's gate. Must establish:
exact 9-cell corpus fingerprints (reused from M1's factorial, refingerprinted
under this protocol's own seeds); finite simulator, encoder, flow-matching
ODE integration (forward and augmented-divergence), and HMC transition
outputs at the declared shape; nonzero flow-matching optimizer movement;
checkpoint roundtrip; oracle-vs-Gibbs parity reused directly from M1 (the
oracle is unchanged, so M1's existing parity tests remain the authority --
this protocol adds only a new parity test for the augmented-ODE Jacobian
against a closed-form 3x3 case); and a forced-rejection fallback to
`native_gibbs`. No model, architecture, or gate-threshold selection from
disposable results.

## Fixed Validation Gates

Identical thresholds to `neural_hmsc_importance_sampling_v0_1`, evaluated on
27 fresh contexts from this protocol's own `822M` block, so the comparison
to the closed M1 result is direct:

- no non-finite transport, Jacobian, or HMC transition value;
- `native_gibbs` maximum split R-hat `<= 1.05` and minimum bulk ESS `>= 200`
  (control validity check, expected to reuse the same recalibrated setting
  that already passed `27/27` under M1);
- `flow_transport_hmc` post-warmup acceptance in `[0.50, 0.95]`;
- `Beta` posterior-mean correlation with `native_gibbs` `>= 0.95`;
- `Beta` truth RMSE no more than `1.10`x `native_gibbs`'s own truth RMSE;
- 95% SBC coverage in `[0.925, 0.975]`;
- median 95% interval overlap with `native_gibbs` `>= 0.80` (same Jaccard
  formula as M1: `pyhmsc.neural.importance_sampling.interval_overlap`);
- held-out Brier and log-loss ratio versus `native_gibbs` `<= 1.05` (scored
  on these 27 contexts themselves, same interpretation as M1's "held-out").

Efficiency gate, scored only after every gate above passes: median
`flow_transport_hmc` time-to-target-ESS `<= 0.75`x `native_gibbs`'s, and
`>= 1.10`x `identity_hmc`'s ESS/second (isolating the learned-transport
benefit from the generic HMC-vs-Gibbs benefit, mirroring
`neural_transport_hmsc_iid_probit_v0_1`'s efficiency-attribution structure).

## Reserved Evaluation Gate and Real-Data Confirmation

Unchanged in structure from every prior protocol: Reserved Evaluation
repeats every Fixed Validation gate unchanged on 27 fresh `823M` contexts,
opening only after a complete Fixed Validation pass, with no retraining or
threshold change. Real-Data Confirmation opens only after Reserved
Evaluation passes, using the existing frozen Whittaker fixed-effect boundary.

## Artifact and API Contract

Must contain: protocol and schema version; exact model support boundary;
encoder, flow-matching, and integrator architecture and hyperparameters;
weights and content hashes; teacher-corpus manifest hashes; source-file
hashes and source commit; explicit `neural_posterior = false`; explicit
`mcmc_target_corrected = true`; explicit `native_gibbs` fallback; and no
calibration, selector, router, or ensemble dependency.

## Stop Rules

- No implementation begins until this preregistration, seed audit, and
  static seal tests are hash-frozen in a clean commit.
- No seed opens automatically after implementation.
- No post-hoc calibration, gate tuning, threshold tuning, or encoder/flow
  sweep is permitted.
- A numerical/model disposable failure closes the candidate before
  production.
- A fixed-validation failure keeps reserved and real-data blocks sealed and
  closes this combined redesign -- per this project's "one permitted
  redesign" discipline, a second failure of the fixed-effect-only scope
  would pause the family pending a new branch and a materially different
  approach, not a further architecture sweep within this protocol.
- Posterior parity without efficiency improvement is a documented negative
  result, not a qualified feature.
- Any extension beyond fixed-effect-only scope (random effects, latent
  factors, traits, phylogeny, spatial) requires its own new preregistration;
  it is not implied by this document.

## Next Authorized Step

Hash-freeze this preregistration, its seed audit, and static seal tests in
one clean commit. Then implement the ordinary-fixture encoder, flow-matching
vector field, ODE integrator (forward and augmented-divergence), and
transport-HMC transition using only non-ledger fixtures below one million,
including the augmented-ODE Jacobian parity test against a closed-form case.
Do not generate simulation or MCMC corpora and do not open any listed seed
until that implementation review passes under a separate authorization
decision.
