# Generative Neural-HMSC IID v3 (Plain-ELBO Orbit Posterior) Preregistration

Date: 2026-09-25

Protocol: `generative_neural_hmsc_iid_probit_v3_plain_elbo`

Decision: `preregister_v3_before_opening_851m_block`

## Authorization Boundary

This document preregisters `generative_neural_hmsc_iid_probit_v3_plain_elbo`,
the successor authorized by
`docs/generative_neural_hmsc_iid_v3_go_no_go_review_2026-09-24.md`, which
itself was the "bounded no-seed go/no-go review" required by
`docs/generative_neural_hmsc_branch_closure_audit_2026-08-01.md` before
any new branch or preregistration for a generative-neural-hmsc
successor. That review addressed all six conditions the closure audit
set and concluded `go`. No implementation beyond the go/no-go review's
own non-ledger stress-fixture work
(`pyhmsc/neural/generative_iid_v3.py`,
`tests/test_neural_hmsc_generative_iid_v3_mixed_shape_stress.py`,
already committed) begins until this preregistration and its seed audit
(`docs/generative_neural_hmsc_iid_v3_seed_audit_2026-09-24.json.md`) are
both hash-frozen in a clean commit, matching every prior protocol on
this branch. This document does not authorize opening any seed from the
`851M` block it reserves.

## Scientific Question

Can a single-pass amortized encoder -- reusing v2's identifiability-
respecting representation (a Student-t global block for fixed effects
plus an O(2)-orbit-averaged latent block for `Eta`/`Lambda`) unchanged,
trained via a plain multi-sample ELBO with no importance weighting and
no semi-amortized refinement -- learn a calibrated joint posterior over
fixed effects, latent factors, loadings, and species association for
HMSC's iid latent-factor probit model, on the same bounded scope v1/v2
targeted?

The candidate is successful only if it passes every Fixed Validation
gate below (marginal, association, joint, predictive, and MCMC-
comparator); posterior parity without passing every gate is a
documented negative result, not a qualified feature, unchanged from
every prior protocol on this branch.

## Claim If Successful

Success would support only this statement:

> A single-pass amortized encoder, using an O(2)-orbit-averaged
> identifiable representation for `Eta`/`Lambda` and trained via a
> plain (non-importance-weighted, non-refined) ELBO, produces a
> calibrated joint posterior over fixed effects, latent factors,
> loadings, and species association for a bounded iid latent-factor
> probit HMSC submodel (24-96 sites, 12-75 species, two latent
> factors), matching classical MCMC on marginal, association, joint,
> and predictive gates.

It would not support: any claim about spatial random effects, traits,
phylogeny, detection, non-probit distributions, more than two latent
factors, or near-equivalence to MCMC outside this bounded scope. Per
the closure audit's own Final Claim Boundary, this candidate -- even if
every gate passes -- must never be described as a neural implementation
of full HMSC or a replacement for HMSC/MCMC.

## Why This Design

Condensed from the go/no-go review (full reasoning and empirical
evidence there, not repeated here):

- **Identifiable representation** (closure-audit condition 1): v1's raw,
  non-identifiable Gaussian over `Eta`/`Lambda` collapsed to near-zero
  association recovery. v2's O(2)-orbit-averaged density is the
  already-built, already-parity-tested fix, reused unchanged.
- **No orbit-IWAE/refinement** (condition 2): v2's semi-amortized
  refinement loop is exactly the machinery that could not be shown to
  train end to end on the real mixed-shape corpus. `generative_iid_v3.py`
  never calls it; `GenerativeIidOrbitPosteriorModel(..., refine=False)`
  returns the single amortized forward pass directly.
- **Finite mixed-shape optimization, demonstrated** (condition 3): a
  plain ELBO alone still failed (non-finite by step 4/10 on a real
  mixed-shape stress batch) -- refinement was not the sole cause. Root
  cause, traced empirically: an untrained encoder can sample the global
  shrinkage hyperparameter `log_tau` to extremes (`-23` to `+46`
  observed) that make `Lambda`'s conditional prior near-degenerate.
  Clipping only `log_tau` to `[-2, 2]` (containing the simulator's own
  true stratified range with margin) resolved it completely --
  verified over `20`+ real gradient steps, loss trending down, at the
  original learning rate. This clip is a permanent part of
  `standard_elbo_loss` (`LOG_TAU_CLIP = 2.0`), not a one-off patch.

## Non-Goals

- Does not modify `pyhmsc/neural/generative_iid_v2.py` or
  `pyhmsc/neural/generative_iid.py` -- both remain exactly as the
  closure audit left them ("do not modify either qualified neural
  baseline in place"). `generative_iid_v3.py` only imports and reuses
  their unchanged surface.
- Does not use `joint_orbit_iwelbo_by_batch`, `importance_weighted_orbit_loss`,
  `refine_joint_orbit_posterior`, or `train_generative_iid_orbit_model`
  at any point.
- Does not extend the frozen model scope (spatial random effects,
  traits, phylogeny, detection, non-probit distributions, more than two
  latent factors, variable random-level structure).
- Does not reopen, reuse as a random-number source, or claim any seed
  from `511M`-`515M`/`591M`-`594M` (v1/v2's sealed blocks) or any other
  prior protocol's retired range.
- Does not build a general-purpose amortized-VI library; frozen to this
  narrow scope.

## Frozen Model Scope

Unchanged from v1/v2 (the scope both already validated the simulator,
batching, and exact-model MCMC comparator infrastructure against):

| Item | Frozen value |
|---|---|
| response | Bernoulli-probit occurrence |
| sites | 24-96 (variable per community) |
| species | 12-75 (variable per community) |
| fixed covariates | intercept + 1 covariate (`~ x1`), `normal`/`right_skewed` shape strata |
| random level | one iid random level, exactly `nf=2` latent factors |
| loading/prevalence strata | 3x3 factorial (`weak`/`medium`/`strong` loading, `rare`/`moderate`/`common` prevalence) |
| simulator | `pyhmsc.neural.generative_iid.simulate_generative_iid_dataset`, unchanged |
| encoder architecture | width 96, 4 attention heads, 4 blocks, feed-forward width 192, posterior rank 16 -- frozen, matching `GenerativeIidOrbitPosteriorModel`'s own hard-coded validation |
| numeric target dtype | float32 (matching v1/v2; the model's own internal masked-attention accumulation already uses float64 where needed) |
| unsupported | every scope not listed above |

## Mechanism Design

1. **Encoder**: `GenerativeIidOrbitPosteriorModel(max_sites=96, max_species=75)`,
   called with `refine=False` every time -- the amortized forward pass
   is the final approximate posterior, no recursive correction.
2. **Training objective**: `pyhmsc.neural.generative_iid_v3.standard_elbo_loss`
   -- `mc_samples`-averaged plain ELBO (`log_joint - log_q`, both
   evaluated at the same `log_tau`-clipped sample), reparameterized
   Monte Carlo gradient, standard Adam optimizer.
3. **Training corpus**: `production_training_contexts` (`851200001`-
   `851200324`, `324` communities, `2` response realizations each,
   matching v1/v2's own corpus size for this exact scope -- reused as a
   validated design choice, not re-derived). Padded/batched via
   `batch_generative_iid_datasets`, unchanged.
4. **Disposable gate** (stage 1 below): a ledger-tracked repeat of the
   go/no-go review's own stress test, at real (not synthetic-adhoc)
   corpus scale -- `disposable_training_contexts`/`disposable_validation_contexts`
   (`851000M`/`851100M`, `18` contexts each, matching v1/v2's own
   disposable-stage factorial count), confirming finite optimization
   holds at ledger-tracked scale before committing to the full `324`-
   context, `200`-epoch production run.

## Fixed Validation Gates

Reused from v1's own frozen evaluator (the "502M gate",
`docs/generative_neural_hmsc_iid_v1_502m_failure_2026-07-30.md`) at
identical thresholds, since neither the model scope nor the evaluator
itself changed -- only the candidate does:

| Gate | Threshold |
|---|---|
| `Beta` 95% coverage | `[0.925, 0.975]` |
| `R` (random effect) 95% coverage | `[0.90, 0.98]` |
| `alpha` 95% coverage | `[0.90, 0.99]` |
| `log(tau)` 95% coverage | `[0.90, 0.99]` |
| Association truth correlation, median | `>= 0.65` |
| Association truth correlation, p10 | `>= 0.25` |
| Candidate/MCMC association correlation | `>= 0.70` |
| Candidate/exact association RMSE ratio | `<= 1.15` |
| Random-effect RMSE ratio vs. no-latent ablation | `<= 0.85` |
| Site-richness 90% coverage (predictive) | `[0.84, 0.96]` |
| Species-prevalence coverage (predictive, aggregate) | matched against immutable v0.1 comparator gates |

**MCMC comparator gate**: candidate posterior vs. the existing exact-
model MCMC comparator (already-retained infrastructure, not
reimplemented), scored on `fixed_validation_mcmc_comparator_contexts`
(`851310001`-`851310027`, `27` contexts, `4` chains each,
`851320001`-`851320108`) -- a bounded subset of the full `324`-context
panel, since real MCMC chains are the expensive part of this gate.

Unless this candidate's own disposable-gate or Fixed-Validation-stage
work surfaces a principled reason to differ from these inherited
thresholds (documented, not silently changed), they are fixed here, not
tuned post hoc.

## Staged Execution Plan

1. **Disposable gate** (`851000M`/`851100M`, `18`+`18` contexts): confirm
   finite, non-diverging optimization at real (ledger-tracked) corpus
   scale, extending the go/no-go review's own non-ledger stress
   evidence -- not re-litigating whether `log_tau` clipping works (already
   shown), but confirming it holds over a full disposable-scale run,
   not just `20`-`30` steps on one synthetic batch.
2. **Production training** (`851200M`, `324` contexts, `200` epochs,
   matching v1/v2's own training-contract scale): fit the encoder via
   `standard_elbo_loss` only.
3. **Fixed Validation** (`851300M`/`851310M`/`851320M`): score every
   gate above. Parity/coverage gates first; MCMC-comparator gate scored
   alongside (not gated behind the others, since it does not depend on
   simulator ground truth the way the others do).
4. **Reserved Evaluation** (`851400M`/`851410M`/`851420M`): one-shot
   confirmation, opened only if every Fixed Validation gate passes.
5. **Score and write up honestly**, including if negative, per this
   branch's stop rules.

## Stop Rules

No seed from `851000M` onward opens before this document and its seed
audit are hash-frozen in a clean commit. No post-hoc gate or threshold
tuning once real evaluation begins. Per the go/no-go review's own
condition 6: **this is the one successor attempt authorized** -- if this
candidate fails its disposable gate or Fixed Validation, the generative-
neural-hmsc research path closes again, with no further redesign
presumed permitted within the "amortized O(2)-orbit posterior via plain
ELBO" family. A materially different mechanism or stepping back
entirely would be required, matching this branch's standing discipline
for every other closed candidate. `511M`-`515M`/`591M`-`594M` remain
sealed regardless of this protocol's outcome.

## Explicit Non-Claims

This document does not claim `v3` will pass Fixed Validation -- only
that its two prerequisite engineering conditions (identifiable
representation, finite mixed-shape optimization) are now satisfied with
real evidence, where v2 never got past the second one. It does not
claim the `log_tau` clip is bias-free in any strict sense beyond
"evaluates both `log_joint` and `log_q` at the same clipped point" --
its practical effect on the fitted posterior's calibration is exactly
what the Fixed Validation gates above will measure, not assumed here.
It does not reopen or claim any seed from any prior protocol's sealed
range.
