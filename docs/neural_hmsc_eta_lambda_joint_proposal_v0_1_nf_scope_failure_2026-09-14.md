# Eta/Lambda Joint-Proposal v0.1: Frozen Model Scope's `nf=2` Assumption Does Not Hold

Date: 2026-09-14

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `production_and_corrected_checkpoints_both_invalidated_pending_scope_decision`

## The Finding

Directly inspecting every real posterior file from the sealed production
run (job `21910928`, `72` contexts x `4` chains = `288` files):

```
total posterior files: 288
mismatches (nf != 2): 288
```

**Every single real classical teacher chain converged to `nf=4`
(`nfMax`, the ceiling), not `nf=2` (`nfMin`), which this protocol's
Frozen Model Scope froze the entire neural candidate's architecture to.**
This was never actually verified before now -- the working assumption
("every prior real run kept `nf=2`, confirmed by no shape errors") was
wrong, and wrong in a way that produced no visible symptom until this
direct check.

## Why This Went Undetected: A Silent Data-Corruption Bug

Both `examples/run_eta_lambda_joint_proposal_v0_1_production_training.py`
and `examples/run_eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus.py`
pool teacher draws for training via:

```python
pooled_eta = eta_by_chain.reshape(-1, N_SITES, N_FACTORS)  # N_FACTORS hardcoded to 2
```

Real `eta_by_chain` shape is `[4, 1000, 100, 4]` (`nf=4`). Reshaping
that to `(-1, 100, 2)` does **not** raise an error -- `4*1000*100*4 =
1,600,000` elements, and `1,600,000 / (100*2) = 8000` divides evenly, so
the reshape silently "succeeds," producing `8000` nonsense "draws" that
are actually fragments of real draws' site/factor dimensions cut and
reassembled with no statistical meaning, instead of the correct `4000`
real draws of shape `(100, 4)`.

**Both trained checkpoints were fit on this corrupted, semantically
meaningless data:**

1. The original checkpoint (job `21910928`'s corpus, trained via job
   `22037207`/`22037449` after the `trainable_variables` fix) --
   reported as "corrected, genuine convergence" in
   `docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_production_training_corrected_complete_2026-09-14.md`.
   **That report's conclusion is retracted.** The loss reduction
   (`824.69 -> 253.09`) was real in the sense that the network fit
   *something* in the scrambled data, but not evidence of learning the
   real `(Eta, Lambda)` conditional structure.
2. Every local diagnostic in
   `docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_flat_loss_diagnosis_2026-09-14.md`
   and `docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_flat_loss_fix_2026-09-14.md`
   that used real teacher draws (the level-3 smoke-test `posterior.h5`
   files) is **also suspect** for the same reason and needs to be
   re-examined once this is resolved -- those diagnoses may have been
   partly or wholly conducted on the same kind of scrambled input.

**Not affected**: Milestone 1a's oracle validation and Milestone 1b's
own ordinary-fixture tests, which explicitly pinned
`"nfMin": N_FACTORS, "nfMax": N_FACTORS` in their tiny test models,
sidestepping this entirely (confirmed by re-reading their fixture
setup). The bug is specific to every stage that used the frozen
production model configuration (`"nf": N_FACTORS` only, no `nfMin`/
`nfMax` override) with a real, unconstrained classical chain.

## Discovery Path

This was found while investigating a *different*, smaller-seeming
problem: the M-H acceptance-rate calibration job (Fixed Validation stage
3) hit a "graceful fallback" (nf-mismatch, handled without crashing --
see `docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_fixed_validation_plan_2026-09-14.md`
and the augmented sampler's own safety check) on `3` out of `3` fresh
non-ledger datasets tested so far, all landing at exactly `nf=4`. A local
check varying burn-in length (`2000` / `15000` / `60000` sweeps, the last
matching production's own actual budget) for one of those datasets
confirmed `nf=4` is a **stable, robust outcome**, not an
under-converged artifact -- ruling out "just needs a longer burn-in."
That, plus the 100% (not partial) mismatch rate, prompted directly
checking the real production posterior files rather than continuing to
assume they were fine.

## What Is Cancelled / Paused

Both LUMI jobs in flight when this was found were cancelled immediately
(not left to keep spending compute on a now-known-invalid `nf=2`
assumption): the gold-standard-reference escalation (job `22042326`,
`5/8` chains into level 0) and the M-H acceptance calibration (job
`22043568`, `3/8` datasets in, all fallback). Neither produced usable
results toward their original goal -- the gold-standard escalation's own
convergence math is `nf`-agnostic and not wrong, but it was building a
reference for the wrong (`nf=2`) target.

## What This Means for the Frozen Model Scope

The preregistration's Frozen Model Scope table already named this risk
explicitly: "latent factors: 2 (starting/`nfMin`; HMSC's native
`updateNf` shrinkage-driven factor-count adaptation runs unconstrained up
to `nfMax=4`)" -- the scope was never claimed to guarantee `nf` stays at
`2`; it explicitly allowed drift up to `4`. What was not anticipated is
that the drift is not occasional but **universal** at this specific
scope (100 sites, 30 species, one `spatial_full` level) -- every tested
dataset, real and non-ledger alike, converges to `4`, not `2`. This is
evidence about the classical model's own behavior at this scope, not a
new hypothesis -- given real time constraints, it has not yet been
investigated *why* (e.g., whether `100`-site/`30`-species spatial data at
this simulator's default effect sizes structurally supports/rewards a
richer factor structure than the simulator's own generative truth used,
or whether this is characteristic of the Dunson/Legramanti shrinkage
prior's own behavior at this scale).

## Options Going Forward (Not Decided Here)

1. **Pin `nfMin=nfMax=2`** across every stage (production training,
   Fixed Validation), matching what Milestone 1a/1b's own tests already
   do. This directly targets the documented scientific question (`Eta`/
   `Lambda` mixing at a *fixed* `2`-factor scope) but changes the Frozen
   Model Scope from what Milestone 0 actually diagnosed (which allowed
   `nfMax=4`) -- a real deviation requiring transparent amendment, not
   silent adoption.
2. **Redesign the candidate for `nf=4`** (or dynamically-sized `nf`) --
   larger architecture change, and does not fix the deeper question of
   *why* classical Gibbs reliably wants `4` factors here, which might
   recur at `nf=4` too (i.e., there is no guarantee `4` is itself
   stable/maximal for this scope; `nfMax=4` was only ever the
   compiler's own default ceiling, not a value derived from this
   dataset's structure).
3. **Investigate why classical Gibbs drifts to the ceiling here** before
   choosing (1) or (2) -- understanding the mechanism might reveal this
   is fixable at the classical-model-configuration level (e.g. a
   different shrinkage-prior hyperparameter) rather than requiring a
   neural-candidate change at all.

None of these is chosen by this document. Given the invalidated
checkpoints, this is reported for a decision before any further
production training, calibration, or Fixed Validation compute is spent.
