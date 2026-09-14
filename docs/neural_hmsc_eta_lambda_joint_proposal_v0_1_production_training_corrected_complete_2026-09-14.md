# Eta/Lambda Joint-Proposal v0.1 Milestone 1 Production Training: Corrected Checkpoint Complete

Date: 2026-09-14

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `production_training_complete_final_epoch_selected` (genuine
convergence, not just a structurally-valid run -- supersedes
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_production_training_complete_2026-09-13.md`)

## Scope

Retrains the `58`-context production checkpoint after fixing the two
real bugs recorded in
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_flat_loss_diagnosis_2026-09-14.md`
and `docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_flat_loss_fix_2026-09-14.md`:
(1) `EtaLambdaContextEncoder`'s near-uninformative output (fixed with
layer normalization), and (2) the dominant cause -- `EtaLambdaFlowProposal.trainable_variables`
silently excluding the flow's own `36` variables (a Keras-3/`tf.Module`
tracking gap), meaning the flow was never trained on any run to date.
No new MCMC -- reuses the same `58` eligible contexts' `posterior.h5`
shards from LUMI job `21910928` via
`examples/run_eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus.py`.

## A Real LUMI-Specific Follow-On Bug, Also Fixed

The first retraining attempt (job `22037207`) failed after loading all
`58` contexts: `AttributeError: 'UnliftedInitializerVariable' object has
no attribute 'overwrite_with_gradient'`. LUMI's `tensorflow/2.16` module
bundles an older Keras that accesses this attribute directly on every
optimizer variable; the newer Keras used in local development reads it
via a safe `getattr(..., False)` and never noticed the flow's raw
`tf.Module` variables lack it. Fixed by stamping the attribute explicitly
(`False`, the same default the safe `getattr` already uses) -- a no-op on
lenient Keras, the actual fix on the strict one. Documented in the same
commit as the fix (`pyhmsc/neural/eta_lambda_joint_proposal.py`).

## Result: Genuine Convergence

Job `22037449`, `134.75s` train wall-clock (`202s` total job wall-clock
-- fast, since no MCMC is involved, matching the original from-existing-corpus
run's `134s`):

| Epoch | Loss |
|---:|---:|
| 0 | `824.69` |
| 20 | `313.58` |
| 40 | `284.94` |
| 60 | `271.25` |
| 80 | `263.95` |
| 100 | `259.83` |
| 120 | `257.01` |
| 140 | `255.79` |
| 160 | `254.79` |
| 180 | `252.86` |
| 199 (final) | `253.09` |

A `69%` reduction (`824.69 -> 253.09`) with the classic steep-then-flattening
shape of genuine convergence -- unlike either prior (broken) run's
essentially flat curve (`338.54` and `338.54`-ish regardless of which bug
was already fixed). `253.09` is also now comfortably below the diagonal-Gaussian
trivial-baseline range observed on real contexts during diagnosis
(`~300`-`306`/draw), consistent with the flow now capturing genuine
cross-dimensional (spatial/factor) correlation structure a diagonal
baseline cannot represent -- exactly what a correctly-training conditional
MAF should do that an untrained one, or one with only its encoder
trained, could not.

Checkpoint saved and manifest-hashed:
`e3cc83814f9dae4aa9262e50e0bc51fa90ca258241d39f17c0b44f93ce9306f1`
(network seed `840900001`, shuffle seed `840900002`), at
`/scratch/project_462000131/anisrahm/hmsc-hpc-runs/eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus_22037449/checkpoint/`
on LUMI. This variable manifest hash necessarily differs from the
prior (broken) checkpoint's, since both bugs changed which parameters
exist/update.

## Explicit Non-Claims

Unchanged: production training fits the encoder and MAF flow proposal
only, via conditional maximum-likelihood density estimation. It does not
itself pass or fail the Fixed Validation acceptance/parity/efficiency
gates, and it never invokes the Metropolis-Hastings machinery.
`neural_posterior=false` and `mh_target_corrected=true` throughout: this
checkpoint is a proposal, never a standalone posterior. A large, genuine
loss reduction says the network learned real structure; it does **not**
yet say the resulting proposal gives a useful Metropolis-Hastings
acceptance rate -- that is Fixed Validation's own, still-unauthorized,
question to answer.

## Conclusion

`production_training_complete_final_epoch_selected`, and this time on
solid ground: both real bugs behind the earlier flat loss are fixed,
locally and now LUMI-validated, and the resulting checkpoint shows
genuine convergence well past a trivial baseline. This checkpoint (not
the `2026-09-13` one) is the one to carry forward. The next authorized
step is a separate decision to open Fixed Validation
(`840400M`/`840500M`/`840800M`) -- not started here.
