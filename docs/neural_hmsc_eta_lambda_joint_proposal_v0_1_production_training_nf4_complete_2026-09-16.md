# Eta/Lambda Joint-Proposal v0.1 Milestone 1 Production Training: Complete at nf=4

Date: 2026-09-16

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `production_training_complete_final_epoch_selected`

## Scope

Retrains the production checkpoint at the amended frozen scope
(`nfMin=nfMax=4`, per
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_nf_scope_amendment_2026-09-15.md`),
superseding both prior checkpoints (job `22037449`'s "corrected"
checkpoint and its predecessor), which were fit on data silently
corrupted by a reshape bug that assumed `nf=2` while the real data was
`nf=4`. No new MCMC: reuses the same real `posterior.h5` shards from job
`21910928` via
`examples/run_eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus.py`,
now fixed to (a) pool at the architecture's true `nf=4` dimensionality
and (b) keep the simulator's own ground-truth generative factor count
at `2` (`SIMULATOR_N_FACTORS`, unchanged, distinct from the classical
inference model's `nf` -- conflating the two on the first retraining
attempt broke every dataset's fingerprint check immediately, caught
before any bad checkpoint could result).

## Result

Job `22081149`, `158.4s` train wall-clock (`222s` total job wall-clock).
All `58` eligible contexts loaded and independently re-verified against
job `21910928`'s original eligibility numbers (bit-for-bit matching
fingerprints and discrepancies, as in every prior run of this script).

| Epoch | Loss |
|---:|---:|
| 0 | `1005.10` |
| 20 | `574.42` |
| 40 | `537.15` |
| 60 | `516.31` |
| 80 | `501.19` |
| 100 | `491.02` |
| 120 | `483.68` |
| 140 | `478.93` |
| 160 | `477.02` |
| 180 | `474.15` |
| 199 (final) | `474.72` |

A `53%` reduction with the same steep-then-flattening shape as a
correctly-converging density estimator. The higher absolute loss
relative to the (invalid) `nf=2` attempts' own final losses (`253`-`338`)
is expected, not a regression: the joint `(Eta, Lambda)` space is now
`520`-dimensional (`100*4 + 4*30`) instead of `260`-dimensional, and NLL
scales with dimensionality.

Checkpoint saved and manifest-hashed:
`62c3a0315a0b92a92ba52cfdad4b1f671e6df1d8cb1652a3ac12fa1e09d85aa4`
(network seed `840900001`, shuffle seed `840900002`), at
`/scratch/project_462000131/anisrahm/hmsc-hpc-runs/eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus_22081149/checkpoint/`
on LUMI.

## Explicit Non-Claims

Unchanged from every prior production-training report: fits the encoder
and MAF flow proposal only, via conditional maximum-likelihood density
estimation. Does not itself pass or fail any Fixed Validation gate, and
never invokes the Metropolis-Hastings machinery. `neural_posterior=false`,
`mh_target_corrected=true` throughout.

## Conclusion

This checkpoint (job `22081149`, not either prior one) is the one to
carry forward into the remaining Fixed Validation stages: gold-standard
escalation and M-H acceptance-rate calibration, both already updated for
`nfMin=nfMax=4` and ready to resubmit
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_fixed_validation_plan_2026-09-14.md`'s
stages 2-3).
