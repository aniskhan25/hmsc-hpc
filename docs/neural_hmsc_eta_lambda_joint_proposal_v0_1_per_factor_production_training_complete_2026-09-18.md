# Eta/Lambda Joint-Proposal v0.1 Per-Factor Block Redesign: Production Training Complete

Date: 2026-09-18

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `per_factor_production_training_complete_final_epoch_selected`

## Scope

Stage 2 of the per-factor block redesign
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_block_redesign_preregistration_2026-09-17.md`):
"Retrain: re-slice the existing 58-context real corpus per factor and
retrain the shared proposal (no new MCMC)." Run via
`examples/run_eta_lambda_joint_proposal_v0_1_per_factor_production_training.py`
(LUMI job `22156964`, `docs/lumi_eta_lambda_joint_proposal_v0_1_per_factor_production_training_sbatch.sh`),
reading the same job-`21910928` teacher corpus the earlier joint-design
nf=4 retraining (job `22081149`) used. No new MCMC, no new seed from the
sealed `840200M`/`840300M` block.

## What Changed From the Joint Design's Retraining

Every eligible context's pooled `(Eta, Lambda)` draws were re-sliced per
factor (`Eta[:, :, h]`, `Lambda[:, h, :]` for each of `N_FACTORS=4`
factors), together with that factor's own `AlphaInd[h]` draws (read via
`HmscFit.alpha_samples`, not previously used by this protocol's
training scripts -- the same nf-shape-corruption guard already applied
to Eta/Lambda was added for AlphaInd too, since this run was the first
to read it). This produced `58 * 4 = 232` `(context, factor)` training
units (confirmed exactly by the job's own post-run validation check,
`n_training_units_is_4x_contexts`) from the same `58` real eligible
contexts, feeding one shared, `130`-dimensional `EtaLambdaFlowProposal`
(`nf=1`) conditioned on `(X, Y, AlphaInd[h])`. Because `AlphaInd[h]`
varies per draw (unlike `X`/`Y`, fixed per context), context was
re-encoded per training example rather than once per context.

## Result

| Quantity | Value |
|---|---:|
| Eligible contexts | `58 / 72` |
| Training units | `232` (`58` contexts `x` `4` factors) |
| Epochs | `200` (full scale) |
| Loss, epoch 0 | `4586.23` |
| Loss, epoch 20 | `133.33` |
| Loss, final (epoch 199) | `102.24` |
| Train wall clock | `668.5s` (~11.1 min) |
| Total job wall clock | `724s` (~12.1 min) |

Loss fell `4586.23 -> 102.24` (a `97.8%` reduction), monotonically
decreasing at every logged checkpoint (epochs `0, 20, 40, ..., 199`) --
genuine, non-degenerate convergence, not a repeat of the earlier
flat-loss/untrained-proposal bugs from this protocol's history. All
post-run validation checks (`protocol`, `stage`,
`corpus_source_recorded`, `n_eligible_contexts`, `n_training_units_is_4x_contexts`,
`decision_recorded`) passed.

## Checkpoint

- Path: `/scratch/project_462000131/anisrahm/hmsc-hpc-runs/eta_lambda_joint_proposal_v0_1_per_factor_production_training_22156964/checkpoint/eta_lambda_joint_proposal_v0_1_per_factor_production-1`
- Variable-manifest SHA-256: `5159d95a20ecbffe9e23508ca662b9e1c226e5658adb338eaa9cb7641d0bc084`
- Network seed: `840900101`
- Shuffle seed: `840900102`
- Architecture: `EtaLambdaFlowProposal(n_sites=100, n_species=30, nf=1, hidden_units=64, n_autoregressive_steps=4, made_hidden_units=(64,64))`, shared across all `4` factors, conditioned on `(X, Y, AlphaInd[h]/100)`.

## Explicit Non-Claims

This checkpoint's convergence during training is not itself evidence
the per-factor redesign fixes Milestone 1's `0%`-acceptance failure
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_mh_acceptance_calibration_result_2026-09-17.md`)
-- the joint design's own checkpoint (job `22081149`) also converged
genuinely during training and still had zero real-oracle acceptance.
This is training-loss evidence only; M-H acceptance at the new
`130`-dimensional block size has not yet been measured. That
measurement is stage 3 (Task #12: recalibrate M-H acceptance), not yet
run.

## Next Step

Recalibrate M-H acceptance at the new `130`-dimensional per-factor
block size, same empirical methodology as Milestone 1's own
calibration (non-ledger seeds, measure don't assume), using this
checkpoint and the `move_mode="per_factor"` harness path
(`pyhmsc/neural/eta_lambda_augmented_sampler.py`).
