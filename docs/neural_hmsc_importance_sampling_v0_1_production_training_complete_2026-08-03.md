# NIS-HMSC v0.1 Milestone 1 Production Training: Complete

Date: 2026-08-03

Protocol: `neural_hmsc_importance_sampling_v0_1`

Decision: `production_training_complete_final_epoch_selected`

LUMI job: `20596865`, `small` partition (CPU, 16 cores, 32G), elapsed
`02:12:12`. SLURM reports this job as `FAILED` (exit `1:0`) — this is a
stale-check bug in the sbatch script's own post-run validation
(`teacher_mcmc_thin == 4`, left over from before the settings below were
recalibrated; fixed in the same commit as this document), not a failure of
the training run itself. The report this document quotes was written
successfully in full, and the checkpoint is present and hash-verified on
disk; the actual computation completed cleanly before the validation script
raised on a stale assertion.

## Result: 72 of 72 contexts eligible

Every one of the 9 factorial cells (covariate-shift x prevalence) now
reaches 8/8 eligible contexts, using the recalibrated teacher-MCMC settings
(`transient=40000, thin=80, samples=500, chains=4` — see
`docs/neural_hmsc_importance_sampling_v0_1_production_training_811m_2026-08-02.md`
for why the original `transient=1000, thin=4` setting left the
`moderate`/`strong` covariate-shift cells at 0/8). MCMC wall-clock:
`6792.3s` (~113 minutes) on a 16-core CPU allocation.

## Training

Frozen objective (forward-KL / maximum likelihood on pooled teacher draws),
run for the full 200 epochs, batch size 12 contexts, 256 draws/context/step,
Adam with cosine LR decay `1e-3` -> `1e-5`, gradient-norm clip `5.0`. Loss
history (every 20 epochs):

| Epoch | Loss |
|---:|---:|
| 0 | 419.65 |
| 20 | 238.43 |
| 40 | 213.34 |
| 60 | 201.79 |
| 80 | 198.45 |
| 100 | 192.87 |
| 120 | 190.23 |
| 140 | 187.83 |
| 160 | 186.80 |
| 180 | 185.75 |
| 199 (final) | 185.55 |

Finite throughout; monotonically decreasing; no early stopping, checkpoint
ensembling, or hyperparameter sweep, per the frozen training objective.
Training wall-clock: `1091.0s` (~18 minutes) — the `@tf.function`-compiled
training step (see
`docs/neural_hmsc_importance_sampling_v0_1_production_training_811m_2026-08-02.md`'s
companion commit for the 4.3x eager-vs-compiled benchmark) is what made this
fit inside the time budget at all; the eager version was estimated at ~56
minutes for 200 epochs.

## Checkpoint

- Path: `hmsc-hpc-runs/nis_hmsc_v0_1_production_training_20596865/checkpoint/nis_hmsc_v0_1_production-1` (LUMI scratch; not a repo artifact).
- Trainable-variable manifest SHA-256: `22c0d3f0d67338066b4976f8470156a601d770a7d2bb1236c5ba79e6da883225`.
- Network seed `810900001`, shuffle seed `810900002` (both from the sealed `810M` block).

## Explicit non-claims

This is a trained flow checkpoint, nothing more. Per the preregistration and
the training script's own reported `explicit_non_claims`: production
training fits the flow only. It does not itself pass or fail the
fixed-validation ESS/Pareto-`k̂`/posterior-parity/efficiency gates defined in
`docs/neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md` —
those are a separate, later evaluation against fresh contexts from the
sealed `812M` block, not yet run or authorized. No seed outside `810M`/`811M`
has been opened.
