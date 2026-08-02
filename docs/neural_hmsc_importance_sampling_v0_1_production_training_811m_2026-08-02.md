# NIS-HMSC v0.1 Milestone 1 Production Training: Insufficient Eligible Contexts

Date: 2026-08-02

Protocol: `neural_hmsc_importance_sampling_v0_1`

Decision: `production_training_closed_insufficient_eligible_contexts`

LUMI job: `20575991`, `dev-g` partition, 1x MI250X GPU, elapsed `00:43:42`,
exit code `0:0` (clean process exit — this is a data/eligibility result, not
a crash).

## What ran

`examples/run_nis_hmsc_v0_1_production_training.py` at full frozen scale (72
contexts, 4-chain teacher MCMC per context, `samples=500, transient=1000,
thin=4`), submitted via
`docs/lumi_nis_hmsc_v0_1_production_training_sbatch.sh` from an isolated
checkout built from a git bundle of commit `61ba0af` (the canonical LUMI
checkout at `/scratch/project_462000131/anisrahm/hmsc-hpc` has unrelated
uncommitted local changes and was not touched). Teacher MCMC took `2559s`
(~43 minutes) of the job's `2584s` total.

## Result: 19 of 72 contexts eligible (need >= 60)

Per-cell eligibility (max split R-hat / min bulk ESS across the 3 fixed
covariates x 75 species, 8 contexts per cell):

| Covariate shift | Prevalence | Eligible | R-hat range | ESS range |
|---|---|---:|---|---|
| none | rare | 7/8 | 1.019-1.033 | 189.6-317.5 |
| none | moderate | 8/8 | 1.010-1.018 | 238.0-515.8 |
| none | common | 4/8 | 1.020-1.057 | 152.4-269.9 |
| moderate | rare | 0/8 | 1.040-1.122 | 55.4-139.7 |
| moderate | moderate | 0/8 | 1.034-1.127 | 58.3-147.8 |
| moderate | common | 0/8 | 1.040-1.151 | 36.5-157.4 |
| strong | rare | 0/8 | 1.190-1.534 | 22.3-33.9 |
| strong | moderate | 0/8 | 1.092-1.364 | 24.9-57.7 |
| strong | common | 0/8 | 1.116-1.865 | 19.1-50.2 |

All 19 eligible contexts are in the `none` covariate-shift cells. Every
`moderate` and `strong` cell failed on every one of its 8 contexts, and the
failure gets categorically worse with shift strength (`strong` R-hat reaches
`1.865`, nearly double the `1.05` gate). Prevalence shows no comparable
pattern — this is specifically a covariate-shift effect.

## Diagnosis

This is a teacher-MCMC mixing problem, not a flow/architecture problem — the
flow was never reached; training closes before fitting it whenever
eligibility is insufficient, exactly as designed. The pattern is consistent
with the well-known slow-mixing failure mode of Albert-Chib latent-variable
Gibbs samplers for probit models under strong covariate separation: larger
`covariate_mean`/`covariate_scale` push more site-species linear predictors
into extreme regions, which slows mixing of the latent `Z` augmentation the
native sampler depends on (see `hmsc/updaters/updateZ.py`). The `moderate`
and `strong` tiers were fixed for the first time in
`examples/run_nis_hmsc_v0_1_disposable_gate.py` (see that script's
docstring) precisely because they were not previously defined anywhere in
this codebase — the single-context timing check that validated the teacher
MCMC settings before this run used a `none`-shift context
(`811000001`), which is exactly why the settings looked comfortably
sufficient locally but were not representative of the full factorial.

This is squarely an MCMC-teacher-generation infrastructure issue, not a
representation or architecture issue, and not covered by the
preregistration's stop rule against post-hoc calibration/threshold tuning of
the neural model (no neural model was ever trained in this run). Candidate
fixes, not yet chosen or run:

1. Increase teacher MCMC compute for the `moderate`/`strong` cells
   specifically (much longer `transient`/heavier `thin`) to force
   convergence despite the harder posterior geometry.
2. Reduce the severity of the `moderate`/`strong` `covariate_mean`/
   `covariate_scale` values themselves (this would be a second revision of a
   choice this project already made once, in the disposable gate; any
   further change should be recorded transparently, exactly like this
   document and the disposable-gate report already do for the same gap).
3. Some combination of both, or dropping the two harder tiers from the
   factorial for `v0.1` and reporting a narrower covariate-shift scope.

None of these has been decided or run. Real GPU-hours (43 minutes on
`dev-g`) were spent on this attempt; the next attempt should not be launched
without deciding which fix to try, to avoid spending further LUMI budget on
a repeat of the same failure.

## Explicit non-claims

This result does not qualify or disqualify the NIS-HMSC approach itself. It
establishes only that the current teacher-MCMC settings do not produce
enough eligible contexts across the full frozen factorial to proceed to
flow training. No flow was trained; no checkpoint exists from this run.
