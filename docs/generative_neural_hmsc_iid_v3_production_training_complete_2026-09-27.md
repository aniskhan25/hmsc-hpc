# Generative Neural-HMSC IID v3: Production Training Complete

Date: 2026-09-27

Protocol: `generative_neural_hmsc_iid_probit_v3_plain_elbo`

Decision: `production_training_complete_final_epoch_selected`

## Scope

Stage 2 of `docs/generative_neural_hmsc_iid_v3_preregistration_2026-09-25.md`.
LUMI job `22356758`, `324` contexts (`production_training_contexts`,
`851200001`-`851200324`) x `2` response realizations (`648` training
units), `200` epochs, batch size `4`, plain-ELBO training via
`generative_iid_v3.train_step` (`log_tau` clipped to `[-2, 2]`, no
refinement, no importance weighting).

## Result

**Zero non-finite values across the entire run** -- every one of the
`32400` training steps (`200` epochs x `162` steps/epoch), `9h9m42s`
wall clock (matching the `9.87h` estimate from the partition timing
probe closely). Loss converged smoothly and genuinely:

| Epoch | Loss |
|---:|---:|
| 0 | 18029.7 |
| 10 | 1676.8 |
| 50 | 1554.1 |
| 100 | 1533.4 |
| 150 | 1519.0 |
| 190 | 1508.9 |
| 199 | 1508.1 |

Monotonic-in-trend decrease with visible plateauing by epoch `~170`-`200`
(`1519.0 -> 1508.1`, essentially flat over the last `30` epochs) -- a
genuinely converged run, not one cut off mid-descent or oscillating.
This directly confirms, at full production scale, what the disposable
gate showed at `18`-context scale and the go/no-go review showed on a
single synthetic batch: the `log_tau` clip resolves the specific
numerical failure that closed v2, and does so robustly across a full
`200`-epoch, `648`-unit training regime, not just short diagnostic runs.

Checkpoint saved and content-hashed:
`/scratch/project_462000131/anisrahm/hmsc-hpc-runs/generative_iid_v3_production_training_22356758/checkpoint/generative_iid_v3_production-1`,
`variable_manifest_sha256`:
`e687a67eb4872e773815d6e917f9763062e566e4cf155b7aa1d31c8cd9b32c13`.

## Explicit Non-Claims

This confirms optimization succeeded (loss converged, no divergence) --
it does not itself claim the resulting posterior is statistically
calibrated. That is Fixed Validation's job (stage 3): marginal,
association, joint, predictive, and MCMC-comparator gates, reused
verbatim from v1's own frozen "502M gate" evaluator, none of which are
scored here.
