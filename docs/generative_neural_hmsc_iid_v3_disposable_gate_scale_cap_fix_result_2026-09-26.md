# Generative Neural-HMSC IID v3: Disposable Gate Re-Run Result (Scale-Cap Fix)

Date: 2026-09-26

Protocol: `generative_neural_hmsc_iid_probit_v3_plain_elbo`

Decision: `disposable_gate_passed`

## Scope

Re-run of stage 1 (`docs/generative_neural_hmsc_iid_v3_disposable_gate_result_2026-09-25.md`)
after the encoder scale-cap fix (see `pyhmsc/neural/generative_iid_v3.py`
module docstring's "second finding" and `LOG_SCALE_CAP`). This is a
fix to the same `generative_neural_hmsc_iid_probit_v3_plain_elbo`
preregistration, not a new redesign, so the same
`disposable_training_contexts` (`851000001`-`851000018`) and
`disposable_validation_contexts` (`851100001`-`851100018`) blocks are
reused rather than opening new ones.

Why re-run at all: the fix changes the loss surface (soft-capping the
encoder's scale output changes gradients on every step), so the
finiteness result from the pre-fix disposable gate does not
automatically transfer. This is a cheap (~1 minute, local, CPU)
confirmation before committing to another full ~9-10h LUMI production
retrain.

## Result

Same settings as the original run (`batch_size=4`, `60` steps, `4` MC
samples/step, learning rate `1e-3`, gradient-norm clipping `5.0`). All
`60` steps finite (loss, every gradient, every weight). Loss trended
down with the same step-to-step noise as before (`31534` at step `0`,
down to `14234` by step `50`, `44611` final -- the noisy, non-monotone
pattern here matches the original run's own shape-resampling noise,
not a regression). All `5` heldout validation batches finite.

Full step-by-step output in
`docs/generative_neural_hmsc_iid_v3_disposable_gate_scale_cap_fix_2026-09-26.json`.

## Decision

**Passed.** Finiteness holds at real ledger-tracked scale with the fix
in place. Combined with the local 60-step diagnostic already showing
the fix keeps posterior scale bounded (`log_tau` draw std `63 -> 3.0`,
`alpha` draw std `104 -> 2.7`, see the `generative_iid_v3.py` commit),
this clears the way for a full production retrain
(`851200M`, `324` contexts, `200` epochs) with the fix in place.

## Explicit Non-Claims

Same as the original disposable gate: finiteness only, no statistical
claim. The prior production checkpoint (job `22356758`, trained
*without* this fix) already showed finiteness throughout its full
200-epoch run yet produced a degenerate posterior -- so finiteness
passing here is necessary evidence for proceeding, not sufficient
evidence the fix resolves the calibration problem. That question is
only answered by re-running Fixed Validation against a checkpoint
trained *with* the fix.
