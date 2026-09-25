# Generative Neural-HMSC IID v3: Disposable Gate Result

Date: 2026-09-25

Protocol: `generative_neural_hmsc_iid_probit_v3_plain_elbo`

Decision: `disposable_gate_passed`

## Scope

Stage 1 of `docs/generative_neural_hmsc_iid_v3_preregistration_2026-09-25.md`:
confirm finite optimization holds at real, ledger-tracked corpus scale.
Opened `disposable_training_contexts` (`851000001`-`851000018`) and
`disposable_validation_contexts` (`851100001`-`851100018`), `18`
contexts each, spanning the full `18`-cell loading/prevalence/covariate
factorial and the full preregistered site/species shape range
(`24`x`12` to `96`x`75`, mixed within training batches).

## Result

`60` real gradient steps (`batch_size=4`, `4` MC samples/step, learning
rate `1e-3`, gradient-norm clipping `5.0` -- unchanged from the go/no-go
review's own settings), all finite: loss, every gradient, and every
model weight, at every step. Loss trended down over the run
(`31659` at step `0`, settling into a `~16000`-`20000` range by step
`40`-`50`, with expected per-step noise from resampling and shape
mixing -- not the orders-of-magnitude swings the unclipped design
showed during diagnosis). All `5` heldout validation batches (the `18`
`disposable_validation_contexts`, never trained on) also produced
finite loss.

This directly extends the go/no-go review's own non-ledger synthetic-
stress-batch evidence (`20`-`30` steps on one throwaway batch) to the
real disposable pipeline: real ledger-tracked contexts, the actual
factorial design, and a heldout validation check the review itself
didn't include.

## Decision

**Passed.** Per the preregistration's own non-claims, this checks
finiteness only -- no statistical gate (marginal, association, joint,
predictive, MCMC-comparator) is scored here. Proceed to stage 2
(production training, `851200M`, `324` contexts, `200` epochs).

## Explicit Non-Claims

This does not claim the candidate's posterior is calibrated or
statistically useful -- only that training does not diverge at real
scale. Fixed Validation (stage 3) is the first point any statistical
claim is evaluated.
