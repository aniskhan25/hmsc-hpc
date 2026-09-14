# Eta/Lambda Joint-Proposal v0.1 Flat-Loss Fix

Date: 2026-09-14

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `root_cause_fixed_and_locally_validated`

## Scope

Follows `docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_flat_loss_diagnosis_2026-09-14.md`,
which correctly identified `EtaLambdaContextEncoder`'s near-uninformative
output as a real problem (fixed with layer normalization, committed
separately) but did not fully explain the flat loss: re-testing on real
data with the encoder fix applied still plateaued at `~337`, barely
different from before, and still worse than a trivial per-context
diagonal-Gaussian baseline (`~304`). This document records the second,
deeper root cause found while continuing that investigation, and its fix.

## The Real Root Cause: The Flow Was Never Trained

`tfp.bijectors.AutoregressiveNetwork` is a `tf.Module` but **not** a
`tf.keras.layers.Layer`. Keras 3's `Model.trainable_variables` only
aggregates variables from registered Keras `Layer` instances, so the `4`
`AutoregressiveNetwork` objects held in `EtaLambdaFlowProposal.mades` (a
plain Python list) were silently excluded from
`proposal.trainable_variables` -- confirmed directly:
`len(proposal.trainable_variables) == 16` (exactly
`self.encoder`'s own variable count) while
`sum(len(m.trainable_variables) for m in self.mades) == 36` more
variables existed, were built, and were genuinely trainable, but
invisible to the aggregated property every training script actually used
for `tape.gradient(loss, proposal.trainable_variables)` /
`optimizer.apply_gradients(...)`.

**The flow itself was never trained at all, on any run of this candidate
to date.** Only the context encoder ever received a gradient update. This
fully explains the flat loss independent of the encoder's own
informativeness: the density-shaping MAF parameters stayed frozen at
their random initialization throughout production training, so no amount
of epochs, learning rate, gradient clipping, or network size could have
helped -- there is a decisive isolation test proving this in the diagnosis
doc's investigation trail (bare/manually-collected-variable reproductions
of the same MAF machinery converged cleanly to their achievable floor
every time; only the code path going through
`proposal.trainable_variables` failed to learn).

## Fix

`EtaLambdaFlowProposal.trainable_variables` (and `.variables`) are now
overridden to aggregate explicitly:
`pyhmsc/neural/eta_lambda_joint_proposal.py`:

```python
@property
def trainable_variables(self) -> list:
    variables = list(self.encoder.trainable_variables)
    for made in self.mades:
        variables.extend(made.trainable_variables)
    return variables
```

No training script needed to change -- every script already called
`proposal.trainable_variables`, which now correctly returns all `52`
variables (`16` encoder + `36` flow) instead of `16`.

## Validation

- **Variable count**: confirmed `len(proposal.trainable_variables) == 52`
  post-fix (was `16`).
- **Existing test suite**: `tests/test_neural_hmsc_eta_lambda_oracle.py` +
  `tests/test_neural_hmsc_eta_lambda_joint_proposal.py`, `9/9` pass
  unchanged.
- **Real-data re-test** (same `3` real contexts, same production
  settings -- Adam, cosine LR `1e-3`->`1e-5`, `clip_norm=5`, `1000`
  epochs): loss went `2755.14 -> 156.41`, still declining at the final
  epoch (not yet plateaued), and now **decisively below** the diagonal-Gaussian
  baseline (`304.3`) -- exactly the expected signature of a flow that can
  now actually learn the real posterior's cross-dimensional correlation
  structure (spatial/factor correlation a diagonal-only baseline cannot
  represent), which an untrained-flow run could never have captured
  regardless of the encoder's quality.

| Stage | Loss on real 3-context data (1000 epochs, production settings) |
|---|---:|
| Original (broken flow training, unfixed encoder) | `338.54` (200 epochs, matches production run) |
| Encoder fixed, flow still untrained | `337.45` |
| Encoder fixed, flow untrained, diagonal-target test | `337.53` |
| **Both bugs fixed** | **`156.41`**, still decreasing |
| (reference) trivial diagonal-Gaussian baseline | `304.3` |

## Conclusion

Both the encoder-informativeness issue and the `trainable_variables`
aggregation bug are real, fixed, and locally validated; the second issue
was the dominant cause of the flat production-training loss. The
`58`-context production checkpoint from
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_production_training_complete_2026-09-13.md`
was trained under the broken code and should be discarded, not carried
into Fixed Validation. Retraining does not require any new MCMC -- the
existing `58` eligible contexts' `posterior.h5` shards on LUMI (job
`21910928`) remain valid teacher draws regardless of this proposal-side
fix, so
`examples/run_eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus.py`
can be re-run as-is against the fixed code to produce a corrected
checkpoint at negligible additional compute cost.
