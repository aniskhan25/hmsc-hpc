# Generative Neural-HMSC IID v3: Checkpoint Serialization Bug

Date: 2026-09-27

Protocol: `generative_neural_hmsc_iid_probit_v3_plain_elbo`

## Summary

Both of the v3 scripts that persist `GenerativeIidOrbitPosteriorModel`
weights to disk (`examples/run_generative_iid_v3_production_training.py`,
`examples/run_generative_iid_v3_fixed_validation_candidate.py`) used
`tf.train.Checkpoint(model=model)` directly. This silently drops
`self.blocks` -- the four `MaskedBipartiteAttentionBlock` encoder
layers, held in a bare Python list in
`GenerativeIidOrbitPosteriorModel.__init__` (`generative_iid_v2.py`).
Confirmed directly via `tf.train.list_variables()` on the saved
checkpoint file: **34 real variable entries, zero referencing
`self.blocks` or `bipartite`**, out of the model's 154 trainable
variables. `checkpoint.restore(...).assert_existing_objects_matched()`
still passes cleanly -- the checkpoint file legitimately never
contained those variables, so nothing is "unmatched" from either
side's perspective.

This is the same failure mode already on file in memory as
`feedback_checkpoint_plain_list_of_layers.md` ("tf.train.Checkpoint
silently drops sublayer weights held in a bare Python list; wrap in
tf.keras.Sequential"), now confirmed concretely in this exact model
class.

## How this was found

Fixed Validation candidate smoke-testing against the scale-cap-fix
retrain (job `22364100`) showed the same degenerate-posterior
signature as the original pre-fix checkpoint (association-truth
correlation near zero, no real improvement despite the fix). Directly
inspecting the encoder's raw output (bypassing the candidate script's
sampling) revealed the forward pass was **not deterministic across
repeated fresh-process invocations** on the identical checkpoint,
inputs, and weights -- while being bit-identical across repeated calls
*within* one process. That signature (stable within a process, varies
freshly is per-process) is the signature of some model state never
being restored from checkpoint and instead sitting at whatever random
initialization that process's construction gave it. Per-variable
checksum diffing across two fresh processes isolated the exact 120
variables involved (all attention-block sublayers -- Dense kernels,
LayerNorm gamma/beta, feed-forward blocks -- for all four blocks);
`tf.train.list_variables()` on the checkpoint file then confirmed
those variables are simply absent from the file, not merely
mis-restored.

## Blast radius

- **Not a bug in `generative_iid_v2.py`'s design or in v1/v2's own
  historical qualification runs.** `pyhmsc/neural/generative_iid_artifact.py`
  (v1/v2's own persistence layer, `GenerativeIidInference`) uses
  `model.save_weights()`/`model.load_weights()` (Keras's own
  serialization, which walks all sublayers including bare-list
  ones) -- not raw `tf.train.Checkpoint`. v1/v2's own frozen results are
  unaffected. No change to `generative_iid_v2.py` or `generative_iid.py`
  was needed or made, consistent with the branch closure audit's rule
  against modifying either qualified baseline in place.
- **Both v3 production checkpoints saved so far are unusable for Fixed
  Validation.** Job `22356758` (pre-scale-cap-fix) and job `22364100`
  (post-fix) both saved via the broken method -- every checkpoint-restore-based
  evaluation against either (the original degenerate-posterior finding,
  and this retrain's smoke check) was scoring a model with **four
  randomly-initialized attention blocks**, not the actually-trained
  ones. The real trained attention-block weights only ever existed
  in-memory on the LUMI compute node during each job and are gone now --
  there is no way to recover them from the saved files.
- This means the original "degenerate posterior, encoder scale drifted
  unboundedly" diagnosis that motivated the scale-cap fix is now in
  question: it may have been entirely (or partly) an artifact of
  evaluating random attention weights, not a real consequence of hard
  clipping's gradient-masking. The gradient-masking mechanism itself
  (`tf.clip_by_value` having zero gradient once samples saturate the
  clip) is still a real, independently-diagnosed phenomenon from the
  go/no-go review's own stress testing, and the soft-cap fix is still
  good practice -- but its necessity/effect specifically on the
  degenerate-posterior finding is unconfirmed, since that finding's own
  evaluation was confounded by this separate bug.

## Fix

Switch both scripts to `model.save_weights(path)` /
`model.load_weights(path)` (`.weights.h5`, matching v1/v2's own
`GENERATIVE_IID_WEIGHTS` naming convention in
`generative_iid_artifact.py`), not `tf.train.Checkpoint`. Verified via:

1. A standalone round-trip test: train a fresh
   `GenerativeIidOrbitPosteriorModel`, checksum all 154 trainable
   variables, `save_weights`, load into a second fresh model instance,
   re-checksum -- all 154/154 match exactly.
2. An end-to-end test matching the real scripts' actual code path:
   train 10 real gradient steps on a real batch, sample the posterior,
   save, restore into a fresh model, sample again with the same seed --
   maximum absolute difference between the two draws sets: `0.0`
   (bit-identical).

Also strengthened `run_generative_iid_v3_fixed_validation_candidate.py`'s
own restore sanity check: it previously checked only
`trainable_variables[0]`'s checksum changed after restore, which
happened to live outside `self.blocks` and so could not have caught
this bug even in hindsight. It now checks every trainable variable's
checksum individually.

## Decision

Re-run production training a third time with the corrected
serialization, so Fixed Validation can finally evaluate a checkpoint
that actually contains its trained attention-block weights. This
re-run keeps the scale-cap fix in place (still good practice
independent of this bug) and reuses the same `851200M` ledger
contexts, since this is a persistence-layer bug fix, not a new
redesign.
