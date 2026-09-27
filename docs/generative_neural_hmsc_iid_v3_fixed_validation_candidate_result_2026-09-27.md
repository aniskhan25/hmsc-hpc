# Generative Neural-HMSC IID v3: Fixed Validation Candidate-Only Result

Date: 2026-09-27

Protocol: `generative_neural_hmsc_iid_probit_v3_plain_elbo`

Decision: `fixed_validation_candidate_gates_failed`

## Scope

Stage 3 of `docs/generative_neural_hmsc_iid_v3_preregistration_2026-09-25.md`,
candidate-only gates (marginal coverage, association-vs-truth,
predictive coverage) -- the MCMC-comparator gate and no-latent-ablation
gate are not scored here (see Non-Claims). All 324
`fixed_validation_contexts` (`851300001`-`851300324`) scored, against
the checkpoint from production training job `22372220` (200 epochs,
final loss `1510.1`, zero non-finite values) -- the first v3 checkpoint
whose persistence was independently confirmed to actually contain its
trained attention-block weights (see
`docs/generative_neural_hmsc_iid_v3_checkpoint_serialization_bug_2026-09-27.md`).
Full run: `examples/run_generative_iid_v3_fixed_validation_candidate.py`,
raw output `docs/generative_neural_hmsc_iid_v3_fixed_validation_candidate_2026-09-27.json`.

## Result

| Gate | Value | Threshold | Pass |
|---|---|---|---|
| `beta_coverage_95` | 0.285 | [0.925, 0.975] | **FAIL** |
| `r_coverage_95` | 0.422 | [0.90, 0.98] | **FAIL** |
| `alpha_coverage_95` | 0.046 | [0.90, 0.99] | **FAIL** |
| `log_tau_coverage_95` | 0.127 | [0.90, 0.99] | **FAIL** |
| `association_truth_correlation_median` | 0.156 | >= 0.65 | **FAIL** |
| `association_truth_correlation_p10` | -0.001 | >= 0.25 | **FAIL** |
| `site_richness_90_coverage` | 0.934 | [0.84, 0.96] | pass |

6 of 7 candidate-only gates fail, all decisively (not marginally) --
coverage values are `3`-`20`x below their lower thresholds, and the
association-truth correlation (the core scientific claim: can the
candidate recover the true species-association structure) sits at
`0.156` median against a required `0.65`, with a `p10` of essentially
zero (`-0.001` against a required `0.25` -- meaning at least 10% of
contexts show *no* association recovery at all).

The failure mode here is **underdispersion** (posterior too narrow,
missing the true value), the opposite direction from both prior
(bug-confounded) evaluations' overdispersion. Predictive/structural
gates not tied to posterior width (`site_richness_90_coverage`) pass
cleanly, and `masked_cell_brier_mean`/`masked_cell_log_loss_mean`
(`0.187`/`0.555`) are unremarkable, not pathological -- so this is not
a repeat of the numerical-degeneracy pattern from either earlier
(confounded) checkpoint. This is a real, clean, decisive statistical
failure: the trained encoder does not recover the joint model's
association structure or produce calibrated marginal uncertainty, on
a checkpoint now independently confirmed to actually contain its
trained attention-block weights.

## Decision

**Candidate-only gates fail, decisively.** Per the preregistration's
stop rule (one redesign/fix attempt already used -- the scale-cap fix,
now confirmed on an uncorrupted checkpoint rather than the two
bug-confounded evaluations that preceded it), this closes the
candidate-only evaluation of `generative_neural_hmsc_iid_probit_v3_plain_elbo`
as failed. The MCMC-comparator gate and no-latent-ablation gate are not
run, since a candidate that already fails its own association-vs-truth
gate this decisively cannot be rescued by either (both are stricter or
orthogonal checks, not weaker ones).

## Explicit Non-Claims

- Does not claim the go/no-go review's own architectural conclusions
  (orbit-averaging representation avoids the no-latent collapse,
  finite mixed-shape optimization holds) are wrong -- those were
  re-verified directly on real batches, not via checkpoint round-trip,
  and are unaffected by the serialization bug.
- Does not claim the scale-cap fix was ineffective -- it may well have
  prevented the specific unbounded-drift failure mode it targeted
  (both bug-confounded evaluations showed *overdispersion*; this
  clean evaluation shows *underdispersion* instead, a qualitatively
  different problem). What it does not do is produce a calibrated,
  association-recovering posterior.
- Does not attempt a second architectural redesign. Per the branch
  closure audit's terminal stop rule, further redesign of this
  specific representation is not automatically authorized -- this
  result should go back to the user for a direction decision, the
  same as every other decisive negative result in this research
  thread (independence M-H, per-factor M-H, HMC efficiency).
