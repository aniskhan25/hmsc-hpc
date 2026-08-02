# NIS-HMSC v0.1 Milestone 1 Disposable Gate

Date: 2026-08-02

Protocol: `neural_hmsc_importance_sampling_v0_1`

Decision: `disposable_gate_operational_pass`

## Scope

This is the first stage of Milestone 1 to open a seed from the sealed ledger
in `docs/neural_hmsc_importance_sampling_v0_1_seed_audit_2026-08-01.json.md`.
Per the preregistration's Disposable Gate section, this stage is operational
only: it establishes plumbing correctness and does not select architecture,
objective, or gate thresholds. The full machine-readable result is
`docs/neural_hmsc_importance_sampling_v0_1_disposable_gate_2026-08-02.json`,
produced by `examples/run_nis_hmsc_v0_1_disposable_gate.py`.

## Seeds Opened

From the reserved `810M` block:

- disposable training contexts `810000001`-`810000009` (all 9) — opened.
- disposable training teacher chain seeds — 9 of the reserved 36
  (`810100001`-`810100009`, one per context, two native-Gibbs chains each) —
  opened. The remaining reserved seeds in this block (`810100010`-
  `810100036`) are unused headroom, not consumed.
- flow network/shuffle seeds `810900001`-`810900002` (both) — opened.

No seed from `811M`-`813M` (production training, fixed validation, reserved
evaluation) was opened. No role borrowed or reused a seed from another
protocol's range.

## Disposable Factorial: Concrete Values Fixed Here

The preregistration named `covariate_mean`/`covariate_scale`/`intercept_mean`
as the allowed knobs for the 9-cell factorial but did not enumerate concrete
values for every cell (only "none", via the simulator's defaults, and
"strong", via the existing `FIXED_EFFECT_OOD_REGIMES["covariate_shift"]`
preset, existed anywhere in this codebase beforehand). The "moderate"
covariate-shift tier and every `intercept_mean` prevalence tier are fixed for
the first time in `examples/run_nis_hmsc_v0_1_disposable_gate.py`:

| Covariate shift | covariate_mean | covariate_scale |
|---|---:|---:|
| none | 0.0 | 1.0 |
| moderate | 1.0 | 1.25 |
| strong | 2.0 | 1.5 |

| Prevalence | intercept_mean |
|---|---:|
| rare | -1.5 |
| moderate | 0.0 |
| common | 1.5 |

This is exactly why the Disposable Gate is operational-only: these values
need only be exact and reproducible for a plumbing check, not calibrated to a
target prevalence band. Any later stage that depends on a specific prevalence
target must fix that separately.

## Results

All 9 corpus fingerprints (SHA-256 of `X`, `Y`, `truth_beta`) are distinct and
recorded in the JSON report. For each context, two native-Gibbs teacher
chains (`samples=60, transient=60, thin=1`) ran to completion with finite
`Beta` draws at the declared shape `[2, 60, 3, 75]`.

Oracle finiteness on the disposable teacher draws (this reconfirms
finiteness on these exact seeded fixtures; the authoritative correctness
check remains the standing parity tests in
`tests/test_neural_hmsc_importance_sampling_oracle_parity.py`, which are
independent of any specific seed):

| Context | Covariate shift | Prevalence | Oracle log-target range |
|---|---|---|---|
| `810000001` | none | rare | `[-1349.9, -1236.5]` |
| `810000002` | none | moderate | `[-1651.4, -1593.7]` |
| `810000003` | none | common | `[-1238.2, -1164.2]` |
| `810000004` | moderate | rare | `[-1826.0, -1541.8]` |
| `810000005` | moderate | moderate | `[-1997.3, -1757.4]` |
| `810000006` | moderate | common | `[-1825.1, -1557.4]` |
| `810000007` | strong | rare | `[-2955.7, -2215.8]` |
| `810000008` | strong | moderate | `[-2774.3, -2018.0]` |
| `810000009` | strong | common | `[-3017.6, -2316.9]` |

All finite; no non-finite value anywhere in the run.

Flow plumbing (`FixedEffectFlowProposal`, hidden units reduced to 32 for this
disposable smoke check only):

- sample and log_prob at the declared shape: finite.
- one gradient step against pooled disposable teacher draws: finite
  gradients, nonzero weight movement confirmed (`nonzero_optimizer_movement:
  true`) — this is plumbing only, not a qualification training run.
- checkpoint roundtrip via `tf.train.Checkpoint` (not `Model.save_weights`,
  which does not apply to this subclassed model driven through
  `.sample()`/`.log_prob()` rather than `__call__`): variable-value manifest
  hash identical before and after save/restore
  (`7920bca5f484006193db9abb5d0d3d29b33390a99a7427f44c6ca9843475bf8e`).

## Conclusion

`disposable_gate_operational_pass`. All disposable checks are finite and
operational; the candidate is not closed. Per the stop rules, this result
selects no model, architecture, objective, or gate threshold, and qualifies
nothing. The next authorized step is a separate decision to open production
training (`811M`) and generate the real 72-context corpus plus its
Python-MCMC teacher chains — this has not been authorized or started.
