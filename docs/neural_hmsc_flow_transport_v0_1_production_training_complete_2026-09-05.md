# Flow-Transport v0.1 Milestone 1 Production Training: Complete

Date: 2026-09-05

Protocol: `neural_hmsc_flow_transport_v0_1`

Decision: `production_training_complete_final_epoch_selected`

## Scope

Opens the sealed `821M` production-training block reserved in
`docs/neural_hmsc_flow_transport_v0_1_seed_audit_2026-08-04.json.md`, per the
Frozen Training Objective section of
`docs/neural_hmsc_flow_transport_v0_1_preregistration_2026-08-04.md`. Per
that section's role rule, this stage fits the encoder and flow-matching
vector field only, via conditional flow matching -- no HMC, no RK4 forward
map, no evaluation against `identity_hmc`/`warm_start_only`/`native_gibbs`
controls. Full script: `examples/run_flow_transport_v0_1_production_training.py`.
LUMI job: `docs/lumi_flow_transport_v0_1_production_training_sbatch.sh`,
job ID `21746648`.

## Run

Submitted to LUMI's `small` (CPU) partition, `2026-09-05T13:17:10` -
`2026-09-05T15:15:18`, elapsed `01:58:08` -- well inside the 12h budget, and
substantially faster than the local smoke test's linear extrapolation
(~7.3h estimated) suggested: LUMI's per-chain teacher-sampling cost measured
~15s versus the local ~26-30s, more than offsetting the four-separate-calls-
per-context overhead inherent to this protocol's seed design (see the sbatch
script's own comment, and the disposable-gate doc, for why this protocol
makes 4 single-chain `sample()` calls per context rather than NIS-HMSC's one
4-chains-in-one-call). MCMC generation: `6868.1s` (~1h54m). Training:
`187.9s` (~3m8s) for the full 200 epochs -- fast, since flow-matching's
regression loss has no autoregressive coupling-flow forward pass to run per
step, unlike NIS-HMSC's MADE-based density objective.

The sbatch script's post-run validation block passed every check
(`protocol`, `stage`, `full_scale`, `n_contexts == 72`,
`teacher_mcmc.thin == 80`, `teacher_mcmc.chains == 4`,
`eligibility_bar.max_split_rhat == 1.05`, `eligibility_bar.min_bulk_ess ==
200.0`, `decision_recorded`).

## Eligibility: 72/72 (100%)

Every one of the 9 factorial cells cleared the eligibility bar
(`max_split_rhat <= 1.05`, `min_bulk_ess >= 200`) on all 8 of its contexts,
with the worst cell keeping real headroom rather than barely scraping past:

| Cell (covariate shift, prevalence) | n | max split R-hat range | min bulk ESS range |
|---|---:|---|---|
| none, rare | 8 | `1.0036`-`1.0050` | `1178.1`-`1399.9` |
| none, moderate | 8 | `1.0031`-`1.0049` | `1272.8`-`1545.2` |
| none, common | 8 | `1.0032`-`1.0049` | `1134.3`-`1443.4` |
| moderate, rare | 8 | `1.0030`-`1.0055` | `772.4`-`1409.0` |
| moderate, moderate | 8 | `1.0031`-`1.0058` | `1168.2`-`1471.0` |
| moderate, common | 8 | `1.0036`-`1.0069` | `1063.2`-`1306.4` |
| strong, rare | 8 | `1.0051`-`1.0207` | `314.2`-`739.8` |
| strong, moderate | 8 | `1.0046`-`1.0121` | `432.9`-`908.7` |
| strong, common | 8 | `1.0059`-`1.0148` | `439.0`-`791.1` |

Overall worst case: max split R-hat `1.0207` (bar `1.05`), min bulk ESS
`314.2` (bar `200`) -- both in the `strong`-covariate-shift/`rare`-prevalence
cell, the hardest cell in the factorial, as expected. This is a materially
cleaner result than NIS-HMSC's first production attempt at the identical
factorial and teacher-MCMC settings, which needed a full recalibration cycle
after getting only 19/72 eligible
(`docs/neural_hmsc_importance_sampling_v0_1_production_training_811m_2026-08-02.md`);
here, the settings inherited unchanged from that recalibration cleared
100/100% of contexts on the first attempt, as the preregistration's Frozen
Training Objective section anticipated ("already proven to reach the
eligibility bar (72/72) across this exact factorial").

## Training

Adam, 200 epochs, batch size 12 contexts, `1e-3` initial learning rate with
cosine decay to `1e-5`, global gradient-norm clip `5.0`, hidden units `64`
(all frozen per the preregistration). Loss finite throughout and decreased
monotonically:

| Epoch | Loss |
|---:|---:|
| 0 | `7.988` |
| 20 | `3.535` |
| 40 | `3.328` |
| 60 | `3.171` |
| 80 | `3.020` |
| 100 | `2.902` |
| 120 | `2.823` |
| 140 | `2.772` |
| 160 | `2.742` |
| 180 | `2.731` |
| 199 (final) | `2.721` |

The loss curve's shape -- steep early drop, then a long, flattening tail --
is consistent with a regression objective converging normally, not with
divergence or collapse.

Checkpoint saved and manifest-hashed:
`1157d39301ef58ddc542b43c983fd059af2fd18e9f7f6f83d7b0b2d6770cedcc`
(network seed `820900001`, shuffle seed `820900002`), at
`/scratch/project_462000131/anisrahm/hmsc-hpc-runs/flow_transport_v0_1_production_training_21746648/checkpoint/`
on LUMI.

## Explicit Non-Claims

Unchanged from the script's own recorded non-claim: production training fits
the encoder and flow-matching vector field only. It does not itself pass or
fail the Fixed Validation acceptance/parity/efficiency gates -- those are a
separate, later evaluation against the `identity_hmc`, `warm_start_only`,
and `native_gibbs` controls (none of which are trained), not run by this
script. `neural_posterior = false` and `mcmc_target_corrected = true`
throughout: this checkpoint is a transport, never a standalone posterior. A
finite, decreasing flow-matching loss says the network learned *something*
about the teacher draws; it says nothing yet about HMC acceptance rate,
posterior-mean correlation, SBC coverage, or the efficiency gate -- all of
which remain open questions for Fixed Validation.

## Conclusion

`production_training_complete_final_epoch_selected`. Per the stop rules,
this result selects no model, architecture, objective, or gate threshold. The
next authorized step is a separate decision to open Fixed Validation
(`822M`) -- evaluating `flow_transport_hmc` against `native_gibbs`,
`identity_hmc`, and `warm_start_only` on 27 fresh contexts against the same
eight gates that NIS-HMSC failed on all counts
(`docs/neural_hmsc_importance_sampling_v0_1_fixed_validation_terminal_result_2026-08-04.md`)
-- this has not been authorized or started.
