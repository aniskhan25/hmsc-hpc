# Eta/Lambda Joint-Proposal v0.1 Milestone 1 Production Training: Complete (With an Open Concern)

Date: 2026-09-13

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `production_training_complete_final_epoch_selected` (structurally
complete; loss-curve shape is an open, unresolved concern -- see below)

## Scope

Opens the sealed `840200M`/`840300M` production-training block reserved
in `docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_seed_audit_2026-09-07.json.md`.
Two LUMI jobs, both `small` (CPU) partition:

1. **Job `21910928`** (`docs/lumi_eta_lambda_joint_proposal_v0_1_production_training_sbatch.sh`):
   generated the teacher-chain corpus. All `72` contexts' MCMC completed
   (`225512.7s`, `~62.6h`), `58/72` (`80.6%`) eligible -- two short of the
   script's own unvalidated `--min-eligible-contexts=60` default (not
   specified anywhere in this protocol's preregistration), so this job's
   own decision was `production_training_closed_insufficient_eligible_contexts`
   and it did not train.
2. **Job `22015353`** (`docs/lumi_eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus_sbatch.sh`,
   `examples/run_eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus.py`):
   loaded the `58` eligible contexts' already-computed `posterior.h5`
   shards directly (`HmscFit.from_file`, no MCMC re-run), independently
   re-verified every context's dataset fingerprint and recomputed
   eligibility before trusting it (all `58/58` matched the original run
   exactly), then ran the training phase. `88.97s` train wall-clock,
   `134s` total job wall-clock.

Per the Frozen Training Objective section's role rule, this stage fits
the frozen encoder and MAF flow proposal only, via conditional
maximum-likelihood density estimation -- it never invokes the
Metropolis-Hastings machinery; that is Fixed Validation, a separate,
later, not-yet-authorized stage.

## Why Two Jobs: See the Smoke-Test Diagnosis Doc

`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_production_training_smoketest_diagnosis_2026-09-09.md`
records the full chain of events: the original `45000`-sweep teacher
budget's local smoke test found only `1/4` real contexts eligible,
re-calibration to `180000` sweeps/chain resolved this on the same `4`
contexts (`4/4` eligible), a first LUMI attempt (job `21909569`) was
cancelled after `2` chains once a report-loss-on-timeout gap was found
and fixed, and the corrected job (`21910928`) ran to completion but
landed at `58/72` -- below the (unvalidated) `60`-context default. Rather
than discard `~62.6h` of real, valid MCMC compute and resubmit from
scratch for two more contexts, job `22015353` trained on the existing
`58`-context corpus directly.

## Training Result

`58` eligible contexts, `200` epochs, batch size `12` contexts,
`draws_per_step=256`, Adam with cosine-decayed LR (`1e-3` -> `1e-5`),
global gradient-norm clip `5.0`, hidden units `64` (all frozen per the
preregistration, carried over unvalidated from NIS-HMSC/`flow_transport_v0_1`
as a starting point):

| Epoch | Loss |
|---:|---:|
| 0 | `340.684` |
| 20 | `338.715` |
| 40 | `338.811` |
| 60 | `338.453` |
| 80 | `338.587` |
| 100 | `339.219` |
| 120 | `338.730` |
| 140 | `338.780` |
| 160 | `339.065` |
| 180 | `338.184` |
| 199 (final) | `338.540` |

Loss finite throughout (`finite_final_loss=true`). Checkpoint saved and
manifest-hashed:
`be1e05026e74ed9bcf873e015c6de19cf477e4ce3159ab7f1848bea026298b31`
(network seed `840900001`, shuffle seed `840900002`), at
`/scratch/project_462000131/anisrahm/hmsc-hpc-runs/eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus_22015353/checkpoint/`
on LUMI.

## Open Concern: The Loss Curve Does Not Look Like Learning

Unlike `flow_transport_v0_1`'s own production training (loss `7.988` ->
`2.721`, a `66%` reduction with a clear steep-then-flattening shape) or
NIS-HMSC's completed run, this loss is **essentially flat**: it moves
non-monotonically within a narrow band (`338.18`-`340.68`) for the entire
`200` epochs, a `~0.6%` net change from epoch `0` to the final epoch.
This is the first time this candidate's training objective has been run
at any real scale (the disposable gate exercised the M-H mechanism with
an untrained proposal, not a full training curve), so there is no prior
baseline on this protocol to compare against.

Two honest, currently indistinguishable explanations:

1. **A genuinely harder estimation problem.** The joint `(Eta, Lambda)`
   space here is `260`-dimensional (`100` sites x `2` factors, plus `2`
   factors x `30` species) versus `flow_transport_v0_1`'s simpler
   regression target -- a per-dimension NLL of `~1.30` nats
   (`338.5 / 260`) is not obviously unreasonable for data at
   roughly-standard-normal scale, and a randomly-initialized MAF may
   already sit close to that value before training meaningfully improves
   on it, if the conditional (context-dependent) structure is hard to
   extract at this hidden-unit budget (`64`, unvalidated, carried over
   from a different protocol).
2. **An optimization or implementation issue** -- e.g. the
   `grad_clip_norm=5.0` (also carried over unvalidated) clipping
   effective gradients into near-uselessness against a loss of this
   magnitude, or a conditioning-pathway bug that makes the context vector
   contribute little to the learned density, leaving the network stuck
   near the marginal (context-independent) fit.

This stage's own frozen role rule is "fit the encoder and MAF flow
proposal only" -- it explicitly does not pass or fail any quality
judgment, and per the preregistration's stop rules this result "selects
no model, architecture, objective, or gate threshold." Diagnosing which
of the two explanations above is correct is out of scope for this
document to resolve unilaterally; it is recorded here as an open,
unresolved concern to carry into whatever comes next, not glossed over.

## Explicit Non-Claims

Unchanged from the script's own recorded non-claim: production training
fits the encoder and MAF flow proposal only. It does not itself pass or
fail the Fixed Validation acceptance/parity/efficiency gates -- those are
a separate, later evaluation against independence M-H's real
requirements, not run by this script. `neural_posterior=false` and
`mh_target_corrected=true` throughout: this checkpoint is a proposal,
never a standalone posterior. A finite loss says the network is
numerically stable; given the flat curve above, it does **not** yet say
the network learned anything useful -- that is squarely an open question,
and Fixed Validation's own acceptance-rate gate is likely to be the most
direct empirical signal on it (an untrained proposal's disposable-gate
acceptance rate was `10%`; if this trained checkpoint does not clear that
bar by a wide margin, the flat loss above is the leading suspect).

## Conclusion

`production_training_complete_final_epoch_selected`, structurally. The
next authorized step is a separate decision to open Fixed Validation
(`840400M`/`840500M`/`840800M`) -- evaluating M-H acceptance rate,
posterior-mean correlation, and efficiency on Eta/Lambda against fresh
contexts and a to-be-generated gold-standard reference chain -- this has
not been authorized or started. Given the open loss-curve concern above,
whether to proceed straight to Fixed Validation (letting its own gates
empirically resolve the concern) or to first investigate the flat loss
further (e.g. a toy-problem sanity check of the training mechanics, or an
ablation on `grad_clip_norm`/`hidden_units`) is a real choice being
reported here, not decided unilaterally.
