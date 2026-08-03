# NIS-HMSC v0.1 Milestone 1 Fixed Validation: Terminal Failure

Date: 2026-08-04

Protocol: `neural_hmsc_importance_sampling_v0_1`

Decision: `fixed_validation_fail`

LUMI job: `20659060`, `small` partition (CPU), elapsed `00:48:49`. Clean exit
(`0:0`) — this is a real result, not a crash. Full report:
`nis_hmsc_v0_1_fixed_validation_20659060.report.json` (LUMI scratch; the
machine-readable artifact is not tracked in this repository per its
`.gitignore`, matching the disposable-gate/production-training reports).

## What ran

`examples/run_nis_hmsc_v0_1_fixed_validation.py` scored the trained checkpoint
from production training (job `20596865`,
`docs/neural_hmsc_importance_sampling_v0_1_production_training_complete_2026-08-03.md`)
against `native_gibbs` on 27 fresh contexts from the sealed `812M` block,
using the same recalibrated MCMC settings as production
(`transient=40000, thin=80, samples=500, chains=4`). `native_gibbs` was
valid (split R-hat `<= 1.05`, bulk ESS `>= 200`) on all 27/27 contexts, so
the reference itself is trustworthy. All computations were finite on 27/27
contexts.

## Result: every gate failed

| Gate | Result | Required | Pass? |
|---|---:|---:|:---:|
| ESS ratio | `0.0005` | `>= 0.10` | no |
| Pareto `k̂` | `1.265` | `<= 0.7` | no |
| `Beta` posterior-mean correlation | `0.848` | `>= 0.95` | no |
| Truth RMSE ratio | `1.213` | `<= 1.10` | no |
| SBC coverage | `0.010` | `[0.925, 0.975]` | no |
| Median 95% interval overlap | `0.0` | `>= 0.80` | no |
| Brier ratio | `1.325` | `<= 1.05` | no |
| Log-loss ratio | `1.634` | `<= 1.05` | no |
| Efficiency (evals ratio) | not scored | `<= 0.20` | n/a (parity failed first) |

## Diagnosis

The two most severe numbers point at the same root cause. **ESS ratio of
`0.0005`** on 2000 proposal draws means the effective sample size is
approximately 1 — the self-normalized importance weights collapsed onto a
single dominant draw, exactly the failure mode Pareto `k̂` (`1.265`, far
past the `0.7` unreliable-tail threshold) is designed to catch. **Median
interval overlap of `0.0`** means the neural candidate's own 95% credible
interval and `native_gibbs`'s essentially never overlap at all across any
of the 27 x 75 x 3 = 6075 (context, species, coefficient) triples. Together
these say the trained flow's proposal density is in a substantially
different location/scale than the true posterior on fresh contexts — SNIS
reweighting cannot rescue a proposal that far off at a 2000-draw budget; it
correctly reports itself as unreliable rather than silently returning a
plausible-looking but wrong answer.

The correlation (`0.848`) and truth-RMSE ratio (`1.213`) are much less
catastrophic than the ESS/overlap numbers — the flow's *point* estimates
retain real, if noisy, signal. This pattern (usable point estimates, useless
uncertainty) echoes the same "fast but wrong" pattern to which
`generative_neural_hmsc_iid_v1` failed as recorded in
`docs/generative_neural_hmsc_iid_v1_502m_failure_2026-07-30.md`, at smaller
scale and for a much simpler (fixed-effect-only) model.

One plausible (not confirmed) contributing hypothesis: the final training
loss (`185.55`, per 12-context batch, summed over 3 covariates x 75 species)
is in the same order of magnitude one would expect from fitting a rough
per-coefficient marginal approximation to the `Beta` prior
(`Normal(0, 0.75)`) rather than a sharply context-conditioned posterior —
consistent with a flow that partially under-uses the encoder's per-context
signal. This has not been diagnosed further and is not confirmed; it is
recorded as a hypothesis for any future redesign, not a finding.

## What this does and does not mean

This does not, on its own, mean the encoder/flow architecture is
unsalvageable, or that importance sampling is the wrong correctness
mechanism for this class of problem. It does mean: **this specific trained
checkpoint, at this training configuration (200 epochs, 72 contexts, current
objective/architecture), does not produce a usable posterior approximation
on fresh contexts.** Every parity gate failed, and the efficiency gate
correctly was never scored, since parity is a prerequisite.

## Stop rules in force

Per the preregistration's own stop rules:

> A fixed-validation failure keeps reserved and real-data blocks sealed.

No seed from `813M` (reserved evaluation) has been opened, and none should
be, until a genuinely new attempt earns it. No post-hoc calibration, gate
tuning, threshold tuning, or architecture sweep is permitted against this
checkpoint under this preregistration. Any further attempt on this
representation requires a new preregistration and fresh seeds, matching the
"one permitted representation redesign" discipline used throughout this
project's other closed milestones (M53A, M54, M56, M57, generative iid v1,
generative iid v2).
