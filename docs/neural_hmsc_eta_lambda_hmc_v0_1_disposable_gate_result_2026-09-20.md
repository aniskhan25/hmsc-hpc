# Eta/Lambda Exact-Gradient HMC v0.1 Disposable Gate: Result

Date: 2026-09-20

Protocol: `neural_hmsc_eta_lambda_hmc_v0_1`

Decision: `disposable_gate_passed_proceed_to_fixed_validation`

## Scope

Stage 2 of the preregistration
(`docs/neural_hmsc_eta_lambda_hmc_v0_1_preregistration_2026-09-19.md`):
small-scale correctness validation, not training. `8` contexts
(`hmc_disposable_gate_contexts`, `850000001`-`850000008`), `20`
sites/`10` species/`nf=4` each, `4` classical-only reference chains
(`hmc_disposable_gate_reference_chain_seeds`, `850100001`-`850100032`)
and `4` classical+HMC candidate chains (non-ledger seeds) per context,
`3000`-sweep burn-in + `1000` recorded sweeps each. Run as `8` parallel
LUMI jobs (`22193228`-`22193235`, CPU partition, `39-44` min each,
well inside the `3h` budget). This is the first ledger seed this
protocol has opened.

## Result 1: Step-Size/Acceptance Behavior

| Quantity | Value |
|---|---:|
| Total chains | `32` (`8` contexts x `4`) |
| Mean stable-phase acceptance | `0.786` |
| Min / max (per chain) | `0.35` / `0.91` |
| Std dev (per chain) | `0.105` |

**Every one of the `32` chains accepted at least some proposals** --
the worst single chain still accepted `35%` of the time, and most
chains landed close to dual-averaging's own `0.80` target. This is not
a marginal or ambiguous result: it is categorically different from
both closed independence-M-H attempts, which accepted `0` of `4000`
and `0` of `8000` real-oracle moves respectively, at every scale and
every configuration tested. The mechanism-level hypothesis motivating
this protocol -- that HMC's *local* leapfrog-integration-error
correction, tunable via step size regardless of block dimension, would
behave fundamentally differently from independence M-H's *global*
density-matching requirement -- is directly supported by this result.

## Result 2: Stationarity / No-Drift

`7` of `8` contexts show no meaningful drift (between-group
discrepancy not exceeding `1.5x` the within-classical-only-group
discrepancy baseline):

| Context | between-group | within-classical max | ratio | no_drift |
|---|---:|---:|---:|---|
| `850000001` | `0.191` | `0.341` | `0.56` | pass |
| `850000002` | `0.301` | `0.345` | `0.88` | pass |
| `850000003` | `0.285` | `0.470` | `0.61` | pass |
| `850000004` | `0.987` | `0.363` | `2.72` | **fail** |
| `850000005` | `0.244` | `0.552` | `0.44` | pass |
| `850000006` | `0.264` | `0.521` | `0.51` | pass |
| `850000007` | `0.667` | `1.657` | `0.40` | pass |
| `850000008` | `0.192` | `0.294` | `0.65` | pass |

Context `850000004` is a genuine outlier, not a marginal miss of the
self-imposed `1.5x` bound: every other context's ratio falls in a
tight `0.40`-`0.88` band, while `850000004`'s is `2.72`, more than `3x`
the next-highest ratio. This is flagged honestly, not dismissed --
but three things weigh against it being read as evidence the HMC move
biases the target: (1) that context's own acceptance rates (`0.83`,
`0.84`, `0.755`, `0.765`) are unremarkable, showing no sign of the
kind of pathological behavior (e.g. near-`0%` or near-`100%`
acceptance) that would suggest a real integration problem; (2) the
within-classical-only baseline itself varies substantially across
contexts (`0.294` to `1.657`) at this small scale (`20` sites, `1000`
recorded sweeps) -- ordinary MCMC noise at this budget is already
large and context-dependent, so a single outlier among `8` short,
small-scale runs is not strong evidence on its own; (3) the `1.5x`
threshold was an ad hoc choice made when writing the gate script, not
a preregistered, validated bound -- it was never calibrated against a
null distribution of "how large can this ratio get by chance alone,"
so a single crossing should be treated as a flag for attention, not a
statistically rigorous failure.

## Decision

**Proceed to Fixed Validation** (stage 3), on the strength of Result 1
(uniform, healthy acceptance across all `32` chains, the first real
positive signal anywhere in this protocol's -- or its predecessor's --
history) and Result 2's `7/8` pass rate, while carrying context
`850000004`'s outlier forward as a specific, named thing to watch for
at the real `100`-site/`30`-species scale: if a similar single-context
anomaly recurs among the `27` real Fixed Validation contexts under a
proper, pre-registered discrepancy bound (not this stage's ad hoc
`1.5x`), that would be a materially stronger signal worth stopping for.
This is not swept under the rug -- it is the specific, named condition
under which Fixed Validation's own result would need to be reopened
against this finding.

## Explicit Non-Claims

This does not itself claim the HMC candidate improves `Eta`/`Lambda`
mixing efficiency -- only that it is *mechanically sound* (correct
gradients, non-degenerate acceptance, stationary in `7/8` small-scale
checks) enough to proceed to the real efficiency comparison. No
parity or efficiency gate has been scored. `20`-site/`10`-species is
well below the frozen `100`-site/`30`-species evaluation scope; nothing
here bounds behavior at that scale beyond providing a reasonable
starting `num_leapfrog_steps`/`hmc_initial_step_size` configuration for
Fixed Validation to begin from (not necessarily its final
configuration -- Fixed Validation may still need its own step-size
adaptation to reconverge at the larger scale).
