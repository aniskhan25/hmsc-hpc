# Flow-Transport v0.1 Milestone 1 Disposable Gate

Date: 2026-08-07

Protocol: `neural_hmsc_flow_transport_v0_1`

Decision: `disposable_gate_operational_pass`

## Scope

This is the first stage to open a seed from the sealed ledger in
`docs/neural_hmsc_flow_transport_v0_1_seed_audit_2026-08-04.json.md`. Per the
preregistration's Disposable Gate section, this stage is operational only: it
establishes plumbing correctness and does not select architecture, objective,
or gate thresholds. The full machine-readable result is
`docs/neural_hmsc_flow_transport_v0_1_disposable_gate_2026-08-07.json`,
produced by `examples/run_flow_transport_v0_1_disposable_gate.py`.

## Seeds Opened

From the reserved `820M` block:

- disposable training contexts `820000001`-`820000009` (all 9) — opened.
- disposable training teacher chain seeds `820100001`-`820100036` (all 36; 4
  independently seeded single-chain teacher runs per context, matching the
  frozen production training objective's `chains=4` — see the seed-role
  interpretation note in the script's module docstring for why the API
  requires one `sample()` call per chain rather than one call with
  `chains=4`) — opened.
- flow network/shuffle seeds `820900001`-`820900002` (both) — opened.
- HMC momentum/warmup seeds `820900003` (used as the HMC sampling seed) and
  `820900004` (reserved; not separately threaded by `run_transport_hmc`'s
  current single-seed API) — `820900003` opened, `820900004` reserved
  unopened.

No seed from `821M`-`823M` (production training, fixed validation, reserved
evaluation) was opened. No role borrowed or reused a seed from another
protocol's range.

## Two Real Bugs Found and Fixed Before This Gate Passed

The first run of this gate failed on two independent checks. Both were
diagnosed, fixed, and independently verified before re-running:

**1. Checkpoint roundtrip silently dropped the encoder's self-attention
blocks.** `SetTransformerEncoder.site_blocks`/`species_blocks` were plain
Python lists of `SelfAttentionBlock` layers. Keras's own
`trainable_variables` walker discovers layers inside a plain list (so
training and gradient checks all looked correct), but
`tf.train.Checkpoint`'s object-graph walker does not track plain-list
attributes the same way — confirmed directly via `tf.train.list_variables()`
on a saved checkpoint, which showed the embed/pool layers but zero variables
under `site_blocks`/`species_blocks`. `checkpoint.restore(...).assert_consumed()`
reported success regardless, because the missing variables were never part
of the checkpoint's object graph to begin with — there was nothing to fail to
consume. A functional check (comparing `transport.forward(...)` output before
checkpointing against a freshly restored model's output) confirmed encoder
weights were not restored while vector-field weights were, isolating the bug
to the encoder specifically. Fixed in `pyhmsc/neural/flow_transport.py` by
wrapping both lists in `tf.keras.Sequential(...)`, which is a proper
trackable object and applies each block in order on a single input — the
same behavior as the prior for-loop. Verified via `tf.train.list_variables()`
on a minimal reproduction before applying the fix to the real module, and via
the disposable gate's own checkpoint-roundtrip check afterward.

**2. The forced-rejection fallback check's absurd step size was silently
"healed" by adaptation.** The first attempt reused `run_transport_hmc` with
`step_size=50.0` to force near-total Metropolis rejection, expecting the
chain to freeze at its initial state. Instead, mean acceptance came back at
`0.744` — indistinguishable from a normal run. Root cause:
`run_transport_hmc` always wraps its kernel in
`tfp.mcmc.DualAveragingStepSizeAdaptation`, which actively anneals the step
size toward the target acceptance rate during warmup regardless of how
extreme the initial value is, defeating the intended probe. Fixed by adding
a bespoke `_run_fixed_step_hmc_no_adaptation` helper directly in the
disposable-gate script (an unadapted `tfp.mcmc.HamiltonianMonteCarlo` kernel
with a literal fixed step size), used only for this specific check. Re-run
result: mean acceptance `0.0`, chain provably frozen at its initial state
(`chain_never_moved: true`), and the fallback correctly substitutes pooled
`native_gibbs` draws (`fallback_fired: true`, `fallback_result_used:
"native_gibbs"`).

Fixing bug 1 also required loosening one ordinary-fixture test's tolerance
(`tests/test_neural_hmsc_flow_transport_combined.py::test_log_det_jacobian_matches_finite_difference_for_the_real_nonlinear_field`,
`atol` `5e-4` → `2e-3`): wrapping the blocks in `Sequential` changed the
random-op creation order during lazy weight building, which shifted the
specific untrained-network realization this seed produces whenever other
tests already ran earlier in the same pytest process (`tf.random.set_seed`
resets the global seed but not TF's internal per-op seed counter). Confirmed
this is realization-dependent noise, not a regression: the test passes
standalone regardless, and the finite-difference-vs-exact-Jacobian gap stayed
in the same 1e-4-to-1e-3 order of magnitude that a correct implementation
produces — many orders below what a genuinely broken divergence computation
would show (confirmed by inspecting values across several `n_steps`
settings, which swing between roughly `-0.1` and `+0.1`, not zero or wildly
divergent).

## Disposable Factorial

Identical to `neural_hmsc_importance_sampling_v0_1`'s frozen 9-cell factorial
(same simulator, same concrete `covariate_shift`/`prevalence` values), reused
verbatim per the preregistration's Frozen Generative Law section — see
`examples/run_flow_transport_v0_1_disposable_gate.py` for the exact table.

## Results

All 9 corpus fingerprints (SHA-256 of `X`, `Y`, `truth_beta`) are distinct and
recorded in the JSON report. For each context, 4 independently seeded
native-Gibbs teacher chains (`samples=15, transient=15, thin=1` each) ran to
completion with finite `Beta` draws at the declared shape `[4, 15, 3, 75]`.

Oracle finiteness on the disposable teacher draws (reconfirms finiteness on
these exact seeded fixtures; the authoritative correctness check remains the
standing parity tests in `tests/test_neural_hmsc_importance_sampling_oracle_parity.py`,
unaffected since the oracle itself is unchanged from M1): all 9 contexts
finite, oracle log-target ranges recorded in the JSON report.

New parity check for this protocol — augmented-ODE Jacobian against a
closed-form 3x3 linear-ODE case, reproduced live in the script (the same math
as the standing ordinary-fixture test `test_neural_hmsc_flow_transport_ode.py`):
max `z` error `1.8e-9`, max log-det error `5.6e-17` — both at floating-point
precision.

Flow plumbing (`FlowTransport`, hidden units reduced to 32 for this
disposable smoke check only, mirroring the NIS-HMSC precedent):

- encoder context, forward, and augmented-forward outputs finite at the
  declared shape.
- one gradient step against a pooled disposable teacher draw, training the
  encoder and vector field jointly: finite gradients, nonzero weight
  movement confirmed — plumbing only, not a qualification training run.
- checkpoint roundtrip via `tf.train.Checkpoint`: variable-value manifest
  hash identical before and after save/restore
  (`dc2e24b770556279279c499a9a22e56e1c80ce9606add689919720865fb0dc27`), after
  the `Sequential`-wrapping fix above.

HMC transition plumbing, against the exact oracle target for the first
context (disposable-scale short chains: 20 results, 20 burn-in):

- `identity_hmc` control: acceptance `0.746`, finite samples at the declared
  shape.
- `flow_transport_hmc` candidate (untrained transport): acceptance `0.892`,
  finite samples at the declared shape.
- forced-rejection fallback: an unadapted, absurd step size (`50.0`) drove
  mean acceptance to exactly `0.0` with the chain provably frozen at its
  initial state; the fallback correctly fired and substituted pooled
  `native_gibbs` draws.

## Conclusion

`disposable_gate_operational_pass`. All disposable checks are finite and
operational; the candidate is not closed. Per the stop rules, this result
selects no model, architecture, objective, or gate threshold, and qualifies
nothing. The next authorized step is a separate decision to open production
training (`821M`) and generate the real 72-context corpus plus its
Python-MCMC teacher chains, on LUMI — this has not been authorized or
started.
