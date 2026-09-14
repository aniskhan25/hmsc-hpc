# Eta/Lambda Joint-Proposal v0.1 Augmented-Sampler Harness: Ordinary-Fixture Validation

Date: 2026-09-14

Protocol: `neural_hmsc_eta_lambda_joint_proposal_v0_1`

Decision: `harness_validated_via_statistical_equivalence_not_bit_exact_reproduction`

## Scope

Validates `pyhmsc/neural/eta_lambda_augmented_sampler.py` (per
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_fixed_validation_plan_2026-09-14.md`)
with no M-H move inserted (`classical_gibbs` configuration) against the
real `hmsc.gibbs_sampler.GibbsSampler`. Non-ledger fixtures only (local
seeds `111`, `222`, `555`, `2001`, `777`, `12345`, no `840M` seed opened).

## Real Finding: `GibbsSampler.sampling_routine` Is Not Bit-Reproducible Against Itself

The original validation plan was bit-for-bit comparison at a fixed seed.
This was not achievable, but not because of a bug in the new harness --
calling the real `GibbsSampler.sampling_routine` **twice, in the same
process, with the same explicit `rng_seed`**, gives two **different**
results (`Beta`/`Eta` both differ). This is a `@tf.function`
retracing artifact: `tf.keras.utils.set_random_seed` resets the
*graph-level* seed, but individual random ops additionally combine an
*operation-level* seed assigned at op-creation time; retracing the
function a second time in the same process creates new ops with
different implicit operation-level seeds even though the global seed was
reset identically. The new harness (eager execution, no retracing) *is*
perfectly self-reproducible under the same test (`Beta`/`Eta` identical
across two calls with the same seed) -- confirming this is a property of
calling the classical sampler's `@tf.function` repeatedly in-process, not
a defect in the new code. Per this protocol's Non-Goals,
`hmsc/gibbs_sampler.py` is not modified to "fix" this -- it is recorded
here as a real property of the existing codebase, relevant to why exact
reproduction was replaced with statistical-equivalence validation below.

## A Second, Unrelated Real Finding: In-Process `.compile()` Poisons Later Wishart Sampling

While bisecting the above, ordinary-fixture runs of the full sweep
(including `updateGammaV`) hung indefinitely (confirmed via a process
stack sample: the main thread blocked in
`ProcessFunctionLibraryRuntime::RunSync` / `absl::Notification::WaitForNotification`,
with every worker thread parked). Bisection isolated this to
`tfd.WishartTriL(...).sample()` inside `updateGammaV` -- but the *exact
same* Wishart call, executed standalone or after loading an
already-compiled model's `init.json` from a **separate** prior process,
completes in under half a second. Calling `HmscModel.compile()` and then
running the sampler **in the same process** is the trigger; splitting
compile and sample into separate process invocations resolves it
completely. This matches (and explains) why `HmscModel.sample()`'s own
production architecture always runs the actual sampling in a fresh
subprocess (`hmsc/run_gibbs_sampler.py`) rather than in-process -- not
merely a packaging convenience, but something this specific interaction
apparently requires. Every ordinary-fixture and real run for this
protocol's Fixed Validation stage will follow that same
compile-then-fresh-process pattern going forward.

## Statistical-Equivalence Result

`20` sites, `10` species, `2` factors (larger than the `6`-site oracle
fixtures -- small enough to run locally, large enough that `updateGammaV`'s
Wishart step is well away from any degenerate edge case). `2000`
post-burnin samples, `3000`-sweep burnin, thin `3` (`9000` total sweeps),
real sampler at seed `111`, harness at seed `222` (deliberately
different seeds -- this checks that both target the *same distribution*,
not that they consume randomness identically, which the finding above
already shows is not even true of the real sampler against itself):

| Quantity | Result |
|---|---:|
| `Beta` posterior-mean correlation | `0.9987` |
| `Beta` posterior-mean max abs diff | `0.043` |
| induced `Eta @ Lambda` relative discrepancy | `31.2%` |
| induced `Eta @ Lambda` correlation | `0.971` |

`Beta` mixes fast (Milestone 0's own finding) and shows near-perfect
agreement between two independently-seeded, differently-implemented runs
-- strong evidence the harness samples from the same target distribution
as the real classical sampler. The induced `Eta @ Lambda` effect's `31%`
discrepancy is **not** interpreted as a harness defect: Milestone 0
established `Eta`/`Lambda` mix far slower than `Beta`, and the teacher-chain
escalation work
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_teacher_chain_escalation_result_2026-09-09.md`)
needed `180000` sweeps for two independent chains to agree within `5%`
on this exact quantity -- `9000` sweeps here is far below that, so a
`31%` gap between two independent chains is consistent with already-known
slow mixing, not new evidence of a bug.

## A Practical Note for the Next Stage

The harness's eager per-sweep loop took `429s` for `9000` sweeps on this
`20`-site model (`~48ms`/sweep) versus the real compiled sampler's `19.5s`
total (including graph-tracing overhead) for the same budget -- eager
execution is meaningfully slower per sweep than a compiled graph, as
expected. This is a real cost to plan for when sizing the gold-standard
escalation and real Fixed Validation runs at full scope (`100` sites,
`30` species) -- noted here, not yet addressed.

## Conclusion

The harness is accepted as a faithful `classical_gibbs` reproduction on
statistical-equivalence grounds, with the bit-exact bar abandoned for a
documented, real reason (not a silent relaxation). Two genuine findings
about the existing codebase were surfaced and recorded rather than
worked around silently. Next: gold-standard escalation and M-H
healthy-acceptance-range calibration (non-ledger), per the Fixed
Validation plan's stage 2-3.
