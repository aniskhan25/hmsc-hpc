# Eta/Lambda Exact-Gradient HMC v0.1: GPU-vs-CPU Timing Probe Result

Date: 2026-09-21

Protocol: `neural_hmsc_eta_lambda_hmc_v0_1`

Decision: `use_cpu_partition_for_fixed_validation_candidate_confirmed_by_measurement`

## Scope

Task 20 of the current Fixed Validation work: a one-off, non-ledger
timing measurement (not a protocol stage) to decide `small` (CPU) vs
`small-g` (GPU) for the Fixed Validation candidate run, per the user's
standing direction to use GPU where it actually helps. LUMI jobs
`22202069` (`small`) and `22202070` (`small-g`), `15` sweeps each of
`classical_gibbs` then `classical+hmc`, at the frozen `100`-site/`30`-
species/`nf=4` scale.

## Result

| Partition | classical_gibbs (s/sweep) | classical+hmc (s/sweep) |
|---|---:|---:|
| `small` (CPU) | `0.1110` | `0.2296` |
| `small-g` (GPU) | `0.8333` | `0.3391` |

**CPU is faster in absolute terms for both configurations** -- the
workload this candidate runs (small, highly sequential per-sweep
matrix operations at this site/species scale, with the HMC kernel
rebuilt fresh in eager mode every sweep) does not have enough batched
parallelism to amortize GPU dispatch/kernel-launch overhead. The
`classical_gibbs`-alone GPU number (`0.8333s`) is likely inflated by
first-call kernel-compilation warm-up (it ran before the HMC
measurement in the same job, on a partition with no prior "warm"
compilation), so the fairer comparison is the `classical+hmc` row,
which is still unambiguously faster on CPU (`0.2296s` vs `0.3391s`,
CPU ~`1.5x` faster).

## Decision

Fixed Validation's candidate run uses the `small` (CPU) partition,
matching the disposable gate's own earlier choice at a smaller scale
-- now confirmed, not just extrapolated, at the real evaluation scale
too. This is a measured result, not an assumption: the workload's own
characteristics (small per-sweep tensor sizes, eager-mode kernel
reconstruction every sweep) are the specific reason GPU does not help
here, not a general claim that GPU never helps this protocol's other
stages.
