# Generative Neural-HMSC IID v3: GPU-vs-CPU Timing Probe Result

Date: 2026-09-26

Protocol: `generative_neural_hmsc_iid_probit_v3_plain_elbo`

Decision: `use_cpu_partition_for_production_training_confirmed_by_measurement`

## Scope

One-off, non-ledger timing measurement to decide `small` (CPU) vs
`small-g` (GPU) for production training (stage 2), before submitting
the real `324`-context, `200`-epoch job. LUMI jobs `22353012` (`small`)
and `22353013` (`small-g`), `30` real gradient steps each at production
batch/shape settings (batch size `4`, max shape `96`x`75`, `4` MC
samples/step).

## Result

| Partition | Warmup | 30-step total | Per-step |
|---|---:|---:|---:|
| `small` (CPU) | `2.758s` | `32.895s` | `1.0965s` |
| `small-g` (GPU) | `17.459s` | `31.743s` | `1.0581s` |

GPU is only `~3.5%` faster per step, well within measurement noise, and
pays a `~6.3x` larger one-time warmup/compilation cost. Unlike the
eta_lambda HMC candidate's eager per-sweep Gibbs loop (where GPU was
genuinely slower), this is a standard mini-batch attention-network
training loop -- exactly the kind of workload that often benefits from
GPU -- but at this batch size (`4`) and site/species scale, there
isn't enough batched parallelism to matter.

## Decision

Production training runs on `small` (CPU): negligible speed difference,
no GPU-scheduling overhead. Estimated wall clock: `9.87h` (`32400`
total steps at `1.0965s`/step); the real production sbatch job uses a
`16h` budget for margin.
