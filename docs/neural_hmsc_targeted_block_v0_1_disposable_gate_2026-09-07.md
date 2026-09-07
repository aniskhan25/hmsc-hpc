# Targeted-Block v0.1 Milestone 0 Disposable Gate

Date: 2026-09-07

Protocol: `neural_hmsc_targeted_block_v0_1`

Decision: `disposable_gate_operational_pass`

## Scope

Operational-only smoke check per the Disposable Gate section of
`docs/neural_hmsc_targeted_block_v0_1_preregistration_2026-09-07.md`. Runs
entirely locally (small model, short sweep budget, purely classical --
no neural component anywhere in this protocol), using only non-ledger,
below-one-million seeds. **Does not open any seed from the sealed `830M`
block** -- per the preregistration's own "Next Authorized Step" section,
this protocol's disposable gate is deliberately kept off the real ledger
entirely, unlike prior protocols' disposable gates. The full
machine-readable result is
`docs/neural_hmsc_targeted_block_v0_1_disposable_gate_2026-09-07.json`,
produced by `examples/run_targeted_block_v0_1_disposable_gate.py`.

## One Real Adjustment Found Here

`Sigma` is dropped from the tracked-block list frozen in the
preregistration. `hmsc/updaters/updateSigma.py` only samples residual
variance where `indVarSigma = (distr[:, 1] == 1)`; probit maps to
`distr[:, 1] == 0` (`hmsc/utils/export_native_utils.py`'s distribution-code
table, `"probit": (2, 0)`), so under this frozen model's probit response,
`Sigma` is fixed and never varies -- there is nothing to compute R-hat/ESS
on. This is exactly the kind of plumbing adjustment the preregistration's
Disposable Gate section anticipated resolving here ("add [an accessor]
during M0's implementation exactly as needed... this is plumbing, not a
new design decision"); the frozen model scope, sweep budget, seeds, and
decision rule are otherwise unchanged. Tracked blocks are now `Beta`,
`Eta`, `Lambda`, `Alpha`.

## Results

Dataset: `simulate_spatial_latent_effect_dataset(n_sites=100, n_species=30,
n_factors=2, distribution="probit", seed=1)` -- finite `X`/`Y`. Model:
`HmscModel` with `~ x1 + x2` fixed effects and one `spatial_full` random
level (`nf=2`, default `nfMax=4`).

Four chains (`chains=1` per call, seeds `2`-`5`, matching this repo's
established one-`sample()`-call-per-chain convention), each
`transient=200, thin=2, samples=50` (300 total sweeps/chain -- the frozen
disposable-only sweep budget, deliberately far short of anything
representative):

| Block | Shape (chains, draws, ...) | Finite | Max split R-hat | Min bulk ESS |
|---|---|---|---:|---:|
| `Beta` | `(4, 50, 3, 30)` | yes | `1.302` | `35.5` |
| `Eta` | `(4, 50, 100, 4)` | yes | `4.457` | `16.7` |
| `Lambda` | `(4, 50, 4, 30)` | yes | `6.544` | `14.0` |
| `Alpha` | `(4, 50, 4)` | yes | `1.197` | `80.1` |

All values finite; every block's expected shape matched (species/site/
factor counts all consistent with the frozen model scope). R-hat/ESS
computation via `split_rhat_values`/`bulk_ess_values` ran without error on
every block, including `Alpha`'s discrete spatial-range grid-index values.

**These specific R-hat/ESS numbers are not evidence of anything about the
real diagnostic question** (which block mixes worst) and must not be read
that way: 300 sweeps/chain is roughly 1/50th of the frozen real-diagnostic
budget (`transient=5000, thin=10, samples=1000` = 15000 sweeps/chain), and
convergence at this severely truncated budget is not expected for any
block. Per the preregistration's stop rules, no model, threshold, or
target-block selection is made from disposable results, and none is made
here.

## Conclusion

`disposable_gate_operational_pass`. The simulator call, model compilation
with a `spatial_full` random level, native Gibbs sampling, and per-block
ESS/R-hat computation all run and return finite, correctly-shaped output.
The candidate diagnostic pipeline is not closed. The next authorized step
is a separate decision to open the sealed `830M` block and run the real
diagnostic corpus (3 datasets, 4 chains each, the frozen 15000-sweep
budget) -- this has not been authorized or started.
