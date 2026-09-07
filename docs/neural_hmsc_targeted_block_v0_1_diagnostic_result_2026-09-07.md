# Targeted-Block v0.1 Milestone 0 Diagnostic Result

Date: 2026-09-07

Protocol: `neural_hmsc_targeted_block_v0_1`

Decision: `ambiguous_finding`

## Scope

Opens the sealed `830M` diagnostic seed block reserved in
`docs/neural_hmsc_targeted_block_v0_1_seed_audit_2026-09-07.json.md`, per
the Frozen Diagnostic Procedure and Frozen Decision Rule sections of
`docs/neural_hmsc_targeted_block_v0_1_preregistration_2026-09-07.md`.
Purely classical -- no neural network, no candidate, no training anywhere
in this run. Ran locally (small model, modest compute:
`examples/run_targeted_block_v0_1_diagnostic.py`, total wall clock `480s`
across all 3 datasets). Full machine-readable result:
`docs/neural_hmsc_targeted_block_v0_1_diagnostic_2026-09-07.json`.

3 independently simulated datasets (context seeds `830000001`-`830000003`,
via `simulate_spatial_latent_effect_dataset`, 100 sites, 30 species, one
`spatial_full` random level, 2 latent factors, probit response), each fit
with 4 chains (chain seeds `830100001`-`830100012`, one `sample()` call per
chain) at the frozen `transient=5000, thin=10, samples=1000` budget (15000
sweeps/chain). Tracked blocks: `Beta`, `Eta`, `Lambda`, `Alpha` (`Sigma`
dropped, per the disposable gate's finding that it is fixed under a probit
response).

## Per-Dataset Results

| Dataset (context seed) | Block | Max split R-hat | Min bulk ESS |
|---|---|---:|---:|
| `830000001` | `Beta` | `1.005` | `1187.4` |
| `830000001` | `Alpha` | `1.024` | `240.7` |
| `830000001` | `Eta` | `2.839` | `24.8` |
| `830000001` | `Lambda` | `2.947` | `21.9` |
| `830000002` | `Beta` | `1.004` | `1603.2` |
| `830000002` | `Alpha` | `1.029` | `377.1` |
| `830000002` | `Eta` | `3.686` | `16.8` |
| `830000002` | `Lambda` | `3.291` | `15.5` |
| `830000003` | `Beta` | `1.002` | `1427.1` |
| `830000003` | `Alpha` | `1.119` | `168.0` |
| `830000003` | `Eta` | `2.837` | `36.7` |
| `830000003` | `Lambda` | `2.934` | `35.3` |

## Aggregated (Worst-Case-Across-Datasets) Results

| Block | Aggregated min ESS | Aggregated max R-hat |
|---|---:|---:|
| `Lambda` | `15.5` | `3.291` |
| `Eta` | `16.8` | `3.686` |
| `Alpha` | `168.0` | `1.119` |
| `Beta` | `1187.4` | `1.005` |

## Frozen Decision Rule, As Applied

The rule compares the single worst block's aggregated minimum ESS against
the single *next*-worst block's. Here, `Lambda` (`15.5`) and `Eta` (`16.8`)
are within `1.08x` of each other -- far short of the frozen `3.0x` margin
required to call either one uniquely "the" target block. Every block
clearing the `200` ESS floor is also false (`Lambda`, `Eta`, and, in one of
three datasets, `Alpha` all fall below it). Per the frozen rule, this is
therefore an **ambiguous finding**, not a target-block finding -- exactly as
the preregistration defined that category, and exactly the outcome its stop
rules anticipated could happen when two blocks are tied in severity.

**This is a mechanical consequence of comparing only the single worst block
to the single next-worst, not a sign that the underlying data is actually
weak or uninformative.** The substantive pattern across all three
independent datasets is consistent and severe: `Eta` and `Lambda` -- the two
halves of the same coupled latent-factor structure (`Eta @ Lambda` forms the
spatial random effect) -- are, *together*, `8`-`90`x worse in ESS than
`Beta`, and roughly `1`-`10`x worse than `Alpha`, in every single dataset,
with R-hat values (`2.8`-`3.7`) far above the `1.05` threshold used
throughout every other protocol on this branch -- a severe, unambiguous,
reproducible convergence problem, not sampling noise. `Beta` converges
cleanly every time (R-hat `~1.00`-`1.005`); `Alpha` is comfortably fine in
two of three datasets and only mildly borderline in the third.

This is consistent with -- though does not by itself prove -- the exact
mechanism flagged in `docs/neural_hmsc_candidate_directions_2026-09-07.md`'s
Direction 1 and Direction 3 rationale: `Eta`/`Lambda`'s joint rotational
non-identifiability creating strong inter-block coupling that a blocked
Gibbs sweep mixes slowly, even though neither block's own conditional draw
is itself defective.

## Conclusion and Next Step

`ambiguous_finding`. Per this protocol's stop rules, this **does not**
authorize picking `Eta`, `Lambda`, or the `Eta`/`Lambda` pair as a
Milestone 1 target by judgment call. The prescribed next step is to
re-run this diagnostic with more datasets (increase
`N_DIAGNOSTIC_DATASETS` beyond `3`) to obtain a decisive statistical
separation before any Milestone 1 decision -- not to force a target now,
however clear the pattern already looks. Given how consistent the
`Eta`/`Lambda` severity already is across all three datasets (never
remotely close to `Beta`, and both R-hat and ESS telling the same story
every time), a re-run with more datasets would plausibly just tighten this
same picture -- but that is an expectation, not a substitute for actually
doing it under the frozen procedure.

No seed beyond the 12 opened here (`830100001`-`830100012`) has been used;
`830100013`-`830100016` remain reserved, unopened headroom. Milestone 1
remains unauthorized by this document regardless of outcome.
