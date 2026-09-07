# Targeted-Block v0.1 Milestone 0 Diagnostic Re-Run Result (8 Datasets)

Date: 2026-09-07

Protocol: `neural_hmsc_targeted_block_v0_1`

Decision: `ambiguous_finding` (recurs at 8 datasets, unchanged from the
3-dataset run)

## Scope

Re-runs the Frozen Diagnostic Procedure from
`docs/neural_hmsc_targeted_block_v0_1_preregistration_2026-09-07.md` at
8 datasets instead of 3, per that preregistration's own prescription for
an ambiguous finding, using the seeds reserved in
`docs/neural_hmsc_targeted_block_v0_1_seed_audit_amendment_2026-09-07.json.md`.
Nothing else changed: same model scope, same frozen sweep budget
(`transient=5000, thin=10, samples=1000`, 4 chains), same tracked-block
list (`Beta`, `Eta`, `Lambda`, `Alpha`), same decision-rule thresholds
(`3.0x` target-block margin, `200.0` no-target ESS floor). Ran locally,
total wall clock `1312s` (~22 minutes) across all 8 datasets. Full
machine-readable result:
`docs/neural_hmsc_targeted_block_v0_1_diagnostic_rerun_2026-09-07.json`.

## Per-Dataset Results (All 8)

| Context seed | Block | Max split R-hat | Min bulk ESS |
|---|---|---:|---:|
| `830000001` | `Beta` | `1.01` | `883.7` |
| `830000001` | `Alpha` | `1.03` | `210.6` |
| `830000001` | `Eta` | `3.17` | `19.9` |
| `830000001` | `Lambda` | `3.41` | `18.8` |
| `830000002` | `Beta` | `1.00` | `1745.3` |
| `830000002` | `Alpha` | `1.01` | `364.5` |
| `830000002` | `Eta` | `3.90` | `89.5` |
| `830000002` | `Lambda` | `3.20` | `71.6` |
| `830000003` | `Beta` | `1.00` | `1610.5` |
| `830000003` | `Alpha` | `1.26` | `405.7` |
| `830000003` | `Eta` | `3.38` | `134.1` |
| `830000003` | `Lambda` | `3.43` | `103.7` |
| `830000004` | `Beta` | `1.00` | `1675.3` |
| `830000004` | `Alpha` | `1.01` | `415.4` |
| `830000004` | `Eta` | `3.08` | `44.4` |
| `830000004` | `Lambda` | `3.16` | `37.9` |
| `830000005` | `Beta` | `1.01` | `1306.0` |
| `830000005` | `Alpha` | `1.02` | `193.3` |
| `830000005` | `Eta` | `3.65` | `41.9` |
| `830000005` | `Lambda` | `3.74` | `40.5` |
| `830000006` | `Beta` | `1.01` | `1714.9` |
| `830000006` | `Alpha` | `1.26` | `286.8` |
| `830000006` | `Eta` | `2.88` | `57.6` |
| `830000006` | `Lambda` | `3.41` | `14.9` |
| `830000007` | `Beta` | `1.00` | `1676.8` |
| `830000007` | `Alpha` | `1.03` | `162.9` |
| `830000007` | `Eta` | `2.68` | `15.6` |
| `830000007` | `Lambda` | `2.73` | `14.0` |
| `830000008` | `Beta` | `1.00` | `1769.2` |
| `830000008` | `Alpha` | `1.09` | `2200.4` |
| `830000008` | `Eta` | `3.11` | `14.3` |
| `830000008` | `Lambda` | `2.88` | `14.9` |

## Aggregated (Worst-Case-Across-8-Datasets) Results

| Block | Aggregated min ESS | Aggregated max R-hat |
|---|---:|---:|
| `Lambda` | `14.0` | `3.74` |
| `Eta` | `14.3` | `3.90` |
| `Alpha` | `162.9` | `1.26` |
| `Beta` | `883.7` | `1.01` |

## Comparison to the 3-Dataset Run

| Block | n=3 aggregated min ESS | n=8 aggregated min ESS |
|---|---:|---:|
| `Lambda` | `15.5` | `14.0` |
| `Eta` | `16.8` | `14.3` |
| `Alpha` | `168.0` | `162.9` |
| `Beta` | `1187.4` | `883.7` |

The `Lambda`/`Eta` separation ratio *tightened*, from `1.08x` at n=3 to
`1.02x` at n=8 -- the opposite of what more datasets would do if the tie
were sampling noise. `Alpha` and `Beta` both stayed in roughly the same
range (`Alpha` still hovering near, and sometimes below, the `200` floor;
`Beta` still an order of magnitude or more above everything else).

**Reproducibility caveat.** Dataset context seed `830000001` and its four
chain seeds are identical between the original 3-dataset run and this
re-run's first dataset -- the same deterministic computation, on paper.
The original run measured `Beta`'s min ESS at `1187.4` for this exact seed
combination; this re-run measured `883.7`. Both runs used the same frozen
code and seeds, so this is not expected under bit-exact reproducibility,
and most plausibly reflects floating-point summation-order non-determinism
in TensorFlow's default (non-`enable_op_determinism`) CPU reduction
kernels, compounding over 15000 sequential MCMC sweeps. This does not
change the substantive finding here (`Beta` is comfortably fine either
way, nowhere near `Eta`/`Lambda`'s regime), but is a genuine caveat worth
flagging for any future protocol that depends on bit-exact reproducibility
from a recorded seed rather than on aggregate statistical conclusions like
this one.

## Frozen Decision Rule, As Applied

Unchanged: `ambiguous_finding`. `Lambda` and `Eta` remain tied (now even
more tightly, `1.02x` apart) below the `3.0x` margin required to name a
single target block, and neither clears the `200` ESS floor.

## What This Actually Tells Us

Expanding from 3 to 8 datasets did not resolve the ambiguity -- it
sharpened it. The tie between `Eta` and `Lambda` got *tighter*, not looser,
which is exactly the signature of two quantities that are tied because
they are mechanistically coupled, not because either estimate is noisy.
`Eta` and `Lambda` are the two halves of the same random effect
(`Eta @ Lambda`), sharing the model's rotational non-identifiability
symmetry -- there is no reason to expect one to ever cleanly "win" against
the other under a rule built to find a single worst block, because the
real bottleneck is the *coupled pair*, not either half alone.

This is treated here as an honest observation about the frozen decision
rule's own design, not as license to override it: this document does not
retroactively relabel this an "`Eta`+`Lambda` joint target-block finding"
-- the rule, applied as frozen, says `ambiguous_finding`, and that is
reported faithfully. Further escalating `N_DIAGNOSTIC_DATASETS` again is
not recommended: the evidence at n=8 (a *tighter*, not looser, tie) makes
it implausible that more datasets under this same single-block-comparison
rule would ever produce a clean separation between two mechanistically
tied quantities.

## Conclusion and Honest Next Step

`ambiguous_finding`, unchanged and now more confidently so. Per this
protocol's stop rules, this still does not authorize picking `Eta`,
`Lambda`, or the pair as a Milestone 1 target by judgment call within this
document. If a Milestone 1 preregistration is pursued for this scope, it
should be scoped from scratch with its own decision framing that treats
the coupled `Eta`/`Lambda` random-effect block as the natural unit of
analysis (rather than requiring a single winner between two mechanistically
linked quantities) -- but that is a new preregistration's decision to make,
not a retroactive amendment to this one. This diagnostic establishes only
that `Beta` (fixed effects) mixes cleanly, `Alpha` (spatial range) is
roughly adequate, and `Eta`/`Lambda` (the latent-factor random effect,
jointly) mix severely worse than either -- consistently, across 8
independent datasets. It says nothing about whether a neural proposal
targeting that coupled block would actually work; that would be an
entirely separate, unauthorized question for whatever protocol comes next.
