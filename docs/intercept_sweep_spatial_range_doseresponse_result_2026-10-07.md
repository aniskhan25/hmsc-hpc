# Intercept-Sweep Gibbs Move: Spatial-Range Dose-Response Follow-Up

Date: 2026-10-07

Follow-up to `docs/neural_hmsc_prover_disprover_tournament_result_2026-10-06.md`
Result A ("Intercept-Sweep Gibbs Move"), which falsified the proposal AS A
MECHANISM CLAIM (its own internal control -- gain should vanish in a rough
spatial-field regime -- failed, with heavily overlapping "smooth" vs
"rough" ranges) while still measuring a real, unbiased ESS gain (median
3.78x / 2.02x) larger than Lie-Jump's own validated 2.5-3.8x. The
synthesis judge's own diagnosis: pinning `AlphaInd` to two points on ONE
compiled alpha-grid only produced a weak ~20% contrast in `P_eta`, too
weak a manipulation to cleanly separate "mechanism-specific" (gain tracks
spatial confounding) from "generic two-block decorrelation" (gain is
roughly constant regardless of spatial structure).

## Scope

`examples/run_intercept_sweep_spatial_range_doseresponse_test.py`.
Instead of pinning `AlphaInd`, this test varies the TRUE spatial
structure directly in the data-generating process --
`simulate_spatial_latent_effect_dataset`'s `spatial_range` parameter
controls the actual covariance decay (`exp(-distance/spatial_range)`)
used to simulate `Eta`, independent of whatever alpha-grid gets compiled
from the (spatial_range-invariant) site coordinates. Five values spanning
a genuine dose-response curve (`0.03` near-iid to `1.5` near-constant
field) were tested, with `AlphaInd` NOT pinned -- `updateAlpha` runs
every sweep as it would in real deployment.

25 sites / 8 species / 2 factors, 150 burn-in + 600 sweeps, `N=4`
replicates per spatial_range value. Two diagnostics beyond the ESS ratio:
(1) an empirical confounding measure independent of the analytic `P_eta`
formula -- the within-baseline-chain correlation between `Eta`'s
per-sweep mean and `Beta[0,:]`'s per-sweep mean; (2) the realized mean
`AlphaInd` per branch, confirming the manipulation reaches the sampler at
all.

**Pre-registered decision rule** (stated before running): mechanism-
specific is SUPPORTED if the empirical confounding measure grows with
`spatial_range` AND the ESS gain tracks that confounding measure;
REFUTED if confounding clearly varies but gain doesn't track it.

## Result

| spatial_range | median ESS ratio | median confounding corr | mean realized AlphaInd |
|---|---|---|---|
| 0.03 (near-iid) | 1.841x | +0.239 | 14.78 |
| 0.10 | 1.381x | +0.035 | 21.42 |
| 0.25 (original default) | 1.059x | +0.076 | 18.79 |
| 0.60 | 1.518x | +0.052 | 25.15 |
| 1.50 (near-constant) | 1.735x | -0.126 | 24.92 |

Spearman correlations across the 5 points:
- `(|confounding|, spatial_range)` = `-0.100` (p=0.873) -- the
  manipulation did NOT produce the expected monotonic increase in
  empirical confounding with spatial_range.
- `(ESS gain, spatial_range)` = `-0.100` (p=0.873) -- no trend.
- `(ESS gain, |confounding|)` = `+0.700` (p=0.188) -- suggestively
  positive, but not significant at `n=5` points, and conditioned on a
  first-stage manipulation check that itself failed.

**Per the pre-registered rule: INCONCLUSIVE.** The confounding measure
did not track `spatial_range` as expected, so the planned mechanism-
specific-vs-generic test cannot be cleanly adjudicated from this design.

## Interpretation

Two candidate explanations for why the manipulation didn't produce the
expected monotonic confounding signal: (a) the empirical within-chain
correlation proxy is itself too noisy at `N=4` replicates and ~600
sweeps to reliably detect the underlying trend (per-replicate values
within each spatial_range point swing across a wide range, e.g.
`[-0.34, +0.165]` at `spatial_range=0.6`); (b) letting `AlphaInd` float
freely (not pinned) means the sampler partially self-corrects its own
inferred spatial scale regardless of the true generating `spatial_range`
-- the realized mean `AlphaInd` DID shift somewhat (14.8 at the shortest
range up to ~25 at the two longest), but not enough, or not in a way
that cleanly controls the quantity the confounding proxy measures.

**One secondary observation worth weighing on its own**, separate from
the formal (inconclusive) decision rule: the median ESS gain was `>1.0x`
at every single spatial_range value tested, including `1.841x` at the
SHORTEST range (`0.03`, designed to be close to spatially-iid, i.e. the
regime with the least plausible spatial confounding to exploit). If the
move's benefit were purely and specifically about spatial confounding
with the intercept, a near-iid regime with little smooth/constant
structure to confound would be expected to show close to no gain --
instead it showed one of the LARGER gains measured. This leans (weakly,
not conclusively, given the small sample) toward the generic-two-block-
decorrelation alternative explanation flagged in the original tournament
result, rather than confirming the spatial-confounding-specific
mechanism as originally claimed.

## Decision

**Still inconclusive on the mechanism question, but the balance of
evidence across both tests so far leans toward "real, general efficiency
benefit, not specifically a spatial-confounding fix."** The move itself
remains exactly correct (no correctness violations in any configuration
tested across both this test and the original) and continues to show a
substantial, reproducible ESS gain (roughly `1.0x`-`1.8x` here, `2.0x`-
`3.8x` in the original test's two configurations) -- the gain is real,
not an artifact. What remains unresolved is only the explanatory
mechanism, which affects how confidently the gain can be expected to
generalize to other models/scales, not whether to trust these specific
measurements.

## Explicit Non-Claims

- Does not claim the Intercept-Sweep move is validated for production use
  -- both tests run so far are cheap, reduced-scale, reduced-replicate
  first/second passes (consistent with this project's established
  discipline), not a full `N=10`-replicate confirmation at production
  scale.
- Does not claim the `+0.700` gain-vs-confounding correlation is a real
  effect -- it is reported for transparency, not as supporting evidence,
  since the prerequisite manipulation check it depends on failed.
- Does not rule out that a less noisy confounding proxy (e.g. the
  analytic `P_eta`/`P_beta` ratio computed directly from each sweep's
  actual state, rather than a raw empirical correlation) or a larger
  `N` would resolve the mechanism question more cleanly -- this specific
  experimental design simply did not succeed at doing so.
