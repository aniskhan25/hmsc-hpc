# Neural-HMSC Targeted-Block Preregistration: Milestone 0 (Diagnostic Only)

Date: 2026-09-07

Protocol: `neural_hmsc_targeted_block_v0_1`

Decision: `preregister_diagnostic_before_any_neural_design`

## Authorization Boundary

This document preregisters **Milestone 0 only**: a purely classical
diagnostic, with no neural network, no training, and no candidate to
evaluate. Its sole purpose is to measure, empirically, which parameter
block(s) of HMSC's own Gibbs sampler mix worst on a representative
spatial-plus-latent-factor model -- the premise behind "Direction 3" in
`docs/neural_hmsc_candidate_directions_2026-09-07.md` ("surgical targeting
of HMSC's actual slow block"). No implementation begins until this
preregistration and its seed audit are hash-frozen in a clean commit,
matching every prior protocol on this branch.

**Milestone 1 (an actual neural proposal/transport targeting whatever block
M0 identifies) is explicitly out of scope for this document and is not
authorized by it.** Committing to a specific neural architecture, gate
thresholds, or seed roles for a block whose identity is not yet confirmed
would repeat the exact mistake this project's stop-rule discipline exists
to prevent (see `neural_hmsc_importance_sampling_v0_1`'s and
`neural_hmsc_flow_transport_v0_1`'s preregistrations, both of which froze
their full designs only after their respective diagnostic/disposable
groundwork). Milestone 1, if M0's result supports one, requires its own new
preregistration.

## Scientific Question

Does HMSC's native (classical, non-neural) Gibbs sampler exhibit a
meaningfully worse-mixing parameter block, at a representative
spatial-random-effect-plus-latent-factor model scale, than its other
blocks -- and if so, which one?

"Worse-mixing" is defined precisely, not impressionistically: HMSC's Gibbs
sampler updates every parameter block in one combined sweep (there is no
per-block wall-clock cost to separately measure -- all blocks share the
same sweep cost). Consequently, at a fixed total-sweep budget, the relevant
comparison across blocks is **minimum bulk effective sample size (ESS)**,
not wall-clock time. A block whose scalar/vector elements have
systematically lower bulk ESS than other blocks' elements, at the same
sweep budget, is the one limiting how much posterior information the whole
chain extracts per unit of compute -- whether that is due to the block's
own dynamics or to strong coupling with another block (e.g., `Eta`
<-> `Alpha`) is not distinguished by this diagnostic and does not need to
be, since a neural proposal targeting the low-ESS block would address
either cause.

## Claim If Successful (of M0 itself, not of any future neural candidate)

Success of M0 means only: *"Block `X` has materially lower minimum bulk ESS
than every other tracked block, at this model scale, under this sweep
budget, replicated across `N` independently simulated datasets."* This
would license -- not guarantee -- a Milestone 1 preregistration targeting
block `X` specifically. It says nothing about whether a neural proposal for
block `X` would actually work; that is exactly what Milestone 1 would need
to establish under its own gates.

A null result is equally informative and equally acceptable: if no block is
materially worse than the others (all comfortably clear a fixed ESS floor
at this scale), that is evidence Direction 3's premise does not hold at
this problem size, and the appropriate response is to escalate scale (more
sites, species, or factors) in a follow-up diagnostic, not to force a
target block onto a problem that does not yet exhibit one.

## Non-Goals

- Does not implement, train, or evaluate any neural component.
- Does not freeze a Milestone 1 architecture, gate, or seed role.
- Does not claim anything about fixed-effect-only scope (already closed by
  `neural_hmsc_flow_transport_v0_1`'s terminal failure) -- this diagnostic
  is specifically about the random-effects/latent-factor scope that no
  prior protocol on this branch has touched with a neural method.
- Does not build new simulator or model-compilation code. Reuses
  `pyhmsc.neural.simulator.simulate_spatial_latent_effect_dataset` (fixed
  effects `~ x1 + x2` + a `spatial_full` random level + latent factors,
  already implemented and used elsewhere in this repo) and
  `pyhmsc.HmscModel`'s existing `random_levels` support unchanged.
- Does not extend `pyhmsc.posterior.HmscFit` unless a tracked block turns
  out to need an accessor that does not already exist (see Frozen
  Diagnostic Procedure).

## Frozen Model Scope

| Item | Frozen value |
|---|---|
| response | probit occurrence |
| sites | 100 |
| species | 30 |
| fixed covariates | `Intercept`, `x1`, `x2` (formula `~ x1 + x2`) |
| random levels | one: `plot`, type `spatial_full`, coordinates on a unit square |
| latent factors | 2 (simulator ground truth; HMSC's own `updateNf` shrinkage-driven factor-count mechanism runs natively, unconstrained) |
| simulator | `pyhmsc.neural.simulator.simulate_spatial_latent_effect_dataset`, all other keyword defaults (`beta_scale=0.25`, `spatial_range=0.25`, `spatial_sd=1.0`, `lambda_scale=1.0`, `holdout_stride=5`) unchanged from the simulator's own defaults -- reused, not re-derived, since re-justifying them is out of scope for a diagnostic |
| numeric target dtype | float64 |
| unsupported | every scope not listed above (traits, phylogeny, GPP/NNGP spatial approximations, multiple random levels) |

100 sites keeps the `spatial_full` (dense covariance) random level exact and
tractable; 30 species and 2 factors are large enough to be representative of
a real multi-species community, small enough for cheap, repeated diagnostic
runs.

## Frozen Diagnostic Procedure

1. Simulate `N_DIAGNOSTIC_DATASETS = 3` independent datasets at the frozen
   scope above, one per reserved context seed (below).
2. For each dataset, fit via `HmscModel.sample(..., init="python-native",
   chains=4, ...)`, one `sample()` call per chain (this repo's established
   one-seed-per-chain convention, since `rng_seed` is one value per call),
   using the reserved per-chain seeds below.
3. Frozen sweep budget for this diagnostic only (not a claim about a
   validated final teacher-MCMC setting for any future protocol):
   `transient=5000, thin=10, samples=1000` (15000 total sweeps per chain).
   This is deliberately generous relative to the fixed-effect-only
   protocols' settings, since a spatial-plus-latent-factor model is
   expected a priori to need more sweeps, and getting this wrong in the
   conservative (too many, not too few) direction only costs compute, not
   validity.
4. For each of the following tracked blocks, compute bulk ESS via
   `HmscFit.ess(param=...)` (already implemented, unchanged): `Beta`,
   `Sigma`, `Eta`, `Lambda`, `Alpha`. If `Psi`/`Delta` (the factor-loading
   shrinkage hyperparameters) do not yet have a dedicated `HmscFit`
   accessor, add one during M0's implementation exactly as needed (reading
   the existing posterior HDF5 arrays directly) -- this is plumbing, not a
   new design decision, and does not require a preregistration amendment.
5. For each dataset, record the minimum ESS within each tracked block
   (across all its scalar/vector elements) and each block's split R-hat
   (via `HmscFit.rhat(param=...)`, already implemented).
6. Aggregate across the 3 datasets: for each block, report the minimum
   ESS observed in any dataset (the conservative, worst-case figure) and
   the maximum R-hat observed in any dataset.

## Frozen Decision Rule

- **Target-block finding**: block `X` is the M0 finding if its aggregated
  minimum ESS (step 6) is materially lower than every other tracked
  block's -- frozen threshold: at least 3x lower than the next-lowest
  block's minimum ESS. A 3x gap is large enough not to be sampling noise
  across only 3 datasets, while not so large a bar that a real, useful
  bottleneck gets dismissed as noise.
- **No-target finding**: if every tracked block's aggregated minimum ESS is
  `>= 200` (this project's standing ESS floor, used unchanged in every
  prior protocol's eligibility bar), M0 concludes no block is a
  meaningful bottleneck at this scale, and recommends a follow-up
  diagnostic at larger scale (more sites/species/factors) rather than a
  forced Milestone 1.
- **Ambiguous finding** (two or more blocks tied within the 3x margin, or
  some blocks below 200 ESS without a clear single worst block): M0
  reports this honestly as inconclusive and recommends re-running with
  more datasets (increase `N_DIAGNOSTIC_DATASETS`) before any Milestone 1
  decision, rather than picking a target block by judgment call.

## Frozen Seed Roles

A fresh, previously unused block (verified absent everywhere in this
repository before this preregistration).

| Role | Range | Status |
|---|---|---|
| diagnostic dataset contexts | `830000001-830000003` | sealed |
| diagnostic MCMC chain seeds | `830100001-830100016` | sealed |

`830100001-830100016` reserves 16 seeds (4 chains x up to 4 datasets,
headroom above the frozen `N_DIAGNOSTIC_DATASETS=3`); only 12
(`830100001-830100012`) are expected to be opened under the frozen
procedure above. No role may borrow, replace, or recycle a seed from this
or any other protocol's range. Retired/forbidden ranges from prior
protocols (`511M`, `711M-719M`, `791M-792M`, `810M-813M`, `820M-823M`)
remain sealed and are not reusable here.

The full ledger, marked unopened, is
`docs/neural_hmsc_targeted_block_v0_1_seed_audit_2026-09-07.json.md`, sha256
`a3394f87efbd95bdbe9feba31c21bc3229378fee93aa3141ba05759371efaae8`.

## Disposable Gate

Operational only, mirroring every prior protocol's gate: establishes that
the frozen simulator call, `HmscModel.sample(..., init="python-native")`
call, and `HmscFit.ess`/`HmscFit.rhat` calls all run and return finite,
correctly-shaped output on one disposable (non-ledger, below-one-million
seed) dataset at a much shorter sweep budget (e.g.,
`transient=200, thin=2, samples=50`), before opening any seed from the
`830M` block above. No model, threshold, or target-block selection from
disposable results.

## Artifact and API Contract

Must contain: protocol and schema version; frozen model scope; frozen sweep
budget; per-dataset, per-block ESS and R-hat table; the aggregated
minimum-ESS-per-block table; the decision-rule outcome (target-block
finding / no-target finding / ambiguous finding); source-file hashes and
source commit. Explicit `neural_candidate = false` throughout -- this
artifact characterizes the classical sampler only.

## Stop Rules

- No implementation begins until this preregistration and its seed audit
  are hash-frozen in a clean commit.
- No seed opens automatically after implementation; the disposable gate
  must pass first.
- No post-hoc adjustment of the frozen sweep budget, tracked-block list, or
  decision-rule thresholds after any diagnostic seed opens.
- A no-target or ambiguous finding is a valid, complete outcome for this
  document -- it does not authorize forcing a target-block choice, and it
  does not by itself indict Direction 3; it recommends a rescoped
  diagnostic (larger model) as the next step, not abandonment.
- A target-block finding does not authorize any Milestone 1 implementation.
  Milestone 1 requires its own new preregistration, informed by this
  result, following this project's established
  preregister-then-seed-audit-then-disposable-gate discipline from a clean
  slate.

## Next Authorized Step

Hash-freeze this preregistration and its seed audit in one clean commit.
Then run the disposable gate using only non-ledger fixtures below one
million. Do not generate the diagnostic corpus or open any listed seed
until that disposable-gate review passes under a separate authorization
decision.
