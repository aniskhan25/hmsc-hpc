# Lie-Jump MCMC v3: Closed-Form GL(nf) Polar-Decomposition Moves with Rotation-Augmented Compound Rejuvenation and Online-Adaptive Calibration

> **Status (2026-10-01): Tournament-selected design, unauthorized for
> implementation.** This document is the round-2 output of a two-round design
> tournament for an Eta/Lambda sampling improvement in HMSC-HPC. Round 1
> produced five proposals; the winner and the two most-different runners-up
> were then empirically tested against real code in this repo, and all three
> were falsified for distinct, mechanistic reasons (see "Twelve prior
> failures" below). Round 2 produced five revised proposals judged by three
> independent reviewers; **Lie-Jump MCMC v2** won on aggregate score (16.8,
> next-best 14) and was the top pick of all three judges. This document is
> that winning proposal, hardened with specific, named mechanisms grafted in
> from the three strongest runner-up proposals. Nothing in this document has
> been run. The entire point of the structure below is that it does not need
> to be trusted on paper — the cheap first test is cheap, falsifiable, and
> mandatory before a single line of production code is written.

## Why this document exists, and why it is not an eleventh architecture out of thin air

This project has now accumulated **twelve documented, mechanistically
distinct failures** trying to accelerate or replace Gibbs sampling for the
`(Eta, Lambda)` block:

1. Amortized independence-MH flow proposal (joint 520-dim, then per-factor
   130-dim): 0/4000, then 0/8000 accepted. Proposal/target mismatch explodes
   with dimension.
2. `generative-neural-hmsc` v1: joint Gaussian posterior over raw
   `Eta`/`Lambda`. Collapsed on rotation/sign non-identifiability.
3. `generative-neural-hmsc` v2: O(2)-orbit-averaged + IWAE. Never produced a
   finite gradient on real mixed-shape data.
4. `generative-neural-hmsc` v3: same representation, plain multi-sample ELBO.
   Converged cleanly, learned nothing real (0.156 median truth-correlation
   vs. the 0.65 bar).
5. Exact-gradient HMC on the true conditional: posterior-correct (0.9999
   correlation vs. real MCMC) but 193x too slow — a steady-state mixing
   problem from the MGP shrinkage funnel, not a burn-in problem.
6. Learned/analytic diagonal mass-matrix preconditioning for that HMC: ~1.3x
   ESS/sec. Capped, not fixed.
7. Score-based diffusion posterior estimation, amortized: representational
   capacity confirmed (0.996 fit to one context) but amortized version
   plateaued at ~0.35 truth-correlation regardless of budget; its draws were
   measured to be no closer to the true posterior's typical set than noise.
8. Direct amortized point regression of `Lambda@Lambda^T`: underperformed
   diffusion (0.106-0.116 median). A single point estimate gets no benefit of
   stochastic averaging.
9. NIS-HMSC v0.1's Beta-block SNIS flow proposal (a fully identified block):
   ESS ratio 0.0005, Pareto `k̂` 1.265 — a single flow trained once cannot
   generate a trustworthy proposal zero-shot for a fresh context.
10. Round-1 winner, tested: Neural Zero-Variance Control Functionals (Stein
    control variate on the unmodified Gibbs kernel). Variance-reduction ratio
    1.0014, CI [0.9988, 1.0034] — a confident null. Local, current-state-only
    corrections are capped by the same funnel geometry that capped HMC and
    preconditioning.
11. Round-1 runner-up, tested: Local Neural Ratio Estimation (closed-form
    Gaussian-product proposal, exact SNIS weights, no learned density at
    all). Median ESS/K = 0.0213%, ~500x below the 0.1% bar, despite the
    proposal being measurably ~3x closer to the true posterior than noise.
    Single-shot IS collapses exponentially with dimension regardless of
    proposal quality.
12. Round-1 proposal SEC-FM's core premise, tested directly: assumed the
    residual `(Eta,Lambda)` symmetry is the discrete `(Z_2)^nf` sign-flip
    group, not full `O(nf)` rotation. Four real independent Gibbs chains
    converged to the same posterior (0.92 cross-chain correlation on
    `Lambda@Lambda^T`) but sign-canonicalized `Lambda`/`Eta` correlation
    across chains was statistically indistinguishable from zero. **The true
    residual symmetry is empirically larger than `(Z_2)^nf`** — real,
    practically significant near-rotational degeneracy exists between
    factors.

Three mechanistic lessons fall out of this record, and every one of them is a
design constraint below, not a slogan:

- **Lesson 1 — local corrections cannot fix global mixing.** HMC (#5), its
  preconditioning (#6), and the control variate (#10) are all computations
  *at the current state of a single trajectory*. All three capped out around
  1x-ish efficiency against the same funnel geometry. Whatever this project
  builds next must make a move that is not a function of local curvature.
- **Lesson 2 — one-shot importance sampling collapses exponentially with
  dimension**, independent of proposal quality. Failure #11's proposal was
  genuinely informative (~3x closer to the posterior than noise) and still
  lost by 500x on a ~70-dim space. Any viable mechanism must keep proposal
  dimensionality low per move, or bridge the prior-to-posterior gap in many
  small steps, never one large one.
- **Lesson 3 — the real residual symmetry is bigger and messier than the
  cleanest theoretical guess, and working in invariant coordinates
  (`Lambda@Lambda^T`, `Eta@Lambda`) is necessary but demonstrably not
  sufficient** on its own (failures #8, #10, #11 all used exact/invariant
  machinery and still failed for unrelated reasons). A method must actively
  exploit the symmetry as a *mechanism*, not just read out invariants at the
  end and hope the inference underneath was adequate.

A proposal that only recombines known mechanisms without addressing *why*
each failed is not a new idea. Lie-Jump MCMC is the one round-2 proposal that
all three judges agreed introduces a genuinely new mechanism rather than a
re-skin of rotation-only tricks: it extends the exploitable invariance group
from `O(nf)` rotation to the full `GL(nf)` polar decomposition, adding a
closed-form, acceptance-maximizing **scaling** move aimed directly at the
hierarchical-shrinkage ("vertical") funnel direction that HMC, preconditioning,
and the control variate all failed to fix — the one direction none of those
three local-correction mechanisms ever touched.

## Core mechanism

Augment, never replace, classical Gibbs. After the existing exact
alternating-conjugate `Eta`/`Lambda` update in each outer sweep (or
interleaved with it), run one or more additional Metropolis-Hastings moves
that exploit closed-form invariances of the likelihood `Z = Eta @ Lambda`.
The oracle density (prior + Gaussian-data-term conditional, exactly as coded
today) is reused unchanged — this is a lightweight augmentation to existing
Gibbs code, not a new sampler, no new population/transport infrastructure.

### The group: full `GL(nf)`, not just `O(nf)`

For any invertible `M in GL(nf, R)`:

```
Eta' = Eta @ M,   Lambda' = M^{-1} @ Lambda   =>   Z' = Eta' @ Lambda' = Eta @ Lambda
```

exactly, for *any* `M`, not only orthogonal `M`. Writing the polar
decomposition `M = Q @ S`:

- `Q in O(nf)` — the rotation move. Exactly volume-preserving, Jacobian = 1.
- `S = diag(c_1, ..., c_nf)`, `c_h > 0` — a positive-diagonal scaling move.
  This is new relative to round 1's rotation-only design and is the direct
  answer to risk #2 that round 1 itself flagged and never closed: the
  shrinkage prior drives `tau[h] -> large` which forces `Lambda[h,:] -> 0`
  while `Eta[:,h]` is free to grow commensurately since `Eta@Lambda` is
  unchanged — exactly the diagonal `GL(nf)` degeneracy, and exactly the
  "vertical" funnel direction implicated in failure #5's 193x shortfall.

### Rotation move (carried from v1)

Propose a Givens rotation or `expm(S)` for skew-symmetric generator `S` on a
factor pair, selected by a **closed-form softness map**: pairs with matching
`AlphaInd` and close `tau`/`Psi` ratios are the most promising candidates
(zero training, pure function of sufficient statistics already available in
the sweep). Jacobian is exactly 1 — the likelihood term cancels identically
in the acceptance ratio because `Eta@Lambda` is exactly invariant under any
orthogonal `Q`, so the whole move reduces to a cheap prior-density-ratio
evaluation.

### Scaling move (new in this revision)

Not volume-preserving. `vec(Eta') = (M^T ⊗ I_nsites) vec(Eta)` and
`vec(Lambda') = (I_nspecies ⊗ M^{-1}) vec(Lambda)` give an exact, closed-form
Jacobian:

```
|det M|^(n_sites - n_species)
```

(right-multiplication of an `n_sites x nf` matrix by `M` has Jacobian
`det(M)^n_sites`; left-multiplication by `M^{-1}` on an `nf x n_species`
matrix has Jacobian `det(M)^(-n_species)`; the product gives the stated
exponent). This is included **exactly** in the MH ratio — linear algebra, not
an approximation, the same evidentiary standard already applied to the
rotation move's Jacobian = 1 claim.

Because both the `Eta` and `Lambda` prior quadratic forms and this Jacobian
term are closed-form functions of `t = log(c_h)`, the full per-factor
log-acceptance contribution of a scaling move is an explicit smooth scalar
function:

```
log alpha(t) = -0.5*(exp(2t) - 1)*A_h - 0.5*(exp(-2t) - 1)*B_h + (n_sites - n_species)*t

A_h = Eta[:,h]^T @ Wg[AlphaInd[h]]^{-1} @ Eta[:,h]
B_h = sum_j Psi[h,j] * Lambda[h,j]^2
```

both already-available Gibbs-sweep sufficient statistics. Setting
`d(log alpha)/dt = 0` with `u = exp(2t)` gives a **quadratic in `u`** with a
closed-form root: the acceptance-maximizing scale `c_h*` is available per
factor with zero network and zero search. The move proposes `c_h` near `c_h*`
with a small random perturbation (for reversibility/ergodicity), not a blind
guess.

### Composite moves

At each augmentation step, jointly propose a rotation (softness-selected
factor pair) and/or a scaling move (`c_h` near `c_h*`), accepted/rejected
jointly via one exact MH ratio against the unmodified oracle density. Every
accepted move is a legitimate state transition in native, non-identified
`(Eta, Lambda)` coordinates — there is no mid-chain canonicalization, no
diagnostic relabeling, and therefore no weight-correction bookkeeping of the
kind the SMC-family runner-ups need. Detailed balance holds move-by-move
because every move (rotation, scaling, or composite) carries its own exact
acceptance probability computed from the exact oracle density plus the exact
closed-form Jacobian.

### Grafted strengthening 1 — compound rejuvenation framing, from TL-SMC v2 and NT-ASMC-R

Both SMC-family runner-ups (TL-SMC v2, 14 pts; NT-ASMC-R, up to 7.3 pts)
independently converged on borrowing Lie-Jump's rotation move for their own
rejuvenation kernels, and both explicitly flagged that their tempered-Gibbs
rejuvenation alone cannot execute "a coordinated joint rotation in one step"
— only a dedicated move can. That observation about *why* a coordinated
global move is structurally necessary (Gibbs updates one block conditional on
the other; it cannot jointly rotate or rescale both `Eta` and `Lambda` in a
single step) is adopted here explicitly as the stated justification for why
this augmentation is not redundant with plain Gibbs, strengthening Lie-Jump's
own "why different" argument with language and a mechanism-level argument
independently reached by two other teams analyzing the same problem.

### Grafted strengthening 2 — explicit, numbered numerical-stability unit test, from the general discipline all five round-2 proposals converged on

Multiple round-2 proposals (Lie-Jump itself, TL-SMC v2's Z-freezing check,
A-GF-RPF's gauge/SVD-branch check) treat "this could silently bias the chain
without crashing" as a named, concrete engineering risk requiring a
pre-registered unit test, not a caveat. This document keeps Lie-Jump's own
mandatory brute-force finite-difference Jacobian check (below) but promotes
it from a risk-section mention to a blocking step in the test plan: no
acceptance-rate claim is trusted until the Jacobian sign and exponent are
verified against finite differences on small synthetic cases, because the
Jacobian exponent `(n_sites - n_species)` can be tens-to-hundreds for
realistic HMSC shapes, making `|det M|^exponent` extremely sensitive to a
sign or off-by-one error that would not show up as a crash — only as a
subtly wrong stationary distribution.

## Identifiability handling, given the empirically-larger-than-`(Z_2)^nf` symmetry finding

Failure #12 falsified the assumption that the real residual symmetry reduces
to discrete per-factor sign flips: four real Gibbs chains, provably converged
to the same posterior (0.92 cross-chain correlation on the invariant
`Lambda@Lambda^T`), showed sign-canonicalized `Lambda`/`Eta` correlation
indistinguishable from zero. The real symmetry is bigger and messier than
`(Z_2)^nf`.

This proposal's answer is not to assume a group size and quotient it away —
it is to **turn the gauge freedom into the literal object the sampler moves
along**, and to *measure* its actual size empirically rather than assume it.
Concretely:

- The relevant group is `gl(nf) = so(nf) ⊕ diag-subset-of-sym(nf)`: `so(nf)`
  (dimension `nf(nf-1)/2`, antisymmetric generators, rotation, exactly
  measure-preserving) direct-summed with the diagonal scaling generators
  (dimension `nf`, not measure-preserving, Jacobian computed exactly above).
  This is a genuine Cartan-type polar decomposition of the matrix Lie group
  that actually acts on the likelihood — `Z = Eta @ Lambda` is `GL(nf)`-
  invariant, strictly larger than the `O(nf)` invariance alone, and strictly
  larger than SEC-FM's falsified `(Z_2)^nf` assumption.
- Full off-diagonal symmetric generators (shears mixing scale changes between
  factor pairs with different `tau`) are a natural further extension of this
  decomposition but are **deliberately excluded from the core proposal** —
  kept to the per-factor diagonal case where the closed-form quadratic solve
  applies cleanly. This is a stated future extension, not a hidden risk,
  since adding more generators only ever changes efficiency, never validity
  (any generator still yields an exact MH ratio against the exact oracle
  density).
- The chain runs entirely in native, non-identified `(Eta, Lambda)`
  coordinates throughout. There is no TL-SMC-style "never rewrite stored
  particles mid-chain without a weight correction" caveat to maintain,
  because every move — rotation, scaling, or composite — already carries its
  own exact acceptance probability. Downstream reporting uses the same
  rotation/scaling-invariant summaries as the classical pipeline
  (`Eta @ Lambda`, `Lambda^T @ Lambda`).
- The soft/hard partition of directions worth exploiting (which rotation
  pairs, which factor scalings) is determined empirically by the cheap test
  below, covering both the rotation and scaling categories — nothing about
  the group's effective size is assumed a priori. This directly continues
  lesson 3 rather than merely acknowledging it: SEC-FM assumed a group too
  small; this design measures the group's practical extent in both the
  `O(nf)` and the diagonal-`GL(nf)` directions before trusting either.

## Training objective

**Stage 1 — closed-form, zero learned parameters, does the majority of the
work.**
- Rotation: the softness map from `AlphaInd` equality and `tau`/`Psi` ratios
  (v1, unchanged), driving which Givens pairs to propose.
- Scaling: the closed-form `c_h*` derived above (exact quadratic root in
  `u = exp(2t)`) replaces guessing a scale entirely. This alone may already
  be sufficient to pass the cheap test for the scaling axis with no learned
  component.

**Stage 2 — primarily online/adaptive, not offline-amortized**, specifically
to minimize reliance on the simulated-context-generalization mechanism
implicated in failures #4, #7, and #9. Using standard diminishing-adaptation
MCMC theory (Roberts & Rosenthal), periodically (e.g. every 500 sweeps)
re-estimate from the chain's own recent real trajectory — pooled across
chains if running >1, as is already standard practice for R-hat diagnostics —
empirical acceptance rates per rotation-pair and per-factor scaling move, and
empirical post-accept squared-jump sizes in `Lambda@Lambda^T`, applying
Robbins-Monro-style updates to proposal step sizes and pair-selection
probabilities, with the adaptation probability decaying to zero to preserve
ergodicity. This requires no training data, no simulated contexts, and no
network as a baseline.

An **optional** offline amortized network `f_phi` (REINFORCE/policy-gradient
objective over simulated `(tau, AlphaInd, Psi, n_sites, n_species)` contexts)
remains available strictly as a warm-start for the online adaptation's
initial step sizes and pair-selection prior, shortening burn-in — but it is
explicitly demoted to "accelerant with a well-defined, safe no-op fallback,"
never "the mechanism." This design principle — learned components may only
affect speed, never correctness — is shared with A-GF-RPF and TL-SMC v2 and
is kept here deliberately rather than treated as a point of difference.

### Grafted strengthening 3 — calibration discipline, from HMSC-PFN-D v2

HMSC-PFN-D v2 (the amortized-regression runner-up) earned its judges' respect
specifically for refusing to trust a single aggregate metric: it requires
correlation, calibration/coverage, *and* a sharpness-vs-informativeness check
to all pass jointly, because failure #7 showed aggregate correlation alone
can be misleadingly inflated by a method that has learned nothing of
substance. The analogous discipline is adopted here for the **optional**
offline warm-start network only (never for the core closed-form mechanism,
which needs no such check because it is derived, not learned): if `f_phi` is
ever trained, its warm-start proposal widths/pair-priors must be validated
against the online-adaptive scheme's own converged values on held-out real
chains, not just checked for plausible-looking acceptance rates on its
training distribution — a warm start that is confidently wrong is worse than
no warm start, exactly the "calibrated but uninformative" trap HMSC-PFN-D v2
built machinery to catch in its own, very different setting.

## Why this is genuinely different from all twelve prior failures

- **#1 (joint independence-MH flow), #2 (joint Gaussian v1), #9 (Beta-block
  SNIS):** all are one-shot, full-state amortized proposals. This proposal
  never proposes a full joint state — every move's proposal dimensionality is
  at most `nf(nf-1)/2 + nf` (rotation generators plus per-factor log-scales),
  not the full ~70-520 dimensional space, and nothing is amortized across
  contexts for the core mechanism.
- **#3, #4 (orbit-averaged / IWAE / plain-ELBO representations), #7
  (diffusion), #8 (point regression):** all are amortized generative or
  regression mechanisms trained to imitate a posterior or a point estimate.
  This proposal trains nothing to imitate anything; every move is validated
  move-by-move by an exact MH accept/reject against the unmodified oracle
  density.
- **#5 (HMC), #6 (preconditioning), #10 (control variate) — Lesson 1:** all
  three are local, current-state-only corrections (a dynamics correction, a
  metric correction, an estimator correction, respectively), and all three
  capped out near 1x against the funnel. This proposal's rotation and scaling
  moves are each a single coordinated **global** linear transform touching
  every entry of `Eta` and `Lambda` simultaneously — a closed-form jump to
  the acceptance-optimal point along an entire degenerate orbit in one step,
  not an infinitesimal gradient-based or current-state-only nudge. The
  scaling move specifically targets the "vertical" shrinkage-funnel direction
  that none of #5/#6/#10 ever touched — this is the single largest gap this
  revision closes relative to v1, which only had the rotation (horizontal)
  move.
- **#1, #11 — Lesson 2:** one-shot IS collapses exponentially with
  dimension, independent of proposal quality (failure #11's proposal was
  genuinely ~3x more informative than noise and still lost by 500x). This
  proposal is not importance sampling at all — every move is a pointwise MH
  ratio between one proposed state and the current state, so there is no
  importance-weight-variance mechanism to collapse.
- **#12 (SEC-FM) — Lesson 3, and the insufficiency of #8/#10/#11's invariant
  coordinates:** SEC-FM assumed the wrong (too small) symmetry group and
  collapsed; this proposal does not assume the group's effective size at
  all — it empirically measures the soft/hard partition across both rotation
  and scaling directions via the cheap test before trusting either, and
  explicitly scopes to the diagonal `GL(nf)` case it can solve exactly while
  flagging full shears as a costed future extension. Unlike #8/#10/#11, this
  is not an invariant-coordinate inference method — it operates on raw
  `Eta`/`Lambda` throughout and reads out invariants only for final
  reporting, so it cannot inherit their specific failure mode (correct
  coordinates, inadequate inference underneath).
- **Versus this round's SMC/particle-flow runner-ups (TL-SMC v2, A-GF-RPF,
  NT-ASMC-R):** all three carry population-size, resampling, or SVGD-collapse
  risk and run as new sampler infrastructure; the fact that two of them
  (TL-SMC v2, NT-ASMC-R) explicitly borrow this proposal's rotation move into
  their own rejuvenation kernels is itself evidence this is the round's
  generative idea, not a derivative one. This proposal runs as a lightweight
  augmentation to the existing, unmodified classical Gibbs kernel — no new
  population, no new resampling logic, no new particle-flow machinery — and
  its cheap first test is a closed-form solve against already-saved real MCMC
  states with zero training, the cheapest and most surgically falsifiable
  test of the round.
- **Versus HMSC-PFN-D v2:** orthogonal, not competing — HMSC-PFN-D v2 is an
  amortized-regression approach on `Omega = Lambda^T Lambda` that never
  touches raw `(Eta, Lambda)` sampling. Potentially complementary as a cheap
  diagnostic or initialization prior, not an alternative to this mechanism.

## Cheap first test

Reuses the exact oracle code and the same saved real classical-Gibbs chain
already built for failures #5/#6/#10/#11/#12 (60 sites, 15 species, 3
factors, 4000 retained sweeps) — no new data generation, directly comparable
to every prior result on this problem.

**Step 0 (blocking, from grafted strengthening 2): numerical-stability unit
test before any acceptance-rate claim is trusted.**
- Verify the Jacobian exponent `(n_sites - n_species)` and the resulting
  `|det M|^exponent` against a brute-force finite-difference Jacobian on
  small synthetic cases, checking both sign and magnitude.
- Separately verify, for realistic HMSC shapes this repo targets and at
  least one larger case (e.g. 300 sites x 30 species), that the Jacobian
  exponent does not under/overflow float64 at the proposal widths used
  below. All acceptance-ratio arithmetic must be computed in log-space (as
  `log alpha(t)` already is above) if this check fails.

**1. Rotation arm (unchanged from v1):** categories (a) structurally-matched
Givens pair via the softness map, (b) random pair, (c) Haar-uniform `O(nf)`,
at small and large angle scales. Record acceptance rate and post-accept
`Lambda@Lambda^T` jump size.

**2. Scaling arm (new):** for each factor `h`, compute `A_h`, `B_h` from the
saved state, solve the closed-form quadratic for `c_h*`, and compare: (d)
propose `c_h` near `c_h*` with small multiplicative jitter, (e) a naive
scaling (`c_h` from a fixed-width lognormal centered at 1, ignoring `A_h/B_h`),
(f) `c_h` from a wide uninformed range (uniform in log-space over, e.g.,
`[-2, 2]`), each using the exact closed-form Jacobian in the acceptance
ratio. Record acceptance rate and jump size per category.

**3. Composite test:** combine the best-performing rotation category with the
best-performing scaling category in one joint proposal; measure whether the
combined acceptance rate / jump size materially exceeds either move type
alone (testing complementarity rather than redundancy).

**Decision rule:**
- If category (d) does not substantially beat (e)/(f) — target 2-3x
  acceptance rate with materially larger jumps — the closed-form optimum is
  not capturing the real degeneracy direction, and the scaling-move premise
  is falsified cheaply. Fall back to the rotation-only design (v1), which
  remains independently valid regardless of this outcome.
- If (d) passes, this validates the `GL(nf)`-extension premise and justifies
  building the online-adaptive calibration loop (still no network) as the
  next, still-cheap step. A full offline amortized network remains optional
  and lowest priority.
- Passing this test is **necessary but not sufficient**: a follow-up ESS/sec-
  vs-plain-Gibbs comparison (mirroring failure #6's precise 1.3x measurement
  methodology) is required before claiming the composite move clears the
  efficiency bar that sank HMC (193x short) and nulled the control variate
  (1.0x). This proposal could still fail at that later, more expensive gate
  even if the cheap acceptance/jump-size test passes cleanly — exactly the
  trap failure #5 fell into (fully correct, still 193x too slow), which is
  why this test is explicitly scoped as necessary-not-sufficient rather than
  a final verdict.

## Risks and limitations

1. **Carried from v1.** The closed-form rotation "softness" mechanism may not
   fully capture failure #12's observed near-continuous degeneracy; benefit
   scales with `nf` and may be small for `nf = 2-3`. Oracle-density
   evaluation cost per proposal must stay cheap relative to a full Gibbs
   sweep for real wall-clock gains. Both unchanged, both gated by the cheap
   test.
2. **Scaling-move-specific.** The Jacobian exponent `(n_sites - n_species)`
   can be tens to hundreds for realistic HMSC shapes, making
   `|det M|^exponent` extremely sensitive to `c_h` — too-wide proposals will
   be near-always-rejected, too-narrow proposals will be trivially near-
   identity, and a sign or off-by-one error in the exponent derivation would
   silently bias the chain rather than crash it. This is why the unit test
   is a blocking Step 0, not a risk-section footnote.
3. **Online-adaptive (Robbins-Monro) calibration**, while standard in
   principle, requires correctly implementing diminishing adaptation to
   preserve ergodicity. A naive implementation that adapts forever without
   decay risks breaking the Markov property's validity guarantees — this
   must be implemented against established diminishing-adaptation conditions
   (Roberts & Rosenthal), not ad hoc.
4. **Scope limitation.** Restricting the scaling generator to the diagonal
   subspace (rather than full symmetric shears) is deliberate, for
   tractability. If the cheap test shows diagonal scaling alone captures only
   part of the vertical funnel, the natural next step — full symmetric
   generators — loses the simple closed-form per-factor quadratic solve and
   would need either numerical per-move optimization or a learned proposal:
   a real complexity escalation that should only be paid for if diagonal-only
   is empirically shown insufficient at the later ESS/sec gate.
5. **Necessary-not-sufficient test coverage.** As with v1, passing the cheap
   acceptance/jump-size test does not establish ESS/sec superiority over
   plain Gibbs. This is the single most important lesson from this project's
   own history (failure #5 passed a correctness-only gate and still lost by
   193x) and must not be treated as closed by the cheap test alone.
6. **Optional warm-start network (Stage 2).** If ever built, it inherits the
   same simulated-to-real generalization risk that degraded failures #4, #7,
   and #9, and must be validated against the online-adaptive scheme's own
   converged values on real chains before being trusted — not merely checked
   for plausible training-distribution behavior. It remains strictly
   optional and is not on the critical path to validating this proposal.

## Relationship to other round-2 proposals (for context, not competing claims)

TL-SMC v2 and NT-ASMC-R both independently adopted this proposal's rotation
move into their own rejuvenation kernels, and both explicitly leave the
shrinkage-funnel ("vertical") direction unaddressed in their own write-ups —
this proposal is the one that targets it directly, with a closed-form
solution rather than relying on tempering rungs or particle resampling to
average it out. A-GF-RPF (repulsive particle flow) is a legitimately
different mechanism class (deterministic transport vs. single/few-chain MH)
and remains a live, independent option; its own write-up already imports this
proposal's softness map as an optional kernel feature. HMSC-PFN-D v2 is
orthogonal (amortized regression on `Omega`, never touching raw
`Eta`/`Lambda` sampling) and is not in competition with this mechanism.

None of these relationships change the recommended next step: run the cheap
first test above, on real saved MCMC states, with zero training and zero new
infrastructure, before any further design or implementation investment.
