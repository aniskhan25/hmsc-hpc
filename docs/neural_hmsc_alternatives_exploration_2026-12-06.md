# Neural and Non-Classical Alternatives to HMSC: A Pure-Ideation Catalog

**Date:** 2026-12-06 · **Branch:** `feature/neural-transport-hmsc` · **Status:** ideation only — nothing below has been implemented, verified, or run.

---

## 1. Scope and method

This document is the output of a **pure-ideation exploration pass**. No code was written. No test was run. No mathematical claim below has been verified. Nothing here is validated, and no entry should be treated as more than a hypothesis until someone does the work.

**Method.** The sweep was run as a single orchestrator over a domain decomposition:

- **Seven parallel domain scouts**, each searching existing knowledge within one territory: amortized/generative inference; neural-augmented exact MCMC; alternative latent-structure representations; surrogate/emulator methods; classical hybrid samplers; the JSDM and spatial-statistics domain literature; and a deliberate cross-domain wildcard (robotics, CV, NLP, genomics, signal processing).
- **One completeness critic**, run after the scouts, whose job was to find technique families the scouts had collectively missed rather than to add more of what they had.
- **This synthesis pass**: dedupe across scouts, categorize, judge novelty against the project's own ledger, and rank.

**Raw pool:** 84 ideas (68 from the scouts, 16 from the critic). **After dedupe and merge:** 69 entries, of which one (A3) is newly synthesized here from a precondition that appeared independently in roughly fifteen scout cheap-tests.

---

## 2. Why this catalog is shaped the way it is

This project has an unusually informative failure ledger, and it should constrain what gets built next.

**Three validated positives in 25+ attempts** — Lie-Jump MCMC (2.5–3.8x, in production), a CMA-ES move-selection policy on top of it, and the Intercept-Sweep Gibbs move (1.6–3.8x, in production). All three share one signature: **an exact, zero-bias, closed-form move layered on top of the unmodified classical Gibbs sampler.** Never a replacement of the model. Never a learned component standing alone without an exact correction.

**Against that: ~8 whole-model neural replacement failures and ~15 exact-move failures.** The neural replacements failed on calibration and on amortization across contexts (the diffusion/SBI line reached 0.996 correlation *non-amortized on one target* and plateaued at ~0.35 *amortized across held-out contexts*, later shown indistinguishable from noise). The exact moves mostly failed on a single recurring signature: **a mechanically correct local move shows a big gain in isolation and the gain evaporates once a real, dominant spatial Eta/Lambda random effect is present.** That signature has now fired roughly two dozen times.

Three consequences for how this catalog is written:

1. Every entry carries an explicit **prior-art status**: *genuinely untried*, *variant of a closed result (with what differs)*, or *restatement, listed for completeness only*.
2. Entries that respect the hybrid-exact lesson are surfaced first and ranked higher. Entries that knowingly re-enter high-risk amortized-replacement territory are kept — the brief asked for completeness — but labeled as such.
3. Two whole categories exist that no scout originally produced and that the ledger implies are overdue: **diagnosing the bottleneck before curing it**, and **attacking the denominator of ESS/sec** rather than the numerator.

---

## 3. Coverage of the completeness critic's gaps

The critic identified fourteen structural omissions in the scouts' collective output. Status after this synthesis:

| # | Gap | Covered by |
|---|---|---|
| 1 | Deterministic approximate inference entirely absent (EP, Laplace, INLA) | **D1, D2** |
| 2 | No idea targets the *denominator* of ESS/sec | **B1**, with B2–B4 |
| 3 | Nobody proposed marginalizing Eta out | **C1** |
| 4 | The efficiency metric itself was never audited | **A2** |
| 5 | Unbiased/coupled MCMC and many-short-chains missing | **E1, B3** |
| 6 | Statistical-physics samplers for Gaussian fields missing | **C5, G3** |
| 7 | Non-latent-variable association representations absent | **L1** |
| 8 | Everything assumes one random level and probit data | **F1** (nr > 1); **count-data path: still uncovered** — see note below |
| 9 | Total project compute was never the unit of account | **E3, E4** |
| 10 | No idea targets run length as a decision | **B2** |
| 11 | Output-side Rao-Blackwellization conflated with the failed ZV attempt | **E2** |
| 12 | The bottleneck's cause was never decomposed | **A1** |
| 13 | SPDE/GMRF only mentioned in passing | **C2** |
| 14 | — (metric/invariants, folded into #4) | **A2** |

**Gap 8 is only half closed.** The nr > 1 cross-level degeneracy got a proposal (F1). The **Poisson/Polya-Gamma count-data path did not** — where PG's auxiliary ω makes the per-observation precision heteroscedastic and destroys the Kronecker/homoscedastic structure the probit path enjoys. This matters beyond coverage bookkeeping: it is the stated kill-risk for C1, the highest-leverage idea in the catalog. **No entry in this document addresses inference on the count-data path.** That is a real hole and is flagged here deliberately rather than papered over.

---

## 4. Dedupe notes — where domains converged independently

Independent convergence across unrelated scouts is itself evidence, so the merges are recorded rather than silently applied. Sixteen reductions:

- **Learned preconditioner for the Eta linear solve** — proposed independently by the JSDM-literature scout (GNN neural-incomplete-factorization) and the wildcard scout (graph-structured preconditioner from the learned-simulator literature). → **I4**
- **DeepRV-style pretrained GP-prior decoder** — proposed independently by the surrogate scout and the JSDM-literature scout, both citing the same 2025 result. → **I3**
- **Neural delayed-acceptance pre-filter** — proposed independently by the amortized-generative scout and the wildcard scout. → **I1**
- **Correct-group symmetry transport** (fixing SEC-FM's falsified premise) — the neural-exact-MCMC scout proposed *learning* the residual group empirically; the JSDM scout proposed *assuming* the larger O(nf). Same diagnosis, two repairs. → **H5**
- **Learned position-dependent Riemannian metric** — the neural-exact-MCMC scout (Fisher-divergence training) and the classical-sampler scout (neural surrogate Fisher metric). → **H3**
- **In-context/PFN warm start for the global block** — amortized-generative scout and wildcard scout. → **K1**
- **Learned spatial covariance kernel** — deep-kernel learning and spectral neural operator, both from the alt-latent-structure scout, identical target and risk profile. → **J1**
- **GNN-derived structured prior on Lambda / the shrinkage ladder** — alt-latent-structure scout (phylogeny graph) and JSDM scout (species-similarity bipartite graph). → **J3**
- **Parallel tempering** — three variants collapsed into one family entry. → **G1**
- **SMC** — annealed SMC, neural-twisted SMC, and CRAFT/AFT collapsed into one family entry sharing one kill-risk. → **G2**
- **Consensus MC** — base and learned-partition variants. → **G4**
- **SGHMC** — base and control-variate-corrected variants. → **G5**
- **AlphaInd cheap evaluation** — truncated eigenbasis, NRE classifier, and adaptive multi-resolution grid, all gated by the same precondition. → **I7**

**One synthesized entry (A3)** was added because roughly fifteen scout cheap-test sketches independently reduced to the same prerequisite — *profile the production sweep* — which nobody proposed as work in its own right.

---

## 5. The catalog

Each entry: **Target** · **Mechanism** · **Why HMSC** · **Prior-art status** · **Risks** · **Cheap test**.

---

### A. Diagnose and measure before curing

*Rationale: twenty-four falsifications share one signature, which means the project has repeatedly proposed cures for a bottleneck whose cause has never been separated into components, scored with a ruler that was never audited.*

**A1. Clamp-at-truth attribution of the spatial block's slow mixing**
**Target:** the standing lesson itself — *which* mechanism makes Eta/Lambda mix slowly.
**Mechanism:** one synthetic dataset with known truth; five runs of the unmodified production sampler, each clamping one candidate cause at its true value — (i) residual GL(nf) orbit beyond Lie-Jump's reach, (ii) alpha–Eta coupling, (iii) tau/Delta shrinkage funnel, (iv) nf over-specification producing near-null random-walking factors, (v) weak information from rare species. Score how much integrated autocorrelation of Ω each clamp removes.
**Why HMSC:** each of the five implies a completely different remedy family, and four are cheap to address once identified. If (iv) dominates, the right fix is the reversible-jump nf work already sitting in `examples/` rather than any new move.
**Prior-art status:** genuinely untried, and not a technique — it is the measurement the failure history most strongly implies and that none of the 84 ideas proposed.
**Risks:** all five may contribute comparably, giving no direction; clamping at synthetic truth can understate couplings that only appear at real signal-to-noise ratios.
**Cheap test:** it *is* the cheap test — five short runs. Arguably precedes everything else in this document.

**A2. Re-score the efficiency gate on GL(nf)-invariant functionals**
**Target:** the evaluation criterion, and retroactively the verdicts on all prior attempts.
**Mechanism:** stop scoring on pointwise-identified scalars (tau[1], Beta[0,:]); score on Ω = Lambda'Lambda, its spectrum, and variance-partitioning summaries, using multivariate ESS and R-hat, optionally with Procrustes/varimax alignment. Re-run over already-stored chains.
**Why HMSC:** Eta and Lambda are not pointwise identified, so per-element ESS on them is ill-posed — which is presumably why the gate retreated to a few scalars. But that gate can misclassify in both directions: a move that accelerates the association structure while leaving tau[1] alone reads as a failure.
**Prior-art status:** genuinely untried; no prior attempt and no scout examined the metric.
**Risks:** most likely outcome is that all 24 verdicts are confirmed — though the gate then becomes defensible rather than merely conventional; multivariate ESS on an ns × ns Ω needs principled dimension reduction.
**Cheap test:** recompute ESS/sec on Ω-invariants from the stored chains of MGP Ladder-Shear, Collapsed BetaSel's 2026-10-21 escalation, and Intercept-Sweep's weaker production-path result. Post-processing only.

**A3. Per-block wall-clock and per-block ESS profile of one production sweep** *(synthesized here)*
**Target:** the prerequisite shared by ~15 other entries in this catalog.
**Mechanism:** instrument one representative production sweep and report, per block (Beta, Gamma/V, Lambda, Eta, AlphaInd, Z, BetaSel, Delta/tau), the wall-clock share and the realized ESS contribution — plus, within Eta, the split between spatial linear algebra, data-touching einsums, RNG, and graph dispatch.
**Why HMSC:** roughly fifteen scout cheap-tests independently reduce to "profile first, then decide" (I1–I7, H9, K3, and others). Several whole idea families die or live on a single number from this profile. Producing it once kills the dead ones at zero further cost.
**Prior-art status:** genuinely untried as deliberate work, though fragments may exist in prior experiment logs — check before re-running.
**Risks:** none statistical; it is measurement. The only risk is that TF graph-mode makes per-block attribution awkward and the profile comes back too coarse to decide with.
**Cheap test:** this is the cheap test.

**A4. Balanced/calibrated ratio estimator (BNRE) as a calibration diagnostic, never a sampler**
**Target:** the chain's own credible intervals for the association structure.
**Mechanism:** train a balancing-regularized ratio estimator and deploy it only as a side diagnostic flagging when the classical chain's running intervals look miscalibrated against a conservative calibration-theoretic bound.
**Why HMSC:** BNRE's balancing penalty was invented against exactly the "posteriors too narrow" symptom that killed generative-neural-hmsc v1–v3.
**Prior-art status:** variant of closed territory — the architecture is cousin to what failed, but the *use* (diagnose, not replace) never has to clear the efficiency gate that killed everything else.
**Risks:** inherits the amortized-generalization gap that plateaued the diffusion-SBI line at 0.35, so it could give false reassurance on a genuinely novel dataset; second model to maintain for a monitoring-only benefit.
**Cheap test:** retroactively re-score the existing closed v1–v3 outputs with a balancing-style calibration metric — would the known failure have been auto-flagged? Zero new training.

---

### B. The denominator of ESS/sec — compute, with zero statistical risk

*Rationale: all 84 ideas and all 25+ attempts targeted mixing. Nobody targeted sweeps-per-second.*

**B1. Chain-batched, XLA-compiled, selectively mixed-precision sweep**
**Target:** every block equally; changes no statistics at all.
**Mechanism:** add a leading chain axis so one `tf.function` executes a whole batched Gibbs sweep producing nChains states at once (replacing the sequential Python loop at `run_gibbs_sampler.py:224`); compile with XLA; use float32/bfloat16 for the O(ny·ns) data-touching einsums and the Z/PG layer while retaining float64 for the spatial Cholesky, log-determinants, and shrinkage ladder. Cross-chain diagnostics become free in-graph.
**Why HMSC:** grounded in the code — the chain loop is sequential and `gibbs_sampler.py` is float64 throughout. At realistic sizes the per-sweep kernels are plausibly launch-latency- and bandwidth-bound rather than FLOP-bound, so batching 4–8 chains may cost barely more wall-clock than one. **A 4x here exceeds two of the three validated positives, with zero correctness risk from the mathematics.**
**Prior-art status:** genuinely untried, orthogonal to everything. Also an enabling precondition for E1 and B3.
**Risks:** reduced precision could degrade the spatial factorization's conditioning and introduce error through numerics rather than through the math — a failure mode harder to detect than any faced so far, so the precision boundary must be verified against a float64 reference chain; batched Eta/Lambda may exceed GPU memory; may be judged "engineering, not research" despite the payoff.
**Cheap test:** time one existing sweep at nChains=1 against a naively tiled nChains=4 on the same device. Linear scaling kills it; anything sublinear quantifies the free gain before a line of the batched sampler is written.

**B2. Learned (or classical) stopping rule trained on the project's own chain archive**
**Target:** total chain length.
**Mechanism:** train a small classifier on finished chains to predict, from a short prefix of diagnostics, the sweep index past which the Ω estimate no longer moves by more than MCSE. Stop converged chains; extend unconverged ones. Every retained draw is exactly what the unmodified kernel produced.
**Why HMSC:** production uses a fixed, conservative sweep count serving every dataset, so easy cases are over-sampled. The training set — 25+ experiments with replicates — already exists and needs no simulator.
**Prior-art status:** genuinely untried. Never has to beat the classical sampler at anything; only has to notice when it is already done.
**Risks:** stopping on the chain's own statistics is optional stopping and can bias the retained estimate unless pre-registered with a conservative safety margin (stop late, never early); the ceiling is bounded by how over-conservative current settings are.
**Cheap test:** on stored finished chains, find the first sweep where Ω came within MCSE of its final value; compare to the sweep count actually run. The ratio across the archive is the entire achievable gain, readable off existing files today, before any classifier exists.

**B3. Many short chains with nested R-hat, scored on invariants**
**Target:** how the sweep budget splits between chain count and chain length.
**Mechanism:** following Margossian–Gelman, allocate LUMI's budget to many short well-warmed chains and estimate quantities as cross-chain averages, which do not require long within-chain decorrelation.
**Why HMSC:** the hardware gives wide parallelism and the measured pathology is long within-chain autocorrelation — exactly what cross-chain estimation sidesteps. Composes with B1 (needs cheap parallel chains) and A2 (needs invariant scoring).
**Prior-art status:** genuinely untried. No swaps (unlike G1), no importance weights (unlike G2), no data partitioning (unlike G4) — every chain targets the same posterior with the same kernel.
**Risks:** valid only if warmup reliably reaches stationarity, and for a 520-dim degenerate block that *is* the project's problem — this may merely relocate the cost; cross-chain averaging of Eta or Lambda is meaningless under GL(nf) non-identifiability, so it is strictly downstream of A2.
**Cheap test:** pure re-slicing of stored output — compare ESS of Ω-invariants from k long chains against the same total sweeps regarded as many short chains with fixed warmup discarded.

**B4. Meta-learned or bandit adaptive Gibbs scan scheduler**
**Target:** the systematic-scan order and frequency across all blocks; no block's math changes.
**Mechanism:** a contextual bandit or small RL policy allocates sweep time across blocks (e.g. run Eta/Lambda 2–3x per Beta update) with realized ESS/sec as reward.
**Why HMSC:** adaptive-scan theory says order and frequency affect mixing, and this project has unusually firm knowledge of which block dominates.
**Prior-art status:** genuinely untried — distinct from the CMA-ES policy, which chose among move flavors *within* one block; this reallocates frequency *across* blocks. Near-zero correctness risk.
**Risks:** headroom is likely small once the dominant block already has its own exact speedups; RL machinery may be overkill versus a hand-tuned heuristic.
**Cheap test:** compare current fixed scan against the trivial heuristic "run Eta/Lambda twice per Beta/Gamma update." No benefit there means no headroom for a learned scheduler either.

---

### C. Exact reparameterization and representation of the dominant block

**C1. Eta-marginalized (fully collapsed) sampler on the Kronecker covariance**
**Target:** the Eta/Lambda block, by removing Eta from the state space entirely.
**Mechanism:** Eta is Gaussian a priori and enters only through Eta@Lambda, so integrate it out: conditional on the Albert–Chib Z layer, Z ~ N(XBeta, Σ_r K_r(α_r) ⊗ Λ_r'Λ_r + Σ ⊗ I). Sample Lambda, alpha and Beta from this marginal with exact MH/HMC, exploiting Kronecker structure (one eigendecomposition per alpha candidate — already precomputed for the AlphaInd grid — plus one Gram operation) so cost is O(ny³ + ns³) rather than O((ny·ns)³). Recover Eta by an exact conditional draw only when needed for output.
**Why HMSC:** **only Lambda'Lambda survives the marginalization.** The GL(nf) orbit that Lie-Jump navigates, that SEC-FM mis-modeled, and that H5 and C6 try to quotient away simply does not exist in this parameterization. Collapsing is also the strongest form of Rao-Blackwellization; Liu–Wong–Kong says it cannot increase the autocorrelation of retained parameters. This attacks the project's most-diagnosed pathology at its source rather than navigating it.
**Prior-art status:** genuinely untried on the dominant block — "collapsed" appears in this project only for BetaSel. It is the structural *complement* of Lie-Jump and Intercept-Sweep, which exploit degeneracies that exist precisely *because* Eta is explicit.
**Risks:** the Kronecker identity holds exactly only when per-observation precision is homoscedastic across species — true on the probit path, **false on the Poisson/PG path** where ω makes iD data-dependent (`updateZ.py:177`); the collapsed Lambda conditional is no longer conjugate and needs MH/HMC on a block where exact-gradient HMC was already 193x short; missing-data masking breaks Kronecker structure per row.
**Cheap test:** no code — confirm from `updateZ.py` that the probit branch's iD is constant across species, then arithmetically compare the collapsed path's per-sweep cost against the current Eta + Lambda + AlphaInd cost at production ny, ns, nf. If not clearly lower, it dies on arithmetic alone.

**C2. SPDE / GMRF sparse-precision reparameterization of the spatial kernel**
**Target:** the spatial covariance representation and its per-sweep linear algebra.
**Mechanism:** the Lindgren–Rue result makes a Matérn field exactly equivalent to a GMRF with sparse precision on a triangulated mesh. Substitute that sparse precision into Eta's existing exact Gaussian conditional — dense O(n³) factorization becomes roughly O(n^1.5) sparse Cholesky, conditional form and exactness unchanged. Optional narrow learned component: a network choosing mesh refinement, which affects accuracy-vs-cost only, never validity given the mesh.
**Why HMSC:** exact classical equivalence, not an approximation, on the dominant block; it is the mainstream production answer in spatial statistics for this exact shape, which is evidence it survives contact with irregular real geometries. Stacks naturally with C1 and C5.
**Prior-art status:** genuinely untried as its own lever — NNGP/Vecchia appears only as an aside inside one delayed-acceptance idea, and C3 changes the model's rank rather than its representation.
**Risks:** alpha enters the sparse precision nonlinearly, and the AlphaInd grid currently precomputes one eigendecomposition per candidate — under SPDE that becomes one sparse Cholesky per candidate per sweep, possibly a net loss; exact only for Matérn at specific smoothness; **for a few hundred sites dense factorization already wins and the idea is moot.**
**Cheap test:** compare n_sites in actual production datasets against the empirical crossover where sparse Cholesky beats dense eigendecomposition (typically low thousands). Hundreds → dead, no implementation. Thousands → the saving compounds.

**C3. Exact inducing-point / predictive-process Eta representation**
**Target:** how the spatial covariance is represented and factorized.
**Mechanism:** rather than optimizing inducing points through a variational ELBO, treat a small inducing set as auxiliary variables with an exact conjugate Gaussian conditional — Eta_full | Eta_inducing, alpha is exactly multivariate normal via the Nyström identity, so Gibbs updates the cheap low-dimensional inducing block then the conditional full field, with zero approximation to the *posterior*, only to the covariance's rank.
**Why HMSC:** the dense covariance solve dominates runtime at many sites, and predictive-process constructions are exact reductions of a GP, compatible with the one working pattern.
**Prior-art status:** genuinely untried; a different axis from all closed *move* proposals.
**Risks:** exact only for the *reduced-rank model* — if the true field has fine-scale structure the inducing set cannot carry, the model itself changes, which must be checked at production site density (precisely the escalation that killed Ladder-Shear); helps only if the sampler is solve-bound rather than mixing-bound.
**Cheap test:** back-of-envelope the current per-sweep solve cost against a predictive-process reduction at 10–20% inducing locations; check synthetic Eta recovery at matched inducing count reproduces the full-rank posterior within MCSE.

**C4. Circulant-embedding FFT exact sampling of the spatial field**
**Target:** the per-sweep cost of drawing from Eta's Gaussian conditional.
**Mechanism:** where site locations embed or pad onto a regular grid, circulant embedding of a stationary covariance gives **exact** Gaussian field simulation in O(n log n) instead of O(n³) Cholesky.
**Why HMSC:** a pure algorithmic speedup with zero statistical change, aimed at the one block everything else keeps failing against.
**Prior-art status:** genuinely untried; every closed attempt proposed a new move or a learned approximation, never a classical exact fast transform substituted for an exact linear-algebra step.
**Risks:** real survey sites are irregular, so embedding needs padding/interpolation choices that may negate the speedup; HMSC's kernel may not be strictly stationary/isotropic.
**Cheap test:** inspect a representative dataset's coordinate distribution for grid-embeddability with modest padding, and confirm kernel stationarity. Highly irregular with large gaps → poor fit, stop.

**C5. Fourier-accelerated and multigrid Monte Carlo for the spatial field**
**Target:** the Eta field's *autocorrelation*, via its mode spectrum rather than its coordinates.
**Mechanism:** two exact lattice-field-theory techniques for near-Gaussian fields with critical slowing down. Fourier acceleration assigns a mode-dependent effective mass/step size in the kernel's spectral basis so slow long-wavelength modes get the large steps they need, with the scaling read off the covariance's analytic spectrum. Multigrid MC performs exact conditional updates on a hierarchy of coarsened field representations, which **provably removes critical slowing down for Gaussian actions.**
**Why HMSC:** at a large spatial range the Eta field *is* a near-critical Gaussian field — the regime these were invented for, where they deliver orders of magnitude rather than 1.3x. Decisively: **Fourier acceleration is exactly the mode-dependent metric the learned mass matrix was groping toward, but its form is known analytically from the kernel spectrum, needs no training, and cannot be mis-learned.**
**Prior-art status:** principled variant of the closed learned-mass-matrix result (~1.3x). What differs: the correct metric is diagonal in the *spatial eigenbasis*, not the coordinate basis, and is available in closed form. Distinct from C4, which accelerates *drawing* a field rather than *decorrelating* one.
**Risks:** irregular sites break the FFT basis, forcing a graph-Laplacian or kernel eigenbasis at one-time O(n³) cost; **more fundamentally, if Eta's full conditional is already an exact independent Gaussian draw there is no within-Eta autocorrelation to accelerate** and the slow mixing lives entirely in the Eta–Lambda–alpha coupling, which neither technique touches.
**Cheap test:** from stored chains, project Eta onto leading and trailing spatial eigenmodes of K(alpha) and compute integrated autocorrelation per mode. Slow modes dominating → real headroom. Flat spectrum → not critical slowing down, inapplicable.

**C6. Folded fundamental-domain quotient map**
**Target:** the GL(nf) orbit, addressed structurally rather than kinetically.
**Mechanism:** sample directly on a fundamental domain via a fold/unfold map (following recent folded-transport MCMC work), with a network approximating the otherwise-expensive canonical projection, its Jacobian or an explicit group-element correction folded into the acceptance step — so the chain never revisits group-equivalent points, instead of hopping between them.
**Why HMSC:** collapses the redundant orbit permanently rather than proposing moves along it; in principle stacks with Lie-Jump rather than replacing it.
**Prior-art status:** genuinely untried mechanism — the state-space representation changes, rather than a move being added on top of an unchanged space. **Largely subsumed by C1, which gets the same effect in closed form for free; prefer C1 unless C1's arithmetic test fails.**
**Risks:** fundamental-domain walls can create new multimodality and poor mixing at the boundary — a classic quotient-space failure; an approximate fold is not merely inefficient, it can break detailed balance.
**Cheap test:** on a saved low-nf posterior sample set, check whether a cheap closed-form canonical ordering/sign convention already captures most of the folding benefit. If not, a learned fold will not either — nearly free pre-check.

---

### D. Deterministic approximate inference — the missing tradition

*Every scout reached for a learned approximation; none reached for an analytic, moment-matched one.*

**D1. Expectation Propagation on the Z layer as calibrated preconditioner and delayed-acceptance first stage**
**Target:** the Albert–Chib Z augmentation jointly with the latent Gaussian field (Beta, Eta) — where all the model's non-Gaussianity lives.
**Mechanism:** EP produces site-wise Gaussian approximations to each truncated-normal term by moment matching, yielding a fully Gaussian surrogate for the (Z, Eta, Beta) layer with analytic means and covariances. Run EP once per dataset or on a slow outer schedule, and use its moments three ways, all of which keep the target exact: as a preconditioner/mass matrix, as a block proposal under an exact MH ratio, and as the cheap first stage of a Christen–Fox screen.
**Why HMSC:** EP is the empirically established gold standard for **GP-probit posteriors specifically** — the exact class of HMSC's spatial Z layer — and its documented strength is *calibration*, precisely the failure mode ("posteriors too narrow") that killed v1–v3 and that one scout proposed fixing with a learned BNRE regularizer instead of with a method that has it by construction. Gaussianizing the Z layer is the highest-leverage approximation available because everything else is already conjugate-Gaussian.
**Prior-art status:** genuinely untried — EP, Laplace and INLA appear nowhere in 25+ attempts or 84 ideas. Distinct *in kind* from the closed learned-independence-MH failure: that proposal was fitted from samples by a network with no calibration guarantee; EP's approximation is analytic and moment-matched, and its covariance is a defensible preconditioner even where it is a poor proposal.
**Risks:** EP convergence is not guaranteed and can oscillate for some site distributions, and nobody has run it on a multi-species multi-level spatial model this size; used naively as an independence proposal on the full 520-dim block it will very likely reproduce the measured 0% acceptance — **so the preconditioner and delayed-acceptance uses must be the primary claims, not the proposal use.**
**Cheap test:** on an already-fitted dataset, run EP to convergence on the Z layer with Lambda, Eta, alpha frozen at posterior means; compare per-site marginal means and variances against the empirical Z marginals from the finished chain. Non-convergence or badly mismatched variances kills it immediately.

**D2. INLA-style deterministic grid integration over the hyperparameter block**
**Target:** alpha (spatial range index per factor), rho (phylogenetic signal), sigma — the handful of parameters whose slow autocorrelation drags the whole chain.
**Mechanism:** conditional on Lambda, HMSC is a latent Gaussian model, INLA's exact domain. Marginalize the latent field analytically (exact under the probit-Z representation — depends on C1) and replace MCMC over hyperparameters with deterministic grid or central-composite-design integration. Inside the production sampler this becomes an exact independence proposal over a weighted hyperparameter grid, weights from the marginal likelihood rather than from sampling.
**Why HMSC:** in latent Gaussian models the hyperparameters are the classic slow-mixing block precisely because they rescale the whole latent field, and HMSC **already discretizes alpha onto a grid with precomputed eigendecompositions** — most of the machinery INLA needs is built and paid for.
**Prior-art status:** genuinely untried; distinct from the closed whitened-AlphaInd move and from I7, which keep alpha in the MCMC state and change how it is proposed or scored. This removes alpha from the state altogether.
**Risks:** strictly downstream of C1 — if the latent field cannot be marginalized affordably, there is nothing to integrate, so the two stand or fall together; Lambda is high-dimensional and cannot be handled this way, so the hybrid boundary needs care; grid integration scales badly if many alphas are independently indexed.
**Cheap test:** count the true hyperparameter dimensionality in production configs. Per-factor alphas making it 10+ dimensional → infeasible, drop before any derivation.

---

### E. Exact estimator-level and budget-level changes

**E1. Unbiased MCMC via couplings of the existing Gibbs kernel**
**Target:** the whole chain, as an estimator-construction change; the kernel's math is untouched.
**Mechanism:** run two copies of the unmodified production kernel under a coupling — common random numbers for conjugate Gaussian and gamma draws, maximal coupling for the truncated-normal Z block, shared uniforms for Lie-Jump and Intercept-Sweep MH decisions — until they meet, then form the Jacob–O'Leary–Atchadé unbiased estimator from the telescoping bias-correction term. Thousands of short coupled pairs run embarrassingly in parallel, each exactly unbiased, with **no burn-in to discard and no convergence judgment to make.**
**Why HMSC:** the project's real resource is wide parallelism (LUMI, 256 CPUs/node, ~64k core-hours), not a faster single chain, and couplings are the only rigorous mechanism converting parallel hardware directly into statistical efficiency for a fixed kernel. Every HMSC block is a conjugate draw — the easy case for CRN coupling. Separately, **the meeting-time distribution is a sharp scalar mixing summary that would make every future escalation test cheaper and more decisive than ESS/sec on tau[1].**
**Prior-art status:** genuinely untried, and structurally distinct from G1/G2 — no temperature ladder and, critically, **no importance weights**, so it does not inherit the curse-of-dimensionality weight collapse confirmed twice in this project. The purest instance of the winning pattern: exact, zero-bias, on the unmodified sampler.
**Risks:** meeting times for a 520-dim near-degenerate block could exceed the cost of a full conventional chain — the method's known high-dimensional failure mode; maximally coupling the ny × ns truncated-normal Z block is nontrivial; the Lie-Jump and Intercept-Sweep MH steps must be coupled consistently or the chains never meet.
**Cheap test:** post-processing — take two finished chains on the same dataset from overdispersed inits and measure how fast a crude distance between their GL(nf)-invariant summaries contracts. A plateau well above zero means coupled chains would never meet.

**E2. Rao-Blackwellized estimator of Ω from the conjugate Lambda conditional**
**Target:** the Monte Carlo error of Ω = Lambda'Lambda — the actual scientific output.
**Mechanism:** instead of averaging Lambda_t'Lambda_t over draws, use the analytically known conjugate Gaussian conditional at each sweep to form E[Lambda'Lambda | Eta_t, Z_t, priors] = M_t'M_t + trace-of-covariance terms, and average that.
**Why HMSC:** exact, closed-form, layered on the unmodified sampler — **the precise shared signature of all three validated positives** — and it improves the gate's numerator (MCSE of Ω per second) directly rather than through a scalar proxy. Liu–Wong–Kong guarantees variance cannot increase. The conditional's mean and covariance are already computed inside `updateBetaLambda` every sweep and then discarded.
**Prior-art status:** must be distinguished from the closed Neural ZV / Stein control-functional result (~1.0x): that applied a *learned* post-hoc control function with no guarantee. This uses the *analytically known* conditional and carries a variance-non-increase theorem. **If the earlier ZV work already Rao-Blackwellized Ω analytically, this is a restatement and should be dropped — that provenance check comes first.**
**Risks:** the conditional mean of Lambda depends on Eta, the slowly-mixing object, so residual variance may be dominated by the same slow component and the realized gain could be ~1.0x — the same disappointment by a different route; per-sweep second moments add cost that must be smaller than the variance saved.
**Cheap test:** entirely post-processing — recompute Ω's MCSE from stored chains using the conditional-expectation estimator versus the plain sample average. The ratio is the complete answer.

**E3. Amortizing the refit across cross-validation folds, not across datasets**
**Target:** the 5–10x multiplier that k-fold CV, leave-one-site-out validation and variable-importance analyses impose on a complete analysis.
**Mechanism:** fit the full-data chain once; obtain each fold's posterior without refitting — first classical Pareto-smoothed importance-sampling LOO, and where Pareto-k flags failure, a small surrogate trained on the full-data draws predicting the *shift* in posterior summaries from removing a fold, validated against a few genuine refits.
**Why HMSC:** the gate has only ever been applied to a single chain, yet a publishable analysis costs 5–10 chains' worth of compute. **A 5x on that multiplier is larger than any validated positive delivered on the single-chain metric.** Critically this is the *non-amortized, single-dataset* regime — exactly where this project's own evidence says neural fitting works (0.996) rather than where it plateaued (0.35).
**Prior-art status:** genuinely untried axis; the nearest scout idea (K2) concerns a growing dataset over time and still amortizes across datasets.
**Risks:** PSIS-LOO may solve most of this with no neural component, making the useful deliverable non-neural and possibly off-brief; fold-to-fold shifts are dominated by rare-species and spatial-extrapolation folds, precisely where any surrogate is least reliable and where Pareto-k will flag failure anyway; does nothing for the sampler.
**Cheap test:** refit one CV fold conventionally and measure how far its posterior summaries move relative to full-data MCSE.

**E4. Multilevel Monte Carlo telescoping over spatial resolution for posterior-predictive outputs**
**Target:** posterior-predictive quantities (prediction maps, variance partitioning) computed from a fitted chain — the output stage, not the kernel.
**Mechanism:** standard MLMC telescoping across a hierarchy of spatial resolutions — many cheap coarse-grid predictive evaluations, few full-resolution ones, combined so the final output is unbiased at a fraction of the cost.
**Why HMSC:** sidesteps the sampler entirely and therefore cannot be killed by the mixing bottleneck; large-scale prediction/mapping is often the heaviest downstream cost and is naturally hierarchical in resolution.
**Prior-art status:** genuinely untried; categorically different from every sampler-focused entry.
**Risks:** does nothing for fitting cost; requires coarse surfaces to be both meaningfully cheaper and well-correlated with fine ones.
**Cheap test:** determine whether actual use cases spend meaningful wall-clock on large-scale prediction after fitting. Negligible → deprioritize regardless of soundness.

---

### F. New exact closed-form moves on targets nobody has attacked

**F1. Cross-level confounding sweep for multi-level random effects (nr > 1)**
**Target:** the exchangeable component shared between two or more random-effect levels (sample vs. plot vs. spatial Eta).
**Mechanism:** `updateEta.py` updates each level by subtracting the other levels' predictors, so when two levels' design columns in Pi are nested or partially aliased, their Eta@Lambda contributions are partially exchangeable — mass can shift from one level to the other with no likelihood change. Derive the exact closed-form sweep moving that shared component jointly across levels, exactly as Intercept-Sweep moves it between Beta's intercept and the spatial Eta.
**Why HMSC:** **Intercept-Sweep — the third validated positive, live in production — is precisely this mechanism applied to one pair, where the degenerate subspace is a single direction.** A nested plot-within-region design makes the aliasing between two random levels *many*-dimensional. This is the single most direct extrapolation available from a win the project already holds.
**Prior-art status:** genuinely untried; the one target simultaneously a generalization of a validated positive and absent from the ~15 closed move proposals, all of which concerned a single random level. Not a restatement: the degenerate direction is a whole subspace determined by Pi's nesting, and the move must be derived jointly with the correct Jacobian.
**Risks:** depends entirely on real deployments using nr > 1 with nested designs; and it sits squarely in the category whose gains have evaporated at escalation roughly fifteen times, so it **must be tested with the real spatial level present and dominant from the first measurement**, never in isolation.
**Cheap test:** audit production and benchmark configs for how many use nr > 1 and whether the levels are nested or crossed. Crossed → little aliasing, dead at zero cost. Commonly nested → the highest-prior idea in the catalog.

**F2. Genomics-style canonical transformation for the Gamma/V trait hierarchy**
**Target:** the trait-level hierarchical regression (Gamma/V) — a block absent from the ~15 closed move attempts.
**Mechanism:** borrow the multi-trait mixed-model canonical transformation — simultaneously diagonalizing genetic and residual trait covariance to decouple correlated traits into independent scalar mixed models with exact closed-form updates — and apply the same exact linear algebra to HMSC's trait-level residual covariance, optionally with a small CMA-ES-style policy deciding when to apply the decoupled move (mirroring the validated Lie-Jump pattern).
**Why HMSC:** the block appears genuinely untried, and the genomics trick is decades-proven exact linear algebra for exactly this "multiple correlated outputs sharing a mixed-model structure" shape.
**Prior-art status:** genuinely untried block, reusing the project's only validated meta-pattern.
**Risks:** the dominant failure signature applies directly — an isolated-block win here could evaporate once the spatial block is present. Pre-register against the full model from the start.
**Cheap test:** check existing diagnostics for whether Gamma/V's own mixing is observably slow at all. Already fast relative to Eta/Lambda → no bottleneck, stop.

**F3. Joint Z–Eta move (analytic first; flow-proposed only if no analytic form exists)**
**Target:** the Albert–Chib Z block reparameterized *jointly* with the spatial Eta it correlates with.
**Mechanism:** propose a joint update to (Z, Eta) conditioned on Lambda, Beta, covariates — exploiting the same class of exact spatial-confounding degeneracy Intercept-Sweep exploits between the intercept and Eta, but for the full Z layer. Exact MH correction against the true joint probit+spatial conditional.
**Why HMSC:** Intercept-Sweep demonstrates that the spatial Eta has exact exploitable degeneracies with *other* parts of the model; Z sits in the same likelihood pathway and plausibly shares an analogous (more complex) confounding structure.
**Prior-art status:** **variant of a closed result, conditional on a provenance check.** Probit Z-augmentation moves are among the ~15 closed negatives. The claimed new angle is *joint* scope with Eta — mirroring exactly why Intercept-Sweep succeeded where a Beta-only or Eta-only move would not. **If the earlier attempt was already Z–Eta joint, this is void.**
**Risks:** truncated-normal Z makes exact Jacobian correction materially harder; the learned-flow version inherits every risk of H-category entries and should be the fallback, not the first attempt.
**Cheap test:** re-read the closed Z-augmentation writeup to establish whether its move was Z-only or already joint. If Z-only, measure empirical Z/Eta posterior correlation in existing saved chains before anything else.

---

### G. Population, tempering, non-reversible and divide-and-conquer samplers

**G1. Parallel tempering family (replica exchange → neural-transport swaps → non-reversible infinite-swap)**
*Merged from three scout proposals.*
**Target:** Eta/Lambda mixing and the MGP shrinkage ladder.
**Mechanism:** (a) *Base:* K replicas at a ladder of temperatures applied to the **shrinkage strength itself** rather than the likelihood generically, each running the unmodified Gibbs sampler, with exact MH swaps. (b) *Neural-augmented:* a lightweight flow — or just a learned affine/rotation correction on top of the **known GL(nf) group action** — maps a hotter replica's sample onto the cold replica's typical rotational sheet before the swap, accepted with the exact MH ratio including the Jacobian, so a bad flow only lowers acceptance. (c) *Modern:* non-reversible directional index process with an adaptively learned round-trip-optimal schedule; the schedule lives strictly outside the target density and cannot bias anything.
**Why HMSC:** strong shrinkage is known from the Lie-Jump work to create deep narrow rotationally-degenerate modes; tempering the shrinkage directly targets the believed mechanism. The flow-assisted variant only needs a *residual* correction on top of a group action Lie-Jump has already identified — a far narrower learning target than generating a posterior.
**Prior-art status:** genuinely untried — no tempering of any kind in 25+ attempts. Variant (b) generalizes the validated CMA-ES-on-Lie-Jump pattern to a new sampler family.
**Risks:** cost multiplies by K, so gains must beat the multiplier; swap acceptance between high-dimensional correlated states can collapse for the same reason independence-MH got 0%; tempering shrinkage may fight the model's own Delta/tau adaptation (two temperature-like controls on one object).
**Cheap test:** from existing posterior samples at different (real or re-weighted) shrinkage strengths, estimate the overlap/swap-acceptance a 2-replica exchange would see. Separately, check whether a *cheap fixed* Lie-group alignment alone recovers most of the available gain before training any flow.

**G2. SMC family (annealed SMC for burn-in → neural-twisted SMC → non-amortized CRAFT/AFT)**
*Merged from three scout proposals across two domains.*
**Target:** burn-in, and then the Eta/Lambda block itself.
**Mechanism:** (a) replace long burn-in with a particle population carried through annealed distributions from prior to posterior, using the **unmodified Gibbs sweep as the rejuvenation kernel**; (b) add a learned twist function approximating the optimal look-ahead potential, with weights still computed exactly against the untwisted target; (c) CRAFT/AFT — train a sequence of flows for *this dataset's* actual posterior inside the SMC/annealed-importance scheme with resampling, which is the natural way to wrap the project's one encouraging generative number (0.996 non-amortized) in an exactness mechanism.
**Why HMSC:** the learned component only has to bridge one small annealing step rather than the whole prior-to-posterior gap in one shot — categorically easier than the context-free independence proposal that got 0%.
**Prior-art status:** genuinely untried as a top-level strategy; variant (c) is a genuine variant of the closed diffusion/SBI result, differing by the SMC resampling/importance correction around the flow.
**Risks:** **this family's kill-risk is already demonstrated in this project.** ILRE-v2 showed importance-weight efficiency collapsing ~500x below bar at ~70 dimensions regardless of proposal quality. Eta/Lambda is 520-dim. ESS degeneracy between annealing steps is not hypothetical here.
**Cheap test:** estimate expected ESS decay per annealing step from already-collected posterior samples, with no new sampling; and run any CRAFT pilot at ~70 dimensions first, matching the scale where collapse was already measured, to see the trend before committing.

**G3. Piecewise-deterministic non-reversible sampler (Zig-Zag / Bouncy Particle) with exact subsampling**
**Target:** the continuous blocks, primarily Eta and Lambda — as a replacement for the failed HMC path, not the Gibbs path.
**Mechanism:** PDMPs move along deterministic straight-line trajectories punctuated by gradient-dependent direction-change events. Exactly invariant, **rejection-free**, non-reversible — so they escape the diffusive square-root scaling reversible samplers suffer — and they admit **exact data subsampling** with no bias at all, given a computable upper bound on the event rate.
**Why HMSC:** the closed exact-gradient HMC attempt already proved the gradients are correct (0.9999 correlation) and that the shortfall is purely efficiency (193x). PDMPs attack exactly what HMC wastes: rejection, and reversible diffusive exploration. The exact-subsampling property is also the only rigorous route to sublinear-in-ny·ns per-sweep cost, which I9 pursues through a much shakier construction. Reuses already-built, already-validated gradient machinery, so implementation cost is low.
**Prior-art status:** genuinely untried — no continuous-time or non-reversible sampler in 25+ attempts; only G1(c) touches non-reversibility, by a different mechanism.
**Risks:** requires computable event-rate upper bounds for Poisson thinning — the Eta conditional is Gaussian given Z so it admits an affine bound, but **the MGP shrinkage ladder's heavy-tailed conditionals may admit only very loose bounds**, throwing away the entire advantage on the block that matters; event-driven irregular time-stepping is an awkward fit inside a graph-mode fixed-sweep loop.
**Cheap test:** derive on paper whether each block's log-gradient admits a usable global affine upper bound. No tractable bound for the shrinkage ladder → PDMP applies only to non-bottleneck blocks, drop.

**G4. Consensus Monte Carlo over species blocks (with optional learned partition and exact reconciliation)**
*Merged from two scout proposals.*
**Target:** the whole model, partitioned along species (or sites).
**Mechanism:** partition species into shards; run independent unmodified Gibbs chains per shard conditional on shared globals; merge shard draws via consensus/Weierstrass combination. Optional additions: a lightweight embedding/clustering over traits, phylogeny or an early association estimate to choose a partition minimizing cross-shard dependence, plus a small number of **exact full-joint Gibbs sweeps as a reconciliation pass** so the classical sampler is the final arbiter.
**Why HMSC:** the likelihood already factorizes across species given Eta/Lambda/Beta, so a species shard respects the model's real conditional-independence graph rather than assuming i.i.d. rows.
**Prior-art status:** genuinely untried — no divide-and-conquer of any kind among 25+ attempts.
**Risks:** consensus merging is only asymptotically exact under near-Gaussian sub-posteriors, and the Eta/Lambda posterior is explicitly non-Gaussian and rotationally degenerate — the very thing Lie-Jump targets — so naive merging risks bias exactly where the model is hardest; shared globals are not independent across shards; shared dominant factors touch every species by construction of the MGP ladder, so there may be no good partition to learn and the reconciliation pass could end up doing all the work.
**Cheap test:** from existing posterior draws of Lambda, check how much loading pattern is shared across all species on the dominant factors, and whether species separate at all in a correlation-based embedding. No clean clusters → near-immediate kill.

**G5. Site-minibatched SGHMC for Beta/Gamma (with optional neural control variate)**
*Merged from two scout proposals.*
**Target:** the trait hierarchy (Gamma/V) and fixed effects Beta — explicitly not Eta/Lambda.
**Mechanism:** replace full-data gradients with minibatch-of-sites gradients plus calibrated injected noise and a decreasing step size, optionally with a neural control variate on the minibatch gradient noise plus periodic full-gradient synchronization.
**Why HMSC:** the regime SG-MCMC was built for, if the project ever becomes site-count-bound rather than mixing-bound. The control-variate variant is mechanistically distinct from the closed ZV/Stein null result: that reduced variance of an essentially noise-free exact Gibbs kernel — **there was no real variance to reduce** — whereas here the target is genuine Monte Carlo noise in a stochastic-gradient estimator.
**Prior-art status:** genuinely untried; the control-variate half is explicitly adjacent to a closed result but on a non-degenerate target.
**Risks:** **breaks the exactness guarantee all three validated winners share** (SGLD is exact only as step size → 0) while targeting a block the standing lesson says is not the bottleneck. Low prior.
**Cheap test:** A3's profile. A small Beta/Gamma wall-clock fraction is a near-immediate kill.

---

### H. Learned transport and proposals with exact MH correction

*The category closest in spirit to the project's wins — a learned component whose error can only cost acceptance rate, never correctness. It is also the category most likely to reproduce the measured 0% acceptance at 520 dimensions, so entries are ordered roughly by how narrow their learning target is.*

**H1. Joint (tau, Delta, Lambda, Eta) NeuTra flow — the whole coupled bottleneck**
**Target:** the full coupled block, trained and run as one unit rather than separately.
**Mechanism:** train a flow (C-NAF / i-ResNet / ResFlow, which 2025 empirical NeuTra work found most numerically stable) mapping the joint funnel-plus-rotation geometry to an approximately isotropic latent space; run HMC/NUTS there and map back with the exact Metropolis correction including the flow's Jacobian.
**Why HMSC:** the documented bottleneck is not any single block but the joint geometry where the shrinkage funnel couples to Lambda's scale and Eta's spatial effect — the multi-block coupling that every isolated exact move failed to handle.
**Prior-art status:** variant of two closed results (exact-gradient HMC, learned mass matrix) — the new content is *scope*, reparameterizing the full coupled bottleneck rather than any sub-block.
**Risks:** the 2025 empirical NeuTra survey found plain NeuTra-HMC essentially never beats well-tuned HMC even on funnels, so the likely outcome is reproducing the 193x/1.3x results at larger scale; flow training may be intractable at the true joint dimensionality; an unconstrained flow can overfit arbitrary rotations of the training chain, giving an illusory warmup fit.
**Cheap test:** fit a small flow offline to an existing short real-model trace's joint block and check whether the warped block's empirical covariance is near-isotropic and its funnel condition number reduced — before any live chain.

**H2. L2HMC-style learned non-volume-preserving leapfrog**
**Target:** the Eta/Lambda joint block on the exact-gradient HMC path.
**Mechanism:** replace mass-matrix-only preconditioning with a learned integrator carrying real-NVP-style state-dependent scale/translate sub-updates, trained to maximize expected squared jumped distance. MH correction stays exact.
**Why HMSC:** both prior HMC attempts used strictly linear/quasi-linear preconditioners; L2HMC's nonlinear state-dependent transforms target exactly that residual geometry and have shown very large ESS gains on other hard targets.
**Prior-art status:** genuine variant of two closed results — linear preconditioning replaced by a richer nonlinear integrator.
**Risks:** L2HMC is known to be hard to train past a few hundred dimensions without mode-dropping, and Eta/Lambda is ~520-dim — the scale at which independence-MH already saw 0%; training cost could dominate sampling savings.
**Cheap test:** fit a reduced-dimension kernel (smaller nf / fewer sites) and check whether the ESS/sec gain trend grows or saturates as dimension scales toward 520.

**H3. Learned position-dependent Riemannian metric (Fisher-divergence trained)**
*Merged from two scout proposals across two domains.*
**Target:** the metric/mass matrix for gradient-based moves on Eta/Lambda.
**Mechanism:** a network outputs a **position-dependent** metric trained by minimizing Fisher divergence between induced Riemannian-HMC dynamics and the true geometry, optionally amortizing the expensive analytic metric's O(d³) cost into a forward pass. Metropolis correction unchanged.
**Why HMSC:** Eta/Lambda's conditional geometry changes qualitatively with tau/Delta — tight under strong shrinkage, loose under weak — which a single global matrix cannot represent by construction.
**Prior-art status:** **variant of a closed result, conditional on provenance.** The closed learned-mass-matrix attempt reached ~1.3x. The claimed difference is genuine position-dependence and curvature-awareness across the ladder. **If that attempt's learned matrix was already effectively position- or per-factor-dependent, this collapses to a restatement and should be dropped.**
**Risks:** even an ideal metric rides on machinery already 193x short — unless the shortfall was specifically curvature-mismatch rather than per-step cost, no metric closes it; Riemannian HMC roughly doubles per-step compute, which can worsen wall-clock even as mixing improves. **C5 obtains the mode-dependent metric analytically with no training and should be tried first.**
**Cheap test:** re-read the exact-gradient-HMC experiment's diagnostics to determine whether the 193x shortfall was dominated by conditioning (a metric can fix) or by per-step/dimensionality overhead (no metric can fix). One diagnostic re-read settles it.

**H4. Analytic Fisher-metric Riemannian manifold HMC** *(non-neural sibling of H3)*
**Target:** Eta/Lambda.
**Mechanism:** use the exact analytically derived local Fisher-information metric of the likelihood plus MGP prior as a position-dependent mass matrix, with generalized-leapfrog integration.
**Why HMSC:** the textbook closed-form answer to exactly the shrinkage-induced varying-curvature pathology; the project has tried a flat metric and a learned static correction but never this.
**Prior-art status:** genuine variant, not a restatement.
**Risks:** O(d³) per-step metric inversion at d≈520 likely reintroduces a cost blowup at least as severe as the measured 193x gap; implicit fixed-point iterations may not converge reliably in graph mode.
**Cheap test:** pure arithmetic — estimate per-step factorization cost at real dimensionality from the analytic metric's form and compare directly against the known 193x gap. Kill-check before any implementation.

**H5. Correct-group symmetry transport for the residual Lambda degeneracy**
*Merged from two scout proposals across two domains — one proposing to learn the group empirically, one to assume the larger O(nf).*
**Target:** the residual rotational/sign degeneracy beyond what Lie-Jump's GL(nf) family already exploits.
**Mechanism:** either (a) train an equivariant or coset-respecting network on posterior samples to **discover** the empirical residual-degeneracy manifold, feeding a learned direction into the existing exact Lie-Jump machinery so the state update remains the same provably volume-preserving group action; or (b) build a flow equivariant to the full continuous **O(nf)** acting on factor columns (Stiefel-manifold or orthogonal-equivariant invertible layers).
**Why HMSC:** SEC-FM's falsification is hard quantitative evidence that the real residual degeneracy is **larger** than the assumed Z₂^nf — so the group is an empirical unknown worth estimating rather than positing, and Lie-Jump already proved that exploiting any correctly-identified piece yields 2.5–3.8x.
**Prior-art status:** explicit corrected-premise variant of a falsified result, plus an extension of a validated positive. **The specific change — the larger/empirically-estimated group instead of Z₂^nf — is the whole content; without it this is the falsified idea again.**
**Risks:** the empirical degeneracy may have no closed-form volume-preserving representation at all — if it is data/model-dependent rather than a true group action in the likelihood, there is no safe exact move to learn, only a locally-flat direction that is not globally structure-preserving; fully O(nf)-equivariant invertible layers are architecturally immature; the true symmetry may be some intermediate or dataset-dependent subgroup, making the new premise wrong in a new way. **C1 dissolves this problem entirely and should be checked first.**
**Cheap test:** re-analyze the existing SEC-FM falsification data — estimate whether the residual degeneracy has any consistent low-dimensional structure at all, and whether O(nf) actually fits, before investing in architecture.

**H6. Neural state-conditioned move-selection policy for Lie-Jump**
**Target:** which exact GL(nf) element/scale/rotation to propose; exactness untouched.
**Mechanism:** replace the validated CMA-ES policy with a small state-conditioned network taking current Eta/Lambda/tau summaries and emitting Lie-Jump move parameters, trained via a differentiable ESJD-style surrogate, every output still passing through the same exact MH-corrected machinery in production.
**Why HMSC:** the second validated positive already shows a learned policy here helps but was limited by CMA-ES's derivative-free optimization of a comparatively low-dimensional vector; a neural policy conditions on the full state and trains by gradient — a strictly richer function class for a mechanism already proven to work.
**Prior-art status:** direct extension of a validated positive; the new content is training method and conditioning richness.
**Risks:** the CMA-ES result was narrow (tau[1] only), and a richer policy may overfit a training chain's trajectory and fail across seeds/datasets. A negative here is clean and low-drama since correctness is unaffected.
**Cheap test:** offline on the existing CMA-ES training trajectories — does a supervised fit of a neural policy to the same objective reach lower loss / higher ESJD than the CMA-ES solution? No new chains needed.

**H7. Non-amortized consistency/diffusion distillation as an MH-corrected jump proposal**
**Target:** Eta/Lambda — the actual bottleneck.
**Mechanism:** distill a consistency model on the realized samples of an already-completed chain **for one specific dataset** (per-dataset, not cross-dataset), then use its 2–4 step draws as a large correlated-jump independence or delayed-rejection proposal inside the existing exact kernel, with the full MH ratio computed exactly.
**Why HMSC:** the project already measured that a non-amortized diffusion model fit to one fixed target reaches 0.996 correlation — **the one regime in the whole generative line that worked.** Consistency models exist precisely to make such a fit fast enough to be usable as a proposal rather than only as a correlation statistic.
**Prior-art status:** builds on the positive half of a closed mixed result. The genuinely new, apparently never-asked question: **was that 0.996 fit ever tested as an actual MH proposal, or only scored by marginal correlation?**
**Risks:** high marginal correlation does not imply non-trivial acceptance in 520 dimensions — the same curse of dimensionality that killed independence-MH applies regardless of pointwise fidelity; per-dataset retraining must cost far less than the mixing time it buys.
**Cheap test:** check the artifacts from the non-amortized diffusion-SBI experiment — was an MH acceptance rate ever computed with those draws as a proposal? If it exists and is near zero, this is closed before it starts. If it was never computed, that is the natural next measurement and costs nothing new.

**H8. Sequential / balanced SBI proposal for Eta/Lambda**
**Target:** Eta/Lambda.
**Mechanism:** SNPE/SNRE with a balancing regularizer, adaptively narrowing the proposal over several pre-training rounds before it is ever used in a production MH step.
**Why HMSC:** sequential SBI exists to fix the failure mode of a single-round proposal being too diffuse for non-trivial acceptance, and the closed attempt appears to have been single-shot.
**Prior-art status:** variant of the closed 0%-acceptance result; new content is the adaptive refinement loop plus balancing. **If refinement is added but evaluation stays single-shot, it collapses to a restatement.**
**Risks:** **high prior of reproducing 0%.** SEC-FM already showed residual rotational degeneracy larger than theorized, and in a 520-dim near-degenerate block it is plausible no unimodal or low-round multimodal proposal can achieve useful overlap, regardless of round count; rounds are themselves expensive. **Deprioritized in the shortlist below.**
**Cheap test:** before any training, estimate from the SEC-FM degeneracy measurement the acceptance ceiling a narrowed single-round proposal could reach. Near-total overlap failure implied by the degeneracy alone → do not proceed.

**H9. Flow-matching independence proposal for the Beta/Gamma/V global block**
**Target:** the non-spatial, exchangeable global block — explicitly not Eta/Lambda.
**Mechanism:** a flow-matching model (continuous vector-field regression, not a VAE/ELBO density head) amortized across many simulated small JSDM datasets, producing near-exact conditional draws of Beta/Gamma/V given current Eta/Lambda and sufficient statistics, used strictly as an independence proposal under the full exact acceptance ratio.
**Why HMSC:** unlike Eta/Lambda, this sub-block is genuinely exchangeable, low-dimensional and not tied to one spatial geometry — the regime where flow matching's vector-field parametrization should get far closer to the true conditional than a VAE encoder.
**Prior-art status:** variant of the closed independence-MH result, changing both target block and architecture. On Eta/Lambda with no other change it would be a restatement.
**Risks:** Beta/Gamma/V is very likely already cheap and well-mixing under closed-form conjugate updates, so a perfect proposal here may move aggregate ESS/sec by an unmeasurable amount — the dominant failure signature.
**Cheap test:** A3's profile. Already-good mixing and a small wall-clock share → dead on arrival, no training.

**H10. Cross-chain in-context sequence extrapolation as a jump proposal**
**Target:** mixing on any block, tested first on Eta/Lambda.
**Mechanism:** treat the trajectory of sufficient statistics across sweeps as a token sequence; train a small transformer to predict plausible states several sweeps ahead from a short window of the running chain; use the prediction only as an MH-corrected jump.
**Why HMSC:** chains have strong serial structure — the shrinkage ladder and spatial factors drift slowly and autocorrelate heavily — the regime where sequence extrapolation has shown gains over plain continuation.
**Prior-art status:** genuinely untried — distinct from both the closed independence-MH proposals (not history-conditioned) and the CMA-ES policy (re-weights among existing moves).
**Risks:** extrapolation error likely compounds in 520 dimensions exactly as before, giving near-zero acceptance for anything but tiny jumps; Lambda's degeneracy means naive prediction chases a moving target unless done in a Lie-Jump-aligned invariant basis first.
**Cheap test:** on already-logged chain segments, check whether a simple AR/linear extrapolator of a low-dimensional summary beats "repeat the last sample" on a held-out future sweep. No signal at that level → very unlikely to clear the MH bar.

**H11. Ensemble basin-hopping jump targets**
**Target:** Eta/Lambda's mode structure, not the within-mode posterior.
**Mechanism:** fit several independent fast point estimates (MAP or short VI) from different seeds; use their diversity not as a posterior but as a set of candidate basins for an exact MH "basin jump" to an aligned version of another member's mode.
**Why HMSC:** deep ensembles surface genuinely distinct modes rather than one smoothed average — the complementary failure mode to the closed point-regression and generative attempts, which produced one overly narrow answer.
**Prior-art status:** genuinely untried as a *proposal* mechanism; members are never trusted as answers. Distinct from Lie-Jump by targeting jumps *between* modes rather than moves *within* one orbit.
**Risks:** if the only multimodality is the already-handled GL(nf) orbit, members land on Lie-Jump-reachable points and add nothing; and jumps across genuinely different modes may have essentially zero acceptance.
**Cheap test:** run a handful of cheap VI/MAP fits, align via the known GL(nf) action, and check whether residual differences exceed what the orbit already explains.

**H12. Encoder-estimated covariance-only preconditioner (GLLVM / PLN)**
**Target:** Eta/Lambda geometry.
**Mechanism:** train a GLLVM- or Poisson-lognormal-style variational encoder once per dataset and extract **only its posterior covariance** — never its mean, never a sampled state — to build a preconditioner/mass matrix for the existing exact updates.
**Why HMSC:** the bottleneck is a correlated-geometry problem, and GLLVM/PLN encoders are built to estimate exactly this covariance for this model class, not an unrelated domain.
**Prior-art status:** deliberately narrowed variant of the closed independence-MH failure — that used the encoder's full distribution *as* the proposal; this reuses only its second moment to reshape an exact kernel. Explicitly a weaker, more defensible use of the same tool.
**Risks:** if the covariance is itself miscalibrated — as this project's own "too narrow" results suggest it will be — using it as a preconditioner could actively *hurt* by concentrating proposal mass in the wrong subspace; and D1's EP covariance is a better-grounded source for the same purpose.
**Cheap test:** compare the encoder covariance's leading eigenvectors against the known Lie-Jump invariant directions. Disagreement → do not trust it for anything.

**H13. Neural-ODE / Anderson-acceleration view of the burn-in trajectory**
**Target:** the burn-in trajectory only; never the stationary posterior.
**Mechanism:** treat successive sweeps' summary statistics as a discrete-time trajectory converging to a fixed point, fit a continuous-time neural ODE (or classical vector extrapolation / Anderson acceleration) to the early part, extrapolate, jump the chain's state there, and resume the exact unmodified sampler.
**Why HMSC:** burn-in in strongly-shrunk hierarchical models often shows smooth near-deterministic early drift — the regime where vector extrapolation works well on other fixed-point iterations (EM, power iteration).
**Prior-art status:** genuinely untried; distinct from H10 (pattern completion during sampling) and K1 (amortizes across datasets) — this is single-run numerical convergence acceleration.
**Risks:** MCMC trajectories are stochastic, not deterministic fixed-point iterations, so extrapolation can mistake transient fluctuation for systematic drift and land worse than letting burn-in run; the benefit caps at burn-in savings, possibly a small fraction of a long run.
**Cheap test:** inspect logged burn-in trajectories for a low-dimensional summary (tau[1]) — smooth monotone-ish drift toward the stationary range is the precondition; immediate noisy fluctuation means no leverage.

**H14. Amortized proposal for the discrete BetaSel block**
**Target:** the per-covariate selection indicators.
**Mechanism:** a lightweight amortized proposal network over the categorical indicators, conditioned on residuals and other blocks, used as a Metropolis-within-Gibbs proposal with the exact acceptance ratio — a learned proposal rather than the analytic marginalization already tried.
**Why HMSC:** learned independence-MH failed in the high-dimensional *continuous* block; discrete, low-dimensional categorical updates are the regime where amortized Gibbs proposals have shown non-trivial acceptance.
**Prior-art status:** variant of the closed Collapsed BetaSel result (analytic collapsing → learned proposal), with the first test designed to include the real spatial block from the start.
**Risks:** **BetaSel is precisely a block already shown not to be the bottleneck once spatial Eta/Lambda is present**, so the standing lesson predicts failure a priori regardless of proposal quality. **Deprioritized in the shortlist below.**
**Cheap test:** check whether any documented configuration in the project's history ever had BetaSel mixing as the *measured* bottleneck. If none exists, do not proceed.

---

### I. Learned surrogates that cut cost, not correctness

*These change what gets computed, never what is targeted. Every one of them is gated on A3.*

**I1. Neural delayed-acceptance pre-filter**
*Merged from two scout proposals across two domains.*
**Target:** per-iteration wall-clock of acceptance-ratio evaluation inside existing exact moves.
**Mechanism:** classical Christen–Fox delayed acceptance with the cheap stage supplied by a small learned surrogate predicting whether a proposal will be rejected. Anything not pre-rejected always goes to the full exact computation, so the first stage can only pre-reject, never substitute an accept.
**Why HMSC:** targets a dimension no prior attempt touched — raw per-iteration cost, independent of mixing. All three validated wins still pay the full exact likelihood every iteration.
**Prior-art status:** genuinely untried; distinct from the closed ZV/Stein result, which post-processed the output of an unchanged computation rather than skipping computations.
**Risks:** if the production likelihood is already cheap relative to graph dispatch and linear algebra, a surrogate adds overhead with no benefit; keeping the overall ratio exactly unbiased adds implementation surface.
**Cheap test:** A3's profile, specifically the likelihood-evaluation share of per-iteration wall-clock.

**I2. Multilevel / coarse-kernel delayed acceptance for the spatial Eta draw**
**Target:** the Eta | Lambda, AlphaInd conditional.
**Mechanism:** maintain a cheap coarse covariance model (reduced-resolution NNGP/Vecchia on coarsened knots, or the non-spatial iid limit) and the expensive exact kernel. Most sweeps use only the coarse kernel; periodically run the exact one with an MH correction so the stationary distribution is unchanged (Dodwell-style MLMCMC).
**Why HMSC:** the exact stage — Cholesky/eigendecomposition over all sites — is plausibly the single most expensive operation in a sweep, and that is where an exact-but-cheap first stage has most leverage.
**Prior-art status:** genuinely untried; all three validated positives and the closed HMC attempts targeted ESS-per-iteration while leaving exact-block cost untouched.
**Risks:** if coarse and exact posteriors differ much, the correction fires near-always and savings vanish; **converting a conjugate Gibbs step into an MH step can itself hurt ESS/iteration even while helping cost/iteration**, so the two levers must be measured jointly, never conflated.
**Cheap test:** A3's spatial-solve share, plus an estimate from existing posterior samples of how close a coarsened surrogate conditional already is to the exact one in KL or moment terms. Both must be favorable.

**I3. DeepRV-style pretrained GP-prior decoder**
*Merged from two scout proposals across two domains, citing the same 2025 result.*
**Target:** the numerical machinery of Eta's spatial conditional draw.
**Mechanism:** pretrain a decoder offline **on the GP prior alone** (not the posterior) mapping low-dimensional noise plus kernel hyperparameters to dense field values at O(N) instead of O(N²)–O(N³); splice it into the existing exact machinery only as a faster draw/evaluation path, with the surrounding sampler enforcing correctness via its conjugate update or MH step. Reported up to 25x MCMC acceleration with near-exact fidelity on real spatial benchmarks.
**Why HMSC:** site coordinates are **fixed for the life of a run**, so a decoder pretrained on those specific coordinates sidesteps the cross-dataset amortization failure that killed the diffusion/SBI line. This is "overfit to one spatial layout on purpose" — a far easier target.
**Prior-art status:** genuinely untried; distinct from the closed generative line, which amortized the *posterior* across datasets, and from exact-gradient HMC, which was a mixing failure not a cost one.
**Risks:** if the Eta conditional is already solved by a fast direct or spectral method, there is nothing to accelerate; per-dataset pretraining cost must be amortized over a long chain; DeepRV's published setting does not cover HMSC's AlphaInd range-prior kernel family, so retraining is required.
**Cheap test:** from A3, determine whether the production Eta conditional is solved iteratively (surrogate can help) or already by fast direct/spectral factorization (it cannot); check whether HMSC's site counts even reach the published O(N) vs O(N²) crossover.

**I4. Learned preconditioner for the Eta conditional's linear solve**
*Merged from two scout proposals across two domains.*
**Target:** the linear-algebra sub-step inside the exact Eta Gibbs conditional.
**Mechanism:** a GNN over the site-adjacency/mesh structure outputs an approximate sparse factorization of the precision matrix (neural-incomplete-factorization style), used purely as a conjugate-gradient preconditioner. CG converges to the exact answer regardless of preconditioner quality, so only speed changes.
**Why HMSC:** structurally the closest transfer of the project's own winning meta-pattern — exact computation, learned component only accelerates — to a different pipeline stage.
**Prior-art status:** genuinely untried; distinct from the closed learned-mass-matrix result, which targeted HMC trajectory shape rather than solve cost. **Weakest-link caveat: the ~1.3x precedent suggests preconditioning gains in this project have been modest.**
**Risks:** **pays off only if the Eta solve is CG/iterative-bound rather than direct Cholesky/FFT** — if direct, the idea does not even apply; adds a dataset-specific GNN to train and maintain for a constant-factor gain.
**Cheap test:** read `gibbs_sampler.py`'s Eta update and determine whether it uses iterative CG at all. Direct factorization → moot, stop.

**I5. Range-conditioned learned whitening map for the Eta conditional**
**Target:** the expensive AlphaInd-conditional whitening/Cholesky needed to draw Eta at a fixed alpha.
**Mechanism:** a network conditioned on current AlphaInd outputs an approximate whitening transform used purely as a **reparameterization/preconditioner** for the exact conditional draw — the exact covariance still enters the acceptance/correction; the network only supplies a numerically convenient change of variables.
**Why HMSC:** uniquely among the amortization ideas, this targets the identified dominant block's own geometry, whose expensive linear algebra varies continuously with alpha.
**Prior-art status:** genuinely untried; distinct from the closed whitened-AlphaInd move, which proposed a discrete jump *on* alpha rather than amortizing the draw *given* alpha.
**Risks:** no gain if the exact whitening is already cheap; **if the learned whitening ever replaces rather than preconditions the exact algebra, it silently reintroduces bias** — the design must keep the exact covariance in the correction.
**Cheap test:** A3's breakdown of spatial-covariance linear algebra as a fraction of the Eta update.

**I6. Warm-started / learned-preconditioned iterative solver for Beta and Gamma**
**Target:** the linear solve inside the Beta and Gamma Gaussian conditionals.
**Mechanism:** these conditionals' precision structure is fixed by the design matrices and drifts only slowly between sweeps, so the previous sweep's solution is a near-optimal warm start; use a CG/Lanczos sampler with a learned (or simply online-adapted) preconditioner so each draw converges in a few iterations instead of a full Cholesky.
**Why HMSC:** generic, well-understood numerical-linear-algebra, made "neural" only by learning the preconditioner online; targets a block prior attempts have not focused on.
**Prior-art status:** genuinely untried; distinct from the closed learned-mass-matrix result (HMC trajectory, different block).
**Risks:** if Beta/Gamma dimensionality is small relative to Eta/Lambda, the exact Cholesky is already cheap and this solves a non-problem; a bad warm start can need more CG iterations than a fresh solve.
**Cheap test:** A3 — pursue only if Beta/Gamma linear algebra exceeds roughly 5–10% of sweep cost.

**I7. Cheaper AlphaInd grid evaluation (three mechanisms, one gate)**
*Merged from three scout proposals across two domains.*
**Target:** the per-iteration cost of the AlphaInd categorical update.
**Mechanism:** (a) project only onto the top-k eigenvectors of each candidate kernel, exploiting the kernel spectrum's fast decay, with periodic full-rank evaluation as an exact delayed-acceptance correction on the discrete choice; (b) train a small classifier/ratio network on cheap summaries (empirical variogram at a few lags, low-order spatial moments) to emit the categorical likelihood-ratio profile in one forward pass; (c) use a multi-resolution hash-grid-style adaptive, non-uniform candidate grid — denser where posterior mass concentrates — keeping the draw an exact categorical update over the adaptively spaced grid.
**Why HMSC:** cost scales as (candidates × sites × factors), a separable identifiable item distinct from the Eta draw itself, and spatial eigenvalues characteristically decay fast.
**Prior-art status:** (a) and (b) genuinely untried as cost levers; **(c) is a variant of a closed AlphaInd move and should only proceed if that move's failure was specifically "grid too coarse" rather than the usual evaporation signature.** Variant (b) is the entry in this category closest to the project's 100%-failing amortized family, and should ship with an exact fallback or be expected to fail the same calibration tests. **Note: D2 obsoletes this whole entry if it works, by removing alpha from the state entirely.**
**Risks:** if the eigenbases are precomputed once at chain start, AlphaInd may already be cheap and there is nothing to save; truncation quality may vary across the shrinkage ladder, so one rank will not serve all factors.
**Cheap test:** A3's AlphaInd share at realistic (n_sites, n_candidates, nf); plus, on existing Eta draws, how much of each factor's quadratic form the top-k eigencomponents capture; plus whether the exact categorical posterior over alpha is already near one-hot (in which case a learned classifier adds nothing).

**I8. Randomized trace / log-determinant estimation in the shrinkage ladder**
**Target:** any exact conditional in the Delta/tau or Lambda updates requiring a dense trace or log-det.
**Mechanism:** Hutchinson-type unbiased randomized estimators plus Krylov/stochastic-Lanczos quadrature, as used at biobank scale in genomic mixed models, replacing exact trace/determinant evaluation without changing the statistical target.
**Why HMSC:** a direct transplant of a technique proven at far larger scale for the same mathematical object class, attacking the *speed* of an existing exact move rather than inventing a new one — which sidesteps the dominant failure mode entirely, since the move's statistics are unchanged.
**Prior-art status:** genuinely untried; the closed MGP Ladder-Shear redesigned the *move*, this leaves the move alone and changes its FLOPs.
**Risks:** **if the shrinkage-ladder updates are already simple closed-form gamma draws with no trace or determinant term, the technique does not apply at all** and the idea is immediately moot; randomized estimators trade variance for speed and need validation that they do not reintroduce miscalibration.
**Cheap test:** inspect the Delta/tau and Lambda update code paths for any dense trace, determinant, or large matrix solve. None → disqualified without further work.

**I9. Exact data-subsampling with a learned control variate**
**Target:** the O(n·ns) data-touching parts of the Beta/Lambda/Z updates.
**Mechanism:** an exact subsampling scheme (Poisson-estimator / Russian-roulette debiasing) so each sweep touches only a random subset of sites/species while remaining exactly unbiased, with a network predicting per-site likelihood contributions used **purely as a control variate** to reduce the estimator's variance and hence the subsample size needed. The network never enters the target.
**Why HMSC:** at large n or ns the data-touching cost is a real separable cost center distinct from the mixing bottleneck.
**Prior-art status:** must be distinguished from the closed ZV/Stein control-functional null: that was a post-hoc variance reduction on an unchanged full-data kernel, which did nothing to sampling cost. This puts the control variate *inside* a subsampling scheme to legitimately touch less data per sweep. **If that distinction does not survive closer inspection, treat it as already answered.** G3's PDMP offers the same sublinear-cost property through a much cleaner exactness route.
**Risks:** exact subsampling schemes have ugly worst-case behavior (heavy-tailed or non-terminating estimators) under a poor control variate; per-site contributions are coupled through the shared spatial structure, so a per-site control variate may miss the dominant variance source.
**Cheap test:** estimate from fitted models whether O(n·ns) data cost is comparable to the spatial linear-algebra cost at realistic sizes. If not, do not prototype.

**I10. Surrogate-gated cost filter for the exact reversible-jump nf move**
**Target:** the per-trial evaluation cost of the exact RJ birth/death move already sitting in `examples/`.
**Mechanism:** an online-updated cheap emulator predicts the acceptance ratio from state summaries; pay for the real expensive evaluation only when the emulator is uncertain near the decision boundary (active-learning-gated delayed acceptance).
**Why HMSC:** extracts additional value from already-existing project work along an orthogonal axis (cost, not correctness or mixing).
**Prior-art status:** genuinely untried and complementary to the existing RJ work, which targets exactness/mixing.
**Risks:** if nf RJ trials are rare or cheap, nothing to gain; an emulator for an acceptance ratio depending on the full high-dimensional state may be unreliable enough to distort exact acceptance probabilities — the bias risk the standing lesson warns about.
**Cheap test:** from the existing RJ example's own results, what fraction of sampling time its per-trial evaluation consumes and how many trials occur per sweep.

**I11. Neural surrogate for the multivariate-probit orthant integral (evaluation time, not sampling time)**
**Target:** joint multi-species occurrence probabilities and WAIC/LOO predictive density — computed across posterior draws, outside the Gibbs loop.
**Mechanism:** the sampler sidesteps the orthant integral via Z augmentation, but it is implicitly needed whenever Z is integrated out for joint predictive probabilities or cross-validated density, currently via GHK-style Monte Carlo per draw per site. A small network approximating the orthant probability as a function of the mean vector and low-rank correlation replaces that inner loop with one forward pass.
**Why HMSC:** a different pipeline stage entirely — it cannot be killed by the mixing bottleneck, and it only needs accuracy for a fixed low-dimensional conditioning structure.
**Prior-art status:** genuinely untried; no prior attempt targeted post-hoc predictive cost.
**Risks:** if the current workflow rarely computes these or already approximates them cheaply, no payoff; small-network orthant accuracy degrades with dimension, so it may serve only pairwise/small-subset probabilities.
**Cheap test:** check whether any current production or example workflow computes joint occurrence probabilities or WAIC/LOO at a cost large enough to matter.

---

### J. Learned model structure held conjugate

*The neural component defines a fixed prior or kernel; the sampler's conditionals stay exactly Gaussian. Judged on calibration and recovery, not ESS/sec.*

**J1. Learned spatial covariance kernel — deep-kernel and neural-operator variants**
*Merged from two scout proposals with identical target and risk profile.*
**Target:** the spatial covariance function underlying Eta's prior.
**Mechanism:** (a) *DKL:* replace k(s,s';α) with k_θ(φ(s),φ(s')) where φ is a small feature network and the output kernel is still a valid PSD stationary kernel on learned features, so the Eta conditional stays conjugate Gaussian and θ is updated on a slow outer loop. (b) *Neural operator:* learn k_θ(s,s') nonparametrically via a graph/Fourier neural operator with PSD enforced by construction (Mercer/eigenfunction parameterization rather than unconstrained output).
**Why HMSC:** a single global parametric kernel is a real, nameable representational limitation — anisotropy, local non-stationarity and boundary effects are all out of reach — and previous spatial work only tried new *moves*, never a new kernel *representation*.
**Prior-art status:** genuinely untried; distinct from the closed whitened-AlphaInd move on the existing fixed kernel.
**Risks:** θ has no conjugate update, so its inference reintroduces MH/HMC cost on the block already 193x short; **for variant (b), relaxing PSD even slightly produces an invalid, numerically unstable conditional — a silent correctness failure**; the training library of "realistic" fields may not resemble real deployment geographies.
**Cheap test:** freeze θ from a quick empirical-Bayes fit on synthetic data with known non-stationary structure, plug the kernel into the unchanged exact Eta Gibbs step, and ask only whether posterior recovery of the known truth improves over the isotropic kernel. No sampler change, no MCMC design work.

**J2. Attention / set-transformer species-association kernel**
**Target:** the species-association side of the Lambda–Eta factorization.
**Mechanism:** a permutation-invariant set transformer over species traits/covariates (not over MCMC state) emits a fixed species × species kernel once per dataset or on a slow schedule, substituted for the factor-analytic Λ'Λ + Ψ representation inside an otherwise unchanged exact Gaussian conditional.
**Why HMSC:** associations currently emerge only implicitly from Lambda's factor structure; a set transformer encodes the species set's permutation-invariant relationships directly, which is conceptually closer to the actual object of ecological interest.
**Prior-art status:** genuinely untried; inherits neither SEC-FM's falsified symmetry assumption nor the SBI line's lack of exact correction.
**Risks:** if the kernel must depend on chain state to be useful, conjugacy breaks and this collapses into 0%-acceptance territory; replacing the factor-analytic structure changes what nf and the MGP ladder mean, so this is a larger model change than a parameterization swap and undermines comparability with the validated baseline.
**Cheap test:** on simulated data with known association truth, compute the transformer-derived kernel from traits alone and compare descriptively against what the current factor model implies at convergence. Static fidelity check, no sampler integration.

**J3. GNN / phylogeny-informed structured prior on Lambda and the shrinkage ladder**
*Merged from two scout proposals across two domains.*
**Target:** the prior structure over Lambda's columns and the MGP ladder — a prior-specification change, not a move.
**Mechanism:** a GNN over the species × trait × phylogeny graph (or a bipartite species–site occurrence graph propagated LightGCN-style) outputs a species-structure matrix defining a non-exchangeable, informative prior that borrows strength across related species within a factor column, replacing or extending the flat exchangeable MGP ladder. Treated as a fixed hyperparameter during the hot sweep, the Lambda conditional stays exactly conjugate.
**Why HMSC:** HMSC has trait and phylogenetic hierarchies for Beta but Lambda sees species structure only through data. The closed Ladder-Shear result concerns *sampling efficiency*, not whether the ladder's prior structure is well specified — a different axis entirely.
**Prior-art status:** genuinely untried; explicitly not a restatement of Ladder-Shear or Collapsed BetaSel, which were exact moves on the existing prior. Judged on calibration and recovery, so it plausibly escapes the evaporation signature by never attempting to speed up mixing.
**Risks:** yields no speed win by construction; could overfit shrinkage structure to spurious co-occurrence patterns or double-count information already carried by Eta's spatial effect; if the structure matrix needs online updating jointly with Lambda/Eta, conjugacy and the whole safety argument go.
**Cheap test:** on already-fitted runs, check whether the current unstructured MGP posteriors show any residual structure correlated with simple pairwise co-occurrence or phylogenetic similarity. No detectable signal → nothing to exploit.

**J4. Meta-learned deterministic basis dictionary for Lambda**
**Target:** reducing Lambda from a full nf × ns random matrix under MGP shrinkage to exact conjugate coefficients over a small fixed pretrained basis.
**Mechanism:** pretrain offline a dictionary of loading-vector "shapes" (autoencoder or dictionary learning over historical Lambda columns); at inference treat the basis as fixed and run ordinary exact Gibbs only on the lower-dimensional combining coefficients. **Nothing about the posterior is learned — only a deterministic coordinate system.**
**Why HMSC:** squarely in the hybrid-exact category: both validated move wins worked by exploiting exact low-dimensional structure in a nominally high-dimensional block, and this is dimension reduction of the same flavor, with the uncertainty left fully Bayesian and exact.
**Prior-art status:** genuine variant — the closed point-regression and generative lines learned the *posterior*; this learns only a reusable coordinate basis.
**Risks:** **if the basis does not span the true loading subspace for a new assemblage, the model is silently misspecified** — a hard-to-detect bias rather than a visible efficiency loss, the most dangerous failure mode in the "amortize part of the model" family; cross-dataset dictionaries may not generalize to novel species/trait combinations, which is most real use cases.
**Cheap test:** take posterior-mean Lambda columns from past internal runs as a rough candidate basis and check whether a small number of them linearly reconstruct a held-out dataset's Lambda columns to within MCSE-relevant accuracy. Pure linear algebra, no network, no sampler.

**J5. Spatially varying factor loadings via deep neural coregionalization**
**Target:** the model specification — Lambda loadings allowed to vary over space.
**Mechanism:** following DNC, generate spatially varying loadings from a deep-GP-equivalent network while Eta continues to carry the spatial random effect.
**Why HMSC:** DNC targets exactly HMSC's shape — correlated outcomes with shared latent spatial factors and loadings — and reports order-of-magnitude runtime reduction with calibrated uncertainty on real multivariate spatial data.
**Prior-art status:** genuinely untried, but it changes the **model**, so it must be judged on calibration/prediction/recovery rather than ESS/sec — a materially different and riskier evaluation path than anything tried so far.
**Risks:** if fit by amortized VI rather than wrapped in an exact sampler, this reopens precisely the failure mode that doomed every generative-replacement attempt; and it raises a genuine scientific question of whether spatially varying association is even what HMSC is meant to answer.
**Cheap test:** on an already-fitted dataset, check post-hoc whether realized Lambda-induced association computed from existing draws across sub-regions shows any detectable non-constancy. None → no reason to build it.

**J6. Pretrained ecological foundation-model embeddings as covariates**
**Target:** the design matrix X feeding Beta — not the sampler, not Eta/Lambda, not the association structure.
**Mechanism:** replace or augment raw environmental covariates with embeddings from a pretrained biodiversity foundation model, computed once offline per site, then run the entirely unmodified classical sampler.
**Why HMSC:** richer pretrained nonlinear features have an established track record in single-species SDMs and deep-jSDM benchmarks, and changing only the design matrix's *content* carries essentially none of the risk profile of any closed attempt. **The lowest-overlap idea in the entire pool.**
**Prior-art status:** genuinely untried — no prior attempt touched the covariate side at all.
**Risks:** even a strong result says nothing about accelerating MCMC or improving Eta/Lambda recovery, so it may be judged out of scope; black-box covariates reduce interpretability in a model whose value is partly interpretive.
**Cheap test:** on an existing dataset, compare out-of-sample species-level deviance/AUC from a linear probe on pretrained site embeddings against raw X. No HMSC retraining.

**J7. sjSDM-style Monte-Carlo joint-likelihood integration in place of Z augmentation**
**Target:** the probit likelihood evaluation / Z-augmentation step.
**Mechanism:** evaluate the joint multivariate probit likelihood by Monte Carlo integration over the latent factor structure (as sjSDM does) instead of data-augmented Z latents, spliced in at the current Z point and wrapped in an exact Metropolis correction.
**Why HMSC:** sjSDM is a published, empirically validated alternative likelihood scheme for exactly this problem class — domain-proven rather than a generic engineering transfer.
**Prior-art status:** genuinely untried; the closed probit-block work (Haar PX-DA scale expansion) targets a different mechanism.
**Risks:** MC likelihood integration can reintroduce the confirmed high-dimensional collapse (ILRE-v2 at ~70 dims) once species/factor counts exceed sjSDM's typically modest validated scale; splicing one package's evaluator into another's conjugate Gibbs step may break structure exploited elsewhere.
**Cheap test:** compare, on paper, the MC sample count sjSDM needs for stable estimates at HMSC's production species count against the known ~70-dimension collapse threshold.

---

### K. Amortization, re-scoped to where it might actually work

*The ledger says cross-dataset amortization of the posterior fails (~0.35) and single-target fitting works (0.996). These entries all try to live on the right side of that line.*

**K1. In-context / PFN warm start for the global parameters**
*Merged from two scout proposals across two domains.*
**Target:** the genuinely cross-dataset-exchangeable globals (Beta, Gamma, V) — as a chain initializer only. Eta/Lambda stays fully classical.
**Mechanism:** pretrain a PFN/transformer meta-learner across many simulated HMSC-shaped datasets to emit a fast approximate first draw of the globals from summary statistics; use it purely as a warm start for the unmodified sampler (Lie-Jump and Intercept-Sweep active), which then runs the full chain exactly as today.
**Why HMSC:** the only idea that amortizes *only* the part of the model that is actually exchangeable, never asking a network to stand in for the part already shown not to amortize. **Amortizing "a good starting point" is a dramatically easier target than amortizing a calibrated posterior, and a mediocre warm start can only cost burn-in sweeps, never bias the answer.**
**Prior-art status:** genuinely untried as a warm-start claim — all closed amortized attempts amortized the full posterior or association structure and were never evaluated purely as an initializer with the classical sampler providing the guarantee downstream.
**Risks:** burn-in may be a small fraction of a long production chain, capping the gain; a warm start landing near a spurious mode (wrong Lambda rotation/sign, wrong sparsity pattern) could *lengthen* effective burn-in; building a diverse simulated training library is nontrivial scope.
**Cheap test:** two steps, both free. From existing LUMI logs, what fraction of chain length is treated as burn-in? Then, using already-logged converged posterior means as a "what if we had started here" probe, does seeding near the converged state measurably shorten burn-in? **If even a perfect warm start barely helps, a learned approximate one cannot.**

**K2. In-context updating for incremental / online refits**
**Target:** the globals, reframed around repeated refits on a growing monitoring dataset.
**Mechanism:** a PFN conditioned in-context on an old posterior's sufficient statistics plus a newly arrived data chunk, producing a fast approximate updated draw used to warm-restart a classical chain rather than refitting from scratch.
**Why HMSC:** HMSC's canonical use — long-term ecological monitoring — genuinely involves repeated refits on growing data, a pattern PFNs are built for and that the project's single-shot framing has never isolated.
**Prior-art status:** genuinely untried *as a use-case framing*, though technically it inherits K1's mechanism and ceiling.
**Risks:** pays off only if incremental refits are a real recurring workflow (unclear, so this is speculative); still never touches the dominant block.
**Cheap test:** confirm with actual downstream users whether analyses are one-off or recurring. Always one-off → drop regardless of technical merit.

**K3. PFN teleport-Gibbs for the trait-hierarchy / MGP sub-block**
**Target:** Gamma, V, Delta, tau.
**Mechanism:** an in-context transformer trained across many simulated trait-hierarchy and ladder configurations emits, in one forward pass, a calibrated conditional draw of that sub-block given current Beta and sufficient statistics, used as a periodic teleport replacing several ordinary sweeps of just this sub-block, with a cheap exact MH check (the true conditional is conjugate).
**Why HMSC:** this sub-block's structural *form* is genuinely shared across datasets — only dimensions change — which is the regime in-context meta-learning is built for, unlike dataset-specific Eta/Lambda. The explicit goal is to reduce wall-clock in a non-bottleneck block to free time for the real one.
**Prior-art status:** variant of the closed Ladder-Shear territory, deliberately not claiming a local ESS win — the escalation framing that killed Ladder-Shear is applied pre-emptively rather than discovered afterward.
**Risks:** this sub-block is very likely already a small cheap closed-form fraction of sweep cost, in which case no acceleration here can move whole-chain ESS/sec.
**Cheap test:** A3 — under roughly 10% of sweep wall-clock, abandon without training anything.

**K4. Narrow-estimand PFN for the predictive distribution only**
**Target:** the posterior predictive distribution of occurrence at new sites — explicitly **not** the internal association structure.
**Mechanism:** a TabPFN-family prior-fitted network trained on synthetic draws from the HMSC generative process, targeting only predictive Y at held-out sites in one forward pass, bypassing the association matrix as an intermediate object entirely.
**Why HMSC:** changes the **estimand**. The marginal predictive distribution is lower-dimensional and plausibly better behaved than the full joint association matrix, which is specifically the object shown badly miscalibrated.
**Prior-art status:** related to the closed generative line but explicitly not a restatement — the closed failures were measured on recovering *structure*, and **nobody appears to have separately checked whether those same models' predictive distributions were also miscalibrated.**
**Risks:** joint-SDM predictive calibration plausibly depends on the same association structure already shown to be badly recovered, so the miscalibration may simply reappear one level out; PFN context-length limits may not stretch to realistic species × site sizes.
**Cheap test:** with no new training, take an existing closed v1–v3 experiment's posterior samples and check whether *their* implied predictive distribution at held-out sites was well calibrated even though the association matrix was not. Already fine → this idea is largely moot. Never checked → that is exactly the gap.

**K5. Tokenized hierarchical flow matching restricted to iid-Eta configurations**
**Target:** the whole model, scoped to runs using an iid (non-spatial) site-level random effect.
**Mechanism:** a tokenized hierarchical architecture — site, species and factor each as their own token sequence with cross-level attention rather than one flattened vector — matching HMSC's native conditional-independence structure, for the restricted case with no persistent spatial coupling.
**Why HMSC:** the standing lesson says amortization fails because the dominant spatial block is not exchangeable across contexts; in the iid sub-case **there is no spatial block**, so the premise that killed the general case may not apply.
**Prior-art status:** **conditional** — a genuine variant only if v1–v3's evaluation datasets actually all included a spatial Eta. If the iid case was silently included, this is a restatement.
**Risks:** most real use cases and all three validated wins involve a spatial Eta, so this may address a narrow and less relevant slice.
**Cheap test:** check whether v1/v2/v3 evaluation data used spatial or iid Eta. Only proceed if an iid-only variant was never specifically evaluated.

**K6. Posterior-compression resampler for a finished chain**
**Target:** explicitly not the sampler — downstream reuse of an already-trusted posterior.
**Mechanism:** after a classical chain finishes and is accepted, distill a consistency/flow model on its realized samples (single-dataset, non-amortized — the 0.996 regime) to give a cheap few-step resampler for tasks needing many repeated draws from that fixed posterior, such as scenario propagation into downstream ecological decision models, without re-running MCMC or storing huge thinned chains.
**Why HMSC:** repurposes the one regime the project's results say generative models work in, toward a different end use that never has to clear the ESS/sec gate.
**Prior-art status:** genuinely new territory — all 25+ attempts targeted the sampler, none targeted downstream reuse — as long as it is judged by resampling utility, not by the sampler's gate.
**Risks:** does not address sampler acceleration at all and may be out of scope as framed; high marginal correlation does not guarantee the tail/joint fidelity that rare co-occurrence decisions need, so compression fidelity needs validation independent of the 0.996 headline.
**Cheap test:** check whether the project or its users ever need large-N repeated resampling from a fixed posterior often enough to matter. Posteriors consumed once via saved summaries → limited value regardless of feasibility.

---

### L. Alternative estimands and model families

**L1. Gaussian copula graphical association model as a competing estimand**
**Target:** the association estimand itself — a sparse precision matrix instead of a low-rank factor product.
**Mechanism:** estimate associations as a sparse Gaussian graphical model on copula-transformed (Dunn–Smyth) residuals from per-species GLMs, as in ecoCopula — orders of magnitude faster than MCMC, yielding conditional-dependence edges rather than marginal correlations. Optional narrow neural component: a GNN over traits and phylogeny supplying an informative prior over plausible edges — not a network asked to produce a posterior.
**Why HMSC:** **the factor-analytic representation is the direct cause of nearly everything that has gone wrong here** — the GL(nf) orbit, the MGP ladder, nf selection, SEC-FM's falsified premise, and most of the ~15 closed moves. A precision-matrix representation has no rotational degeneracy by construction. If the scientific question is which species associate, it is worth establishing empirically how much the degenerate representation is buying before spending more effort accelerating it.
**Prior-art status:** the only widely-used, published, genuinely fast JSDM alternative no scout proposed. It is a model replacement — which the standing lesson says fails 100% of the time — **but every prior replacement swapped the model for an amortized neural approximation, and those failures were failures of amortization and calibration. This swaps it for a different exactly-fitted classical model, so none of those mechanisms apply.**
**Risks:** it changes the estimand (conditional vs. marginal association), answering a related but different ecological question; it discards the trait/phylogeny hierarchy and the spatial random effect, which are HMSC's reason for existing. **Better framed as a reference point that calibrates what the factor machinery earns than as a drop-in replacement.**
**Cheap test:** on an already-fitted dataset, fit ecoCopula (minutes) and compare its association graph against thresholded partial correlations from HMSC's posterior-mean Ω. High agreement at a tiny fraction of the cost is a strong and uncomfortable signal worth knowing.

**L2. Conditional / attentive neural process as the spatial prior**
**Target:** the Eta spatial random-effect block, replacing the GP-structured prior with an amortized attention-based functional prior.
**Mechanism:** a CNP/ANP trained across many site configurations maps a context set of locations and values to a predictive distribution over Eta at arbitrary new sites.
**Why HMSC:** NPs were built explicitly as a GP alternative and could in principle absorb irregular geometries and non-stationarity a single kernel cannot.
**Prior-art status:** **close kin to the closed generative-neural-hmsc line and should be read as such.** CNPs/ANPs are moment-matching approximations with factorized or low-rank predictive covariance — not exact conditionals. The only genuine new angle is scoping the approximation to the spatial field alone and never using the NP output as the sampling target, feeding an exact MH or Gibbs correction instead.
**Risks:** without an exact correction layer this restates 8+ closed failures with a different encoder; **even with one, ANPs are known to underestimate predictive uncertainty — the exact "too narrow" failure already observed project-wide — so acceptance may replicate the measured 0%.** J1 achieves the same flexibility while keeping conjugacy and should be preferred.
**Cheap test:** have a pretrained ANP predict synthetic Eta fields with known GP truth from partial context and check only the coverage of its own credible intervals. Badly miscalibrated at this stage → no reason to build the correction layer.

---

### M. Listed for completeness — too close to closed territory

**M1. Entropy-regularized optimal-transport reweighting across a sweep window**
**Target:** whole-sampler mixing, via Sinkhorn-style soft reweighting of a window of consecutive sweeps treated as correlated particles (MPPI-style, from sampling-based control).
**Prior-art status:** **effectively a restatement of the closed ILRE-v2 result**, which showed importance-sampling efficiency collapsing ~500x below bar at ~70 dimensions regardless of proposal quality. For this to be different, there would need to be concrete evidence that entropy-regularized OT meaningfully changes the ESS degeneracy curve above 100 dimensions — the control literature operates in far lower-dimensional action spaces and offers no such evidence.
**Risks:** weight collapse in high dimensions is a near-universal property, not a quirk of ILRE-v2's specific proposal.
**Cheap test:** check whether ILRE-v2's diagnostics showed collapse consistent with a fundamental dimensionality curve rather than a fixable artifact. If fundamental, do not pursue.

*Also flagged inline rather than listed separately here:* **H8** (sequential SBI on Eta/Lambda) and **H14** (amortized BetaSel proposal) are both close enough to closed results that they belong in spirit in this section; **I7(c)** (adaptive AlphaInd grid) is a cosmetic variant of a closed AlphaInd move unless its failure diagnostics specifically showed grid coarseness; **I4** carries the ~1.3x preconditioning precedent as a weakest-link caveat.

---

## 6. Recommended shortlist

My own ranked judgment, not a re-listing of the catalog. The ordering weights three things: fidelity to the only pattern that has ever worked here; cost to find out; and whether the answer redirects other work.

**0 (precondition, do this first, it is nearly free). A3 — profile one production sweep per block.** Roughly fifteen entries in this catalog live or die on numbers this produces, and several whole families (I1, I3, I4, I5, I6, I7, I8, H9, K3) can be killed in an afternoon rather than after a build. It is not an idea; it is the thing that makes the other ideas decidable.

**1. A1 — clamp-at-truth attribution of the spatial bottleneck.** Twenty-four falsifications share one signature, which means the project has been proposing cures for a cause it has never isolated. Five short synthetic runs, no new sampler code, and the answer redirects or kills most of the other 68 entries. If cause (iv) — nf over-specification — dominates, the right next step is already sitting in `examples/`. Nothing else in this document has that leverage-to-cost ratio.

**2. A2 — re-score the efficiency gate on GL(nf)-invariant functionals.** Pure post-processing on stored chains. Either it confirms all 24 verdicts, which makes every future gate defensible rather than merely conventional, or it overturns one, which recovers a win from work already paid for. The possibility that the recurring failure signature is partly a property of the ruler has never been tested, and testing it costs nothing.

**3. B1 — chain-batched, XLA-compiled, mixed-precision sweep.** The only entry attacking the denominator. Grounded in two concrete code facts (the sequential chain loop; float64 throughout). A 4x here would exceed two of the three validated positives, and the mathematics does not change at all. The one-command cheap test — time nChains=1 against a tiled nChains=4 — settles whether the headroom exists before a line of the batched sampler is written. Keep the precision boundary conservative and verify against a float64 reference; numerical bias would be a harder failure to detect than any the project has faced.

**4. C1 — marginalize Eta out.** The highest-ceiling idea in the catalog. Every hard thing in this project — the GL(nf) orbit, Lie-Jump, SEC-FM, H5, C6 — exists only because Eta is explicitly represented. Integrating it out dissolves the degeneracy at its root; only Lambda'Lambda survives. The cheap test is arithmetic, not code. Two caveats keep it at #4 rather than #1: the collapsed Lambda conditional is non-conjugate on a block where HMC was 193x short, and **the Kronecker identity fails on the Poisson/PG path**, which is also this document's one uncovered gap.

**5. E2 — Rao-Blackwellized Ω estimator.** Exact, closed-form, layered on an unmodified sampler — the exact signature of all three winners — with a theorem (Liu–Wong–Kong) saying variance cannot increase. The required conditional moments are already computed each sweep and discarded. The test is post-processing on existing files. **Do the provenance check against the closed ZV/Stein work first**; if that work already Rao-Blackwellized Ω analytically, drop this immediately.

**6. F1 — cross-level confounding sweep for nr > 1.** The most direct available extrapolation from a win the project already holds: Intercept-Sweep is this mechanism where the degenerate subspace happens to be one dimension. A nested plot-within-region design makes it many-dimensional. The cheap test is a config audit. It is ranked sixth rather than higher only because it sits in the exact category that has evaporated at escalation ~15 times — so if pursued, it must be measured with the real spatial level present and dominant from the very first run, never in isolation.

**7. E1 — unbiased MCMC via couplings.** The purest instance of the winning pattern applied at the estimator level, and the only rigorous way to turn LUMI's wide parallelism directly into statistical efficiency for a fixed kernel. No importance weights, so it does not inherit the collapse confirmed twice here. Its secondary payoff may matter more than its primary one: **meeting time is a sharp scalar mixing diagnostic that would make every future escalation test cheaper and more decisive than ESS/sec on tau[1].** The contraction pre-check runs on finished chains.

**8. D1 — Expectation Propagation on the Z layer.** The largest technique-family omission in the project's entire history. EP is the gold standard for GP-probit calibration, which is the exact architecture whose learned cousins failed on "posteriors too narrow." Claim it as a **preconditioner and delayed-acceptance first stage**, not as an independence proposal — the proposal use will very likely reproduce the measured 0%. The frozen-hyperparameter convergence check is cheap and decisive.

**9. C5 — Fourier acceleration and multigrid Monte Carlo.** The analytic answer to the question the learned mass matrix was asking: the correct metric is diagonal in the spatial eigenbasis, known in closed form, needing no training and incapable of being mis-learned. Multigrid provably kills critical slowing down for Gaussian actions. Gated on one per-mode autocorrelation check from stored chains — and if Eta's conditional is already an exact independent draw, both techniques are inapplicable and the check says so immediately.

**10. C2 — SPDE / GMRF sparse-precision reparameterization**, conditional on one number. If production datasets have thousands of sites, the saving is large and compounds with C1 and C5. If they have hundreds, dense factorization already wins and this is dead at zero cost. Worth resolving because the same site count also conditions C3, C4 and I3.

**Honorable mentions, cheap and uncorrelated with the above:** **B2** (the complete achievable gain is readable off existing files today, before any classifier exists), **H7** (one archive check — was the 0.996 fit *ever* tested as an MH proposal?), **K4** (one archive check — was the failed models' *predictive* calibration ever examined separately from their structural recovery?), and **L1** (fit ecoCopula in minutes to learn how much the degenerate representation actually earns).

### Explicitly deprioritized

- **H8 (sequential SBI for Eta/Lambda)** and **H14 (amortized BetaSel proposal)** — both re-enter territory closed with hard numbers (0% acceptance at two block sizes; BetaSel never observed as the bottleneck with a spatial block present). Neither new angle changes the mechanism that produced the closure.
- **M1 (entropy-regularized OT reweighting)** — a restatement of ILRE-v2 with more sophisticated reweighting. The collapse is a property of high-dimensional importance weights, not of the proposal.
- **G2's weighted variants (annealed SMC, CRAFT)** — same reason. If pursued at all, pilot at ~70 dimensions where collapse was already measured, and read the trend before scaling.
- **H3 / H4 (learned and analytic Riemannian metrics)** — both ride machinery measured 193x short, and C5 supplies the mode-dependent metric analytically for free. Do the one diagnostic re-read (was the shortfall conditioning or per-step cost?) before either.
- **H1 (NeuTra joint flow)** — the 2025 empirical survey says plain NeuTra-HMC essentially never beats well-tuned HMC even on funnels, and this project has already measured both 193x and 1.3x on that path.
- **L2 (ANP spatial prior)** — closest in the catalog to the 100%-failing pattern, with a known uncertainty-underestimation failure mode matching the one already observed here. J1 gets the flexibility while keeping conjugacy.
- **I4 (learned CG preconditioner)**, **I5**, **I6**, **I7**, **I8** — not bad ideas, but all of them are downstream of A3 and several will be eliminated outright by it. Do not build any of them before the profile exists.

---

## 7. Explicit non-claims

- **Nothing in this document has been tested.** No code was written, no experiment was run, no chain was sampled, no number here was measured by this workflow.
- **No mathematical claim here has been verified.** Statements that a move is exact, that a conditional stays conjugate, that a Kronecker identity holds, that a variance-non-increase theorem applies, or that a cost scales a particular way are *asserted from the literature or from reasoning about the model*, not derived or checked against HMSC's actual implementation. Several are probably wrong. The C1 Kronecker claim, the E2 Rao-Blackwellization claim, and the C2 SPDE exactness claim in particular each deserve a derivation before anyone acts on them.
- **Novelty judgments are this synthesis agent's own.** Every "genuinely untried" / "variant of a closed result" / "restatement" label is a judgment made against a summarized ledger, not against the primary experiment writeups. Several entries (F3, H3, E2, I9, K5) explicitly depend on a provenance check that has not been performed. **Re-check before treating any novelty claim as settled**; the cost of mistakenly re-running a closed experiment is exactly the cost this catalog exists to avoid.
- **Code references are from the summarized context, not from reading the files in this pass.** Pointers to `run_gibbs_sampler.py:224`, `gibbs_sampler.py`, `updateZ.py:177` and `updateEta.py` were carried in from the critic's input and should be confirmed by reading the files.
- **The wildcard and cross-domain entries may not survive contact with HMSC's actual structure.** Circulant embedding assumes near-gridded sites. PDMP assumes tractable event-rate bounds. Randomized trace estimation assumes a trace term exists. Several of these are one `grep` away from being disqualified, and that is the intended outcome for most of them.
- **The ranked shortlist is a judgment call, not a result.** It weights fidelity to the project's hybrid-exact lesson heavily, which is a defensible reading of the ledger but still a reading. Someone who believes the 24 evaporation verdicts are partly a metric artifact would reasonably reorder it — which is itself an argument for doing A2 early.

---

## 8. Addendum: A3 executed locally (2026-12-06)

LUMI was down for maintenance, which turned out not to matter — A3 only needs
relative per-block shares, not production-scale absolute throughput, so it
was run locally instead. Script:
`examples/run_block_profile_a3.py`, raw data:
`examples/block_profile_a3_results.json`. Eager-mode calls to the real
production updaters (`hmsc/updaters/*.py`), in the exact order
`hmsc/gibbs_sampler.py`'s `sampling_routine` calls them; no production file
modified. Two scales (60 sites/15 species/3 factors and 150/30/4), AC power +
`caffeinate -s`, serialized.

**Wall-clock share, retained phase:**

| block | 60/15/3 | 150/30/4 | trend |
|---|---|---|---|
| betaEta (joint Beta/Eta update) | 19.1% | 29.8% | up |
| eta | 13.8% | 22.8% | up |
| **spatial total (betaEta+eta)** | **32.9%** | **52.6%** | **growing fast** |
| gammaV | 17.7% | 10.8% | down |
| lambdaPriors | 16.2% | 11.0% | down |
| betaLambda | 12.1% | 7.0% | down |
| sigma | 10.0% | 6.5% | down |
| z | 5.8% | 4.4% | down |
| alpha | 5.3% | 7.7% | flat |
| rhoInd / nf | ~0% | ~0% | — |

**ESS/sec, retained phase:**

| quantity | 60/15/3 | 150/30/4 |
|---|---|---|
| globals (Beta0/Gamma00/iV00) | 9.2–14.5 | 4.9–10.0 |
| eta_mean, best factor | 6.84 | 2.06 |
| eta_mean, worst factor | 2.43 | 0.48 |
| tau_last (shrinkage ladder) | 1.01 | 0.32 |
| **Omega_trace (sum(Lambda^2), the GL(nf)-invariant)** | **0.37** | **0.19** |

**Reading against the catalog:**

1. The spatial block (betaEta+eta) is both the single largest wall-clock
   cost and the fastest-*growing* one as scale increases, while every
   non-spatial block *shrinks* in share. Direct support for prioritizing
   **C1** over any idea targeting a non-spatial block.
2. `Omega_trace` mixes roughly an order of magnitude worse than anything
   else tracked, at both scales -- exactly the signature **A2** predicted
   (pointwise scalars like `tau[1]`/`Beta[0,:]` understate the real
   bottleneck), and independent evidence for **A1**'s clamp-at-truth
   decomposition that the GL(nf) orbit / shrinkage-funnel mechanism, not
   rare-species weak information, is the dominant cause -- worth weighting
   that prior in A1's design rather than treating all five candidate causes
   as equally likely a priori.
3. The non-spatial globals mix cheaply and fast at both scales, consistent
   with the catalog's prediction that H9/I6/K3 (ideas targeting those
   blocks) would be dead on arrival -- now with a real number behind "dead
   on arrival" rather than just a prediction.

**Caveats, carried over from the addendum's own method, not just restated
from section 7:** eager-mode timing (Python-dispatch calls, not the traced
`@tf.function` production path -- graph-mode op fusion could change absolute
proportions, though not expected to flip which block dominates); one
representative run per scale, not a replicated statistical test; 500-1000
sweeps, enough for a clear qualitative signal, not enough to trust the ESS
figures to the decimal. This is exactly A3's diagnostic scope, nothing more
-- it motivates A1 and C1, it does not substitute for either.

## 9. Addendum: A1 executed locally (2026-12-06) -- inconclusive, one solid finding

Script: `examples/run_a1_clamp_attribution.py`, raw data:
`examples/a1_clamp_attribution_results.json`. Same 60/15/3 scale as A3's
scale1, N=3 common-random-number replicates per arm (same
`tf.random.set_seed` per replicate shared across arms, so arm-vs-baseline
differences are not confounded by independent randomness), 200+1000 sweeps
(400+1000 for the over-specified-nf arm), real production updaters, eager
mode.

**Omega ESS (sum(Lambda^2)), mean of 3 reps, ratio vs baseline:**

| arm (candidate cause) | mean | ratio |
|---|---|---|
| baseline | 11.49 | -- |
| orbit_liejump (i: GL(nf) orbit) | 12.35 | 1.07 |
| alpha_clamped (ii: alpha-Eta coupling) | 10.90 | 0.95 |
| delta_clamped (iii: tau/Delta funnel) | 12.30 | 1.07 |
| nf_overspecified (iv: nf over-specification) | 6.97 | **0.61** |
| rare_species (v: rare-species weak info) | 9.12 | 0.79 |

**Honest verdict: inconclusive for ranking the five causes at N=3.** The
baseline's own spread across its 3 replicates (7.24-18.59, ~2.5x) exceeds
most of the arm-vs-baseline differences. In particular, `orbit_liejump`'s
1.07 ("no effect") must NOT be read as contradicting Lie-Jump's own
validated 2.5-3.8x gain on this identical metric (`trace(Lambda'Lambda)`)
-- that result needed N=10 to resolve cleanly, and this round used N=3 on a
shorter chain (200+1000 vs 1000+4000 sweeps). The same under-powering
applies to (ii), (iii), and (v).

**One finding is solid regardless of the ESS noise**: in `nf_overspecified`,
`nf_final = [6, 6, 6]` across all three replicates -- the production
`updateNf` burn-in-only adaptation heuristic never pruned a single
over-specified factor in 400 burn-in sweeps, in any replicate, at this
scale. This is a structural observation, not a statistical one, and it is
the most plausible explanation for that arm's consistent downward ratio
(0.61x): three genuinely-null factors sat in the sampled state the whole
run and were never removed. It is independently relevant to ledger entry
#26 (Exact Reversible-Jump Birth/Death for `nf`, incomplete, sitting in
`examples/`), which exists specifically to replace this heuristic.

**What this changes about the plan:** A1 as run here does not yet license
preferring one of (i)/(ii)/(iii)/(v) over the others -- that would need
N=10 replicates, matching this project's own established power requirement
for this class of comparison (~30 min of local compute, not large, but a
real step up, and a deliberate choice rather than a default next action).
The `updateNf` non-pruning finding stands on its own and does not need more
replicates to trust, since it is a direct, repeated, categorical
observation (`nf_final` never changed), not an estimated ratio.

## 10. Addendum: A2 and C1 checked (2026-12-06) -- A2 infeasible as scoped, C1 survives with a correction

**A2 (re-score past efficiency gates on Omega): infeasible as "pure
post-processing."** Checked the stored result files this entry assumed
were "already-stored chains" (`examples/collapsed_betasel_probit_spatial_confirmatory_results.json`,
`examples/intercept_sweep_fullscale_raw_correctness_data.json`, and
siblings). All of them contain only summary statistics (ratios, ESS
values, per-sweep means of a few tracked scalars) -- every past test
script extracted its tracked series and then deleted the raw per-sweep
`Lambda` output (`out_a.unlink()` pattern, confirmed in
`examples/run_intercept_sweep_production_path_efficiency_test.py` and
siblings). There is no stored chain anywhere in this repo to recompute
`Omega` from. A2 as scoped would require re-running one of those past
experiments from scratch with `Omega` tracking added -- a real (if cheap)
new experiment, not the zero-cost post-processing the catalog assumed.
Not run by default; flagged as a correction to item 2 of the shortlist.

**C1 (marginalize Eta out): arithmetic check run, survives, with a real
correction to its cost claim.** Read `hmsc/updaters/updateEta.py`'s
`modelSpatialFull` in full (the function that actually draws Eta under
`spatialMethod=="Full"`, confirmed to be this repo's own live production
path, not a simplification).

Confirmed directly from code: `modelSpatialFull` builds one dense
`(nf*n_sites) x (nf*n_sites)` precision matrix `iUEta` and runs
`tfla.cholesky` on it every single sweep -- i.e. the CURRENT cost is
`O((nf*n_sites)^3)`, not the naive `O((n_sites*n_species)^3)` the catalog
implicitly compared against, but also not a cheap per-factor-separable
cost.

A real caveat the catalog's Kronecker formula (`K(alpha) (x) Lambda'Lambda`)
did not account for: production draws an INDEPENDENT spatial range
(`AlphaInd`) per factor -- confirmed in `hmsc/updaters/updateAlpha.py`,
where the alpha likelihood is computed per-factor
(`tf.einsum("ah,gab,bh->hg", Eta, iWg, Eta)`). With per-factor alpha the
marginal covariance is a SUM of `nf` distinct Kronecker terms (each with
its own `n_sites x n_sites` kernel), not the single term C1's formula
assumed -- this does not admit the same one-eigendecomposition shortcut as
written.

**Verdict: does not die on arithmetic, but the achievable ceiling is
smaller than advertised and the per-factor-alpha generalization is a real
sub-derivation, not yet worked out, that must be done on paper before any
implementation.** Representative numbers (nf=4, n_sites=150, n_species=30,
matching this document's own A3 scale2): current cost
`(4*150)^3 = 2.16e8`; even the catalog's single-Kronecker-term formula
`150^3+30^3 ~= 3.4e6` gives a ~63x ceiling; accounting for `nf` separate
per-factor kernels (still using the already-precomputed per-alpha-grid-point
eigendecompositions, so no new precompute cost) plausibly lands somewhere
between that and a `nf^2`-times-smaller ceiling, i.e. still a real,
double-digit-to-low-hundreds multiple, but NOT the full headline ratio
without first resolving the per-factor-alpha sum-of-Kronecker-terms
algebra properly. This is a correction found by reading the real code, not
a re-derivation from scratch of the full multi-factor marginal -- that
derivation is the actual next step if C1 is pursued, before any code is
written.

## 11. Addendum: H7 executed locally (2026-12-06) -- answers a real gap, does not reopen the thread

User asked explicitly to pivot toward a genuinely NEURAL catalog entry
(not classical sampler engineering) after noting sections 8-10 were all
classical/arithmetic work. H7 was chosen: cheapest genuinely-neural check
in the catalog, since it's an archive question first.

**Archive check, confirmed by reading
`docs/eta_lambda_diffusion_sbi_go_no_go_review_2026-09-29.md` and its
referenced scripts**: the project's one encouraging diffusion result
(step 1 of the closed eta-lambda-diffusion-SBI line -- a NON-amortized
model, trained on real HMC samples from ONE fixed context, 0.996
association-truth correlation) was never tested via log-density proximity
or as an MH-style proposal. Step 7 DID run exactly this kind of
log-density-gap check -- but against the AMORTIZED model (step 4's
ContextEncoder config), confirmed directly from its own code
("training amortized diffusion model (step 4's config)..."). No
checkpoint survives from step 1 (searched the repo; none exist), so
answering this required retraining step 1's exact config rather than
reusing a saved artifact.

Script: `examples/run_h7_nonamortized_diffusion_proposal_check.py`.
Reproduced step 1 faithfully (0.9945 vs. the original 0.996 correlation),
then applied step 7's own log-density-gap methodology
(`oracle_hmc_target_log_prob_fn`, diffusion draws vs. a FRESH independent
gold-standard HMC chain vs. a naive prior-scale baseline) to this
non-amortized model for the first time.

**Result** (dim=52, the same tiny diagnostic scale step 1 always used --
16 sites, 10 species, 2 factors): gold-standard median log-prob -109.1;
non-amortized diffusion draws -961.7 (gap -852.6 nats); naive baseline
-2942.5 (gap -2833.3 nats). Diffusion is +1981 nats closer to gold-standard
than the naive baseline.

**Correcting the script's own auto-printed verdict, which was too
generous**: it flagged this as "worth a real MH-acceptance follow-up"
based on the RELATIVE improvement over baseline. That is the wrong
question. The original review itself established the right absolute
scale: a gap of even -100 nats already corresponds to a relative
probability of essentially zero. A -852.6 nat gap is still ~8.5x past
that already-negligible threshold -- in absolute terms these draws are
nowhere near the target's typical set, just less astronomically far than
pure noise.

**Honest verdict: answers a genuine gap in the ledger, does NOT reopen the
thread.** The non-amortized model is measurably better than noise (unlike
step 7's amortized model, which was statistically indistinguishable from
it) -- a real, new data point. But a true MH acceptance rate computed
from this proposal would almost certainly still be ~0%, the same
curse-of-dimensionality signature that gave the closed independence-MH
attempts 0% acceptance at 520 dimensions -- and this test ran at only 52
dimensions, far smaller than that real production block. The gap already
being this large at an easier, smaller scale argues against, not for,
this improving at real scale. Net effect: sharpens *why* the
diffusion-SBI line failed (amortization adds a separate, additional
error on top of an already-large curse-of-dimensionality gap, not the
only problem) rather than reopening it as a live thread.

## 12. Addendum: H6 executed on LUMI (2026-12-07) -- clean negative, CMA-ES wins

User asked to actually build H6 (gradient-based training of the Lie-Jump
move-selection policy) rather than only check archives. Archive check
first established (same discipline as A2/H7): the existing policy module
(`pyhmsc/neural/lie_jump_policy.py`) is pure NumPy/SciPy with a hard
discrete top-k selection and a hard MH accept/reject sample -- no
existing differentiable objective to swap CMA-ES for Adam on. Built one:
`examples/run_h6_differentiable_policy_check.py`, a differentiable
one-step expected-squared-jump-distance (ESJD) surrogate trained via
Adam on a batch of 150 real on-distribution states, using the SAME
75-param architecture so the trained vector drops into the UNCHANGED,
exact, deployed `composite_move_policy` -- training method differs,
deployed correctness guarantee does not change.

Three explicit, documented simplifications versus the exact deployed
move (affect training signal only, never deployed correctness): (1) hard
top-k factor/pair selection relaxed to an exact softmax-weighted
expectation over the small enumerable candidate set (nf=3, so 3 pairs /
3 factors); (2) the Hastings correction term is OMITTED from the
training-time acceptance surrogate (recomputing it needs the policy
evaluated at the post-move state, a second-order dependency not
justified for a first test); (3) the scaling arm's selection score uses
the same forward pass as the rotation arm rather than being recomputed
on a simulated post-rotation state.

Ran on LUMI (`docs/lumi_h6_differentiable_policy_check_sbatch.sh`,
largemem partition, 256 workers, isolated fresh checkout at
`/scratch/project_462000131/anisrahm/hmsc-hpc-h6check` -- NOT the main
working checkout, which had unrelated uncommitted changes to core files
from other in-progress work), reusing the original CMA-ES run's exact
fitness function and settings (N_EVAL=25, TRAIN_SWEEPS=4000,
SHARED_BURNIN=1000) for a fair, well-powered comparison. Completed in
under 20 minutes end to end (vs. an attempted, abandoned local macOS run
that hit multiprocessing-overhead and dtype bugs and would have taken
much longer locally for a materially less powered comparison).

**Result** (N=25 replicates each): CMA-ES-trained policy mean log-reward
4.3169 (SE 0.1011) -- lands at the top of its own historical range
(4.15-4.32 across generations 21-60), a clean external validation that
this re-measurement is faithful. Gradient-trained policy: 4.0111 (SE
0.0760). Zero-weights heuristic baseline: 3.9389 (SE 0.0966).

**Honest verdict: H6's core hypothesis is not supported by this
implementation.** The gradient-trained policy clearly beats the
untrained baseline (+0.072, directionally real -- training is not
vacuous), but falls well short of CMA-ES (gap 0.306, ~2.4 pooled SEs --
a real gap, not noise). CMA-ES's black-box search against the TRUE
downstream objective (actual multi-sweep log-ESS/sec) beats gradient
descent against the LOCAL one-step surrogate. A plausible, specific
explanation sits in the three documented simplifications above -- any of
them could create a real mismatch between "good at the proxy" and "good
at the real reward." Fixing one (most likely candidate: restoring the
Hastings correction, or using a multi-step rather than one-step reward)
is the natural next step if this is pursued further, not attempted here.
A clean, low-drama negative, exactly as the catalog's own risk note
anticipated ("a negative here is clean and low-drama since correctness
is unaffected").

## 13. Addendum: K1 closed by its own pre-registered cheap test (2026-12-07)

K1's own catalog entry pre-registered the right gate before building
anything: "does even a PERFECT warm start measurably shorten burn-in? If
even a perfect warm start barely helps, a learned approximate one cannot."
Ran exactly that. Script: `examples/run_k1_warmstart_ceiling_check.py`.
Real production updaters, eager mode, Lie-Jump and Intercept-Sweep active
every sweep (matching K1's own framing -- warm-start is layered on the
unmodified, already-accelerated sampler), 60/15/3 scale, N=3
common-random-number replicates, tracking `Beta[0,:]`'s mean-over-species
(the exchangeable global K1 targets).

One reference chain (1000+500 sweeps, this project's standard production
burn-in length) established the converged band (mean -0.019, sd 0.083).
Matched-seed cold-start (fresh prior-based init, as production does
today) vs. warm-start (seeded at the converged state) chains, 400 sweeps
each, were then checked for the first sweep that enters and stays inside
that band for 20 consecutive sweeps.

**Result: cold-start entered the band within 1-20 sweeps (mean 12);
warm-start within 0-4 sweeps (mean 1.3). Ceiling: a PERFECT warm start
saves ~11 sweeps on average out of the standard 1000-sweep burn-in --
1.1% of it.**

**Decisive, not just small, and closes K1.** The cold-start chain
converges almost immediately REGARDLESS of warm-starting -- meaning
`Beta[0,:]` was never what required the 1000-sweep burn-in convention in
the first place. This directly corroborates A3's finding (non-spatial
globals mix fast and cheaply) with an independent measurement: they also
converge fast from a cold start, every replicate. The real burn-in cost
lives in the spatial Eta/Lambda block and the shrinkage ladder -- exactly
the part K1 explicitly leaves untouched ("Eta/Lambda stays fully
classical"). A learned, necessarily-imperfect approximate warm start can
only do worse than this measured perfect-information ceiling. Not worth
building the PFN/transformer meta-learner. Closed at the cheap-test
stage, as its own pre-registration intended.

## 14. Addendum: J1 tested (2026-12-07) -- correctly-shaped kernel, no recovery gain

Last of the four neural candidates picked out earlier in this
conversation (H7, H6, K1, J1). Script:
`examples/run_j1_learned_kernel_check.py`. Synthetic data generated with
a genuine non-stationary spatial covariance (geometric-mean-of-local-
ranges construction, local range varying linearly across the domain --
a single isotropic `exp(-dist/alpha)` kernel cannot represent this,
whatever alpha is chosen). A small deep-kernel-learning feature network
(`phi(x,y) -> R^4`, RBF-on-features kernel, PSD by construction) was fit
ONCE, offline, by regressing directly against the known true covariance
at the actual deployment coordinates -- the most favorable, idealized
version of J1's "quick empirical-Bayes fit", deliberately isolating "does
a correctly-shaped kernel help" from "can we practically learn the
mapping". The frozen learned kernel was then plugged into
`hmsc/updaters/updateEta.py`'s existing `modelSpatialFull` completely
UNCHANGED, as a single-candidate alpha grid (`AlphaInd` fixed,
`updateAlpha` never called for this arm) -- no sampler redesign, exactly
matching J1's own description. Isotropic arm used the model's own normal
multi-candidate alpha grid with `updateAlpha` called every sweep, as
production does today. 60/15/3 scale, N=3 replicates, 300+1200 sweeps,
real production updaters.

**Kernel fit quality: the learned kernel captured the true non-stationary
covariance far better than an isotropic guess** (Frobenius error 5.69 vs.
14.24, ~2.5x better). **Recovery outcome (posterior-mean species-
association vs. truth correlation): isotropic 0.7397, learned 0.7395 --
statistically indistinguishable** (per-replicate diffs [+0.037, -0.018,
-0.020], mean -0.0002).

**Honest verdict: closes J1 on the metric its own cheap test asked
about.** Even in the idealized best case -- theta frozen directly from
the TRUE generating kernel, zero generalization gap, evaluated at the
exact deployment coordinates -- a measurably better-fitting spatial
covariance produced no net improvement in species-association recovery.
Plausible explanation: association is primarily identified through
cross-species covariation in the likelihood and the MGP shrinkage prior,
with the spatial kernel's precise shape a second-order effect on that
specific downstream quantity -- consistent with this project's repeated
finding that the Eta/Lambda bottleneck is the shrinkage funnel and
GL(nf) coupling, not kernel misspecification per se. Caveat stated
plainly: only association recovery was measured here, not `Eta`'s own
spatial-field recovery (which the better kernel almost certainly does
improve, nearly by construction) -- this closes the specific downstream
claim J1 made, not every conceivable benefit of a better kernel.

**All four neural candidates picked out this session are now closed**:
H7 (real improvement over noise, still far outside the target's typical
set), H6 (beats the heuristic baseline, loses to CMA-ES), K1 (decisive --
the globals never needed warm-starting), J1 (correctly-shaped kernel,
no recovery gain). Three of four closed as clean negatives; H7 sharpened
rather than reopened a prior finding. No neural candidate from this
catalog has produced a positive result as of this writing -- consistent
with, and now extending, the project's 25+-attempt ledger.
