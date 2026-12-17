# Neural-HMSC gap-innovation pass: synthesis of 21 gap-scout ideas (2026-12-07)

**Scope note.** This is ideation only. No code was written and no test was run in this pass. The input is a pool of 21 candidates from five gap-focused scouts. Each scout was briefed on this session's four executed neural negatives and their diagnosed mechanisms:
- H7: the non-amortized diffusion proposal still sits about 852 nats from the typical set at only 52 dimensions.
- H6: a one-step differentiable ESJD proxy lost to CMA-ES on the real multi-sweep reward.
- K1: warm-starting the globals targeted a block that is not the bottleneck.
- J1: an accurate learned kernel gave zero gain in recovering species associations.

This is not a re-run of the broad 69-idea catalog in `docs/neural_hmsc_alternatives_exploration_2026-12-06.md`. To check scout premises, the synthesis lead read the following (read-only):
- `docs/sec_fm_sign_canonicalization_cheap_test_result_2026-10-01.md`
- `docs/neural_hmsc_dynamic_discovery_round_1.md`
- `hmsc/updaters/updateEta.py` (`modelSpatialFull`)
- `hmsc/updaters/updateLieJump.py`
- `examples/run_block_profile_a3.py`

Those reads change the ranking a lot, so the facts they turned up come first.

---

## 0. Five facts that re-aim the pool (from repo reads and short algebra; not new experiments)

**F1. Ω = ΛᵀΛ is invariant only under the orthogonal subgroup, and that subgroup is where most of the "residual symmetry" ideas live.** Under the Lie-Jump action Eta → Eta·A, Λ → A⁻¹Λ, Ω becomes ΛᵀA⁻ᵀA⁻¹Λ. That is unchanged only when A is orthogonal: rotations, sign flips and factor permutations. Project notes call Ω "GL(nf)-invariant", which is loose. It is O(nf)-invariant, and Lie-Jump's scaling arm does change it. The consequence is direct. No move inside O(nf) can by itself speed up mixing of Ω, the quantity A3 found mixes worst (10–50x). That rules out sign flips, Givens rotations, transpositions, Lie-Jump's own rotation arm, and any newly discovered orthogonal or discrete symmetry. Ω's slow mode has to lie in directions outside the orthogonal group: per-factor scale, the shrinkage hyperparameters Psi/Delta/tau, or AlphaInd.

**F2. The SEC-FM falsification says the extra degeneracy lives where Ω cannot see it.** After sign canonicalization, per-factor Λ/Eta cross-chain correlations were about 0 (medians between −0.22 and 0.16), while Ω agreed at 0.92 across chains. So the "larger than Z₂^nf" degeneracy is a loss of factor identity: a near-O(nf) rotational or label degeneracy. Ω is blind to it by F1. Learning that degeneracy more accurately would help mixing of individual Eta/Λ columns, which nobody reports, and would not help Ω. This is the strongest single reason to discount the most-converged cluster in the pool (Gap A below).

**F3. The most direct exact move on Ω's likely slow direction was never adjudicated.** Round 1 #19, the Shrinkage-Absorbed Scale Move (Eta_h → c⁻¹Eta_h, Λ_h → cΛ_h, Psi_h → c⁻²Psi_h), was:
- independently confirmed exact twice;
- reduced to an exact Gamma Gibbs draw: u = e^{−2t} ~ Gamma(m_h/2, K_h/2), acceptance 1;
- cheap: about 6/(nf²·n_sites) of one `updateEta` Cholesky.

Its efficiency test was voided because the overhead-null arm scored 1.50x. The machine was on battery and sibling jobs were running concurrently. Round 1 named it "the round's strongest unresolved lead and the round-2 priority". No round-2 or later doc mentions it again.

It is also not redundant with production. `updateLieJump.py`'s scaling arm rescales only Eta and Λ and holds Psi fixed. The Psi–Λ coupling therefore brakes Lie-Jump's scale moves, and this move removes that brake. It also changes Ω, by a factor c² on factor h's contribution. Of everything in the project, this is the clearest gap: an already-built, exact, nearly free move, aimed at the right object, that was dropped because of a timing artifact.

**F4. A3's Ω-mixing figure was probably measured without the production moves.** `examples/run_block_profile_a3.py` never references Lie-Jump or Intercept-Sweep. The "Ω mixes 10–50x worse" premise should be re-measured with `--liejump` on before anything else is built on it.

**F5. Arithmetic on the dense-Cholesky bottleneck changes Gap C.**
- **The per-sweep change is full rank.** In `modelSpatialFull`, the precision is iUEta = (factor-block-diagonal GP prior iWg[AlphaInd_h]) + (site-block-diagonal LamInvSigLam). The second term changes at full rank every sweep because Λ is redrawn every sweep. AlphaInd is a discrete grid index that jumps; it does not drift. This kills the premise of the low-rank Cholesky update idea (#13) analytically.
- **At A3's scales the matrix is small, and the measured cost may not be the factorization.** The scales were 60/15/3 (block 180) and 150/30/4 (block 600). A dense Cholesky of a 600×600 matrix takes about a millisecond. The assembly is heavy on transposes and carries a `TODO ... unnecessary transpositions` comment. Whether factorization or assembly dominates the 33→53% share is unmeasured.
- **HMSC already has scalable alternatives.** `modelSpatialGPP` and `modelSpatialNNGP` exist for large n. Cubic dense-Full cost only matters where Full is still used at scale.

---

## 1. Dedupe map

| Merged group | Pool members | Convergence signal |
|---|---|---|
| **A1. Residual-symmetry mining + certification** | #1 (density-invariance-trained generator), #14 (score null-space mining), #15 (finite-orbit / closure gate), #20 (LieGAN/LieSD on posterior samples) | **Strongest convergence: 4 scouts from 3 different gap framings.** But F1/F2 show the cluster is aimed at the degeneracy that does not slow Ω. Convergence here reflects how prominently the briefing named the SEC-FM gap, not independent evidence the gap is the right one. |
| A2. Near-tie rotation dispatch | #16 | Overlaps Lie-Jump's rotation arm (approximate rotations with MH are already covered). |
| A3. Discrete group search | #17 | Mostly already done: round 1 #21 (MGP Factor-Slot Transposition) built and exactness-checked this move. |
| A4. Ω-marginal flow + orbit reconstruction | #12 | Stands alone. |
| **B1. Short-horizon-proxy vs real-reward correlation diagnostic** | the cheap tests of #8, #9 and #18 | **Genuine convergence: three scouts independently landed on the same measurement**, i.e. does a K-sweep or short-rollout statistic rank policies the way the 4000-sweep ESS/sec does. |
| B2. Critic over the CMA-ES archive / surrogate-assisted CMA-ES | #7, #9 | Same move from two scouts: reuse CMA-ES's discarded evaluations. |
| B3. RL-style real-reward gradient / reward redesign | #6, #18 | Both cite Wang et al. 2025 (arXiv:2507.00671) on ESJD rewards giving "insufficient signal". Independent citation of the same external result. |
| B4. Implicit Poisson-equation (DEQ) gradient | #19 | Folds conceptually into S1 below: for near-Gaussian chains, the Poisson solution on a feature basis is what TICA/VAMP estimates. |
| **C1. Exact iterative Eta draw with (optionally learned) preconditioner** | #10, #21, and #11 recast as a preconditioner instead of an MH proposal | **Independent convergence from two different gaps** (bottleneck-targeting and wildcard). |
| C2. Low-rank Cholesky update scheduler | #13 | Killed by F5. |
| C3. Spectral truncation / domain decomposition | #4, #5 | Both re-derive what GPP (low-rank knots) and NNGP (sparse local) already provide classically. |
| C4. Per-factor learned block proposals | #2 | Dominated as stated; reframed as S2. |
| D1. Stochastic-localization SMC | #3 | Stands alone. |

The synthesis adds two ideas that are not in the pool, clearly labelled. Neither has been reviewed by a scout or tested:
- **S1. Slow-mode discovery (TICA → VAMPnet) gating exact moves.** This is the corrected form of Gap A.
- **S2. Collapsed per-factor (λ_h, η_h) block draw.** This is the viable form of #2.

---

## 2. Surviving ideas by gap, with skeptic verdicts

### Gap A: learn the true residual degeneracy (SEC-FM gap) and the slow modes

#### S1 (synthesis addition). Slow-mode discovery from the chain's own trajectory, gating exact moves

**Mechanism.**
1. Record a low-dimensional feature trajectory from one production-configuration chain. Per factor h: log‖Eta_h‖, log‖Λ_h‖, mean log Psi_h, log tau_h, AlphaInd_h. Also Ω summaries such as trace and top eigenvalue.
2. Run linear TICA, the time-lagged generalized eigenproblem C(τ)v = λC(0)v from molecular dynamics. It finds the slowest-decorrelating linear combinations and their implied timescales.
3. Only if the linear slow modes fail to explain Ω's slowness, fit a VAMPnet. That is a small network trained by the VAMP-2 score on this one chain's trajectory: non-amortized, the one regime where neural fitting has worked here.
4. The discovered slow coordinate is never used as a proposal density. It is used only to choose which exact move to deploy or build: an existing one, a one-parameter group action with a closed-form Jacobian, or an elliptical/1-D slice move along the direction.

**Failure it targets, and why it may not recur.**
- SEC-FM and the whole Gap A cluster assumed that "flat or symmetric directions" are the problem. ESS is governed by slow directions, which need not be flat. F1/F2 show the flat direction SEC-FM found is invisible to Ω.
- The learned object outputs a handful of coefficients over about 30 features, so the H7/independence-MH dimension wall does not apply.
- Training uses the real chain's realized autocorrelation, not a one-step proxy, so H6's mismatch does not apply.
- Assessment of the argument: strong, because each failure mechanism maps to a specific design choice.

**Risks.**
- Slow modes may be nonlinear or depend on AlphaInd (discrete). Linear TICA will then under-explain, and VAMPnets on short trajectories overfit.
- Knowing a slow direction does not guarantee an exact move along it that is cheap. A direction that mixes many blocks may need a Jacobian that is costly or not available in closed form.
- It may only rediscover Ladder-Shear territory, which is already dead.

**Cheap first test.** See Section 4. It is the top recommendation.

#### A1. Residual-symmetry mining with certification (#1 + #14 + #15 + #20 merged)

**Mechanism.** Find generators of near-invariances of the exact unnormalized conditional density. The pool's variants:
- #14: a linear null-space solve on exact scores;
- #1: a trained generator with an invariance loss;
- #20: LieGAN on posterior samples.

Every candidate is then certified (#15) by checking the exact log-density along finite orbits plus commutator closure. Survivors are deployed as exact MH moves.

**Verdict: survives only after re-specification. As written it is partly vacuous and partly misaimed.**
- **#14 as written searches in gl(nf).** The family Eta·exp(tX), Λ·exp(−tXᵀ) with X ∈ gl(nf) *is* the GL(nf) orbit Lie-Jump already covers. "Projecting out GL(nf)" leaves nothing. The action space must be widened to joint multiplicative coordinates over (Eta, Λ, Psi, Delta) and possibly the site or species axes. Round 1 #19 (F3) is exactly one such generator, found by hand.
- **#15's sanity test is wrong.** It proposes confirming that Z₂^nf "visibly fails" a finite-orbit check. Per-column sign flips of (Eta_h, Λ_h) are exact posterior symmetries: zero-mean GP and Gaussian-MGP priors are sign-symmetric. They would pass. SEC-FM did not show Z₂ is not a symmetry; it showed Z₂ is not the whole residual degeneracy.
- **#20 is the weakest variant.** The posterior is not exactly invariant under GL(nf), because the priors break it, so "recover GL(nf)" is not a valid sanity check. LieGAN on about 500-dimensional correlated samples from a slow chain is also noise-prone.
- **By F1/F2, any orthogonal or discrete discovery cannot directly help Ω.**

**Why it might avoid recurrence (after the fix).** The learned object has O(10) parameters. Correctness rests on the exact density plus certification. A wrong generator costs acceptance, not bias.

**Risks.** The widened search mostly re-finds #19 and the Ladder-Shear directions. First-order flatness is not the same as slow mixing (S1 handles that better).

**Cheap first test (corrected).** At about 5 real post-burn-in states at scale2, compute the Gibbs-blockwise slow directions of a local Gaussian approximation in joint log-coordinates: the dominant eigenvectors of the block Gauss–Seidel iteration matrix built from the exact Hessian, with blocks matching the sampler's updater partition. Do not use plain Hessian flatness. If the dominant slow eigenvectors are already spanned by the tangents of Lie-Jump plus the #19 move, there is nothing new to learn. Cost: seconds of autodiff per state. This is the density-geometry companion to S1's trajectory view.

#### A2. Near-tie rotation dispatch (#16): demoted

Givens rotations are orthogonal, so by F1 they leave Ω untouched. When ties occur, tau_h ≠ tau_h′ always (distinct cumulative products), so the rotation is only approximately invariant. Lie-Jump's rotation arm already performs approximate rotations with exact MH. The "why different" argument is weak: this is an incremental dispatch tweak on an existing move.

#### A3. Exact-density-oracle discrete search (#17): demoted

Its proposed cheap test (sign flips plus adjacent transpositions) was largely already built as round 1 #21. Permutations are Ω-invariant (F1). Combinatorial search for larger nf has no Ω payoff. The one live thread in it, slot transposition's unmeasured efficiency, should be re-scored on Eta/Λ-column mixing or hyperparameter mixing. It should not be scored on Ω directly, despite round 1's suggestion, because a transposition leaves Ω unchanged at the step.

#### A4. Ω-marginal flow with orbit reconstruction (#12): demoted, and it takes on the dimension wall

The scout's dimension claim is wrong. Ω is ns×ns with rank nf, so its manifold dimension is about ns·nf − nf(nf−1)/2 (114 at scale2), not nf². It is an independence proposal at the dimension where H7 failed at 52. The reconstructed Eta must also be consistent with the data, so the move is effectively a full-block move. Its cheap test (H7-style gap at real nf) is fine and cheap, but it is expected to fail.

### Gap B: a training objective that matches the true multi-sweep reward (H6 gap)

**Overarching skeptic point.** Every idea here optimizes the Lie-Jump move-selection policy: a selection among two exact arms over nf choose 2 pairs, with nf = 3–4. The upside is bounded by the headroom between CMA-ES's optimum and the policy-class optimum, which is probably small. CMA-ES already wins, and its weakness (poor scaling with policy dimension) does not bind at this size. Gap B becomes worth more once A/S1/S2/F3 add new exact moves, because a dispatcher over a richer move set has more to gain. **Sequence Gap B after those moves exist, not before.**

#### B1. Horizon-correlation diagnostic (shared cheap test of #8, #9, #18): survives as the gate for the whole gap

**Mechanism.** For the archived thetas (CMA-ES-trained, H6-gradient-trained, zero-weights) plus a few new ones, compute three things:
- K-sweep windowed statistics for K ∈ {1, 10, 50, 200, 400};
- a 400-sweep sub-rollout log_reward;
- optionally an energy-gap reward on H6's existing 150-snapshot batch.

Measure rank correlation of each with the realized 4000-sweep log_reward.

**Why it avoids recurrence.** It measures H6's failure mechanism, proxy/reward decorrelation, directly as a function of horizon before anything is built. It is the cleanest falsification instrument in the pool.

**Risks.** It needs enough distinct thetas with real 4000-sweep rewards for a rank correlation with meaningful power. Archive size is unknown.

**Decision rule.**
- If no K ≤ 400 reaches Spearman ≥ 0.7 with the real reward, drop #8 (unrolled surrogate), #9's pre-screen and #18.
- If K ≈ 50 already correlates well, #8's differentiable scan becomes justified.

#### B2. Critic over the CMA-ES archive / surrogate-assisted CMA-ES (#7 + #9): survives, low priority

This fits against the realized long-horizon reward, so it cannot inherit H6's one-step bias. Its stated risk is real and is root cause #1 in miniature: extrapolation outside the visited region. Restricting gradient polishing to CMA-ES's late, contracted trust region (#9) is the right containment. Cheap test: leave-one-generation-out predictive correlation on the existing archive from `docs/lie_jump_cmaes_trained_policy_result_2026-10-05.md`, if per-candidate records were retained. If they were not, adding that logging is the first step.

#### B3. REINFORCE / contrastive-divergence reward (#6 + #18): demoted

- **#6.** A trajectory-level, non-additive reward (ESS/sec over 4000 sweeps) credited to thousands of per-sweep jitter log-probabilities is a textbook high-variance estimator. It is very likely to need more rollouts than CMA-ES, at a policy size where CMA-ES is near-optimal. The retrospective test is reasonable but expected to fail.
- **#18.** Its discriminator has to separate states at about 520 dimensions, which re-imports the curse-of-dimensionality risk that killed H7. **This variant knowingly takes on the dimension wall.**

#### B4. Implicit Poisson-equation gradient (#19): demoted as a standalone, absorbed into S1

Solving the Poisson equation for a 500-plus-dimensional chain needs a function basis. On a linear feature basis, that is what TICA/VAMP estimates from trajectories. It is the same convergence the scout and S1 arrive at from different sides. As a gradient method for the small policy, the bounded-headroom point applies.

### Gap C: attack the confirmed dominant-block cost (A3/C1 gap)

#### C1. Exact iterative Eta draw with a (possibly learned) preconditioner (#10 + #21 + #11 recast): survives, gated by a classical micro-profile

**Mechanism.**
- Replace the dense Cholesky draw with perturbation-optimization sampling. Draw b = Q·μ + (prior root)·z₁ + (likelihood root)·z₂, then solve Qx = b by PCG.
- Both roots are cheap: per-alpha prior Cholesky factors are already stored (`LiWg`, used by `updateHMC`), and the likelihood term is nf×nf per site.
- Truncated solves can be made exactly unbiased with an MH correction. Reversible-jump perturbation-optimization (Gilavert et al. 2015) is the reference to check before claiming exactness.
- #11's "shared basis across nf Kronecker terms" belongs here as a preconditioner, where a bad basis only costs iterations. It does not belong as a full-block MH proposal, where it would hit the dimension wall, as its own scout admitted.
- A natural non-learned preconditioner: replace all AlphaInd_h with a common alpha. Q then becomes I⊗iW + M⊗I, which is exactly diagonalizable through eig(iW) and eig(M).

**Why it avoids recurrence.** There is no density being proposed in high dimension (no acceptance wall) and no cross-dataset amortization.

**Weakness of the "neural" claim.** The win, if any, is classical linear algebra. A learned preconditioner adds value only if the classical preconditioners above leave CG iteration counts high. F5 also suggests that at A3's scales the factorization may not be the measured cost at all.

**Risks.**
- On a 600×600 matrix, LAPACK beats PCG.
- The ideas pay off only at large n, where production would likely use GPP/NNGP anyway.

**Cheap first test.** Split `updateEta`'s wall-clock at scale2 into assembly (gather/transposes/reshape), Cholesky, triangular solves and RNG, in traced production mode. Then compute the projected cost at the largest n_sites production actually runs with the Full spatial method.
- If assembly dominates, the fix is a non-neural code cleanup, and C1's premise falls at these scales.
- Only if the factorization dominates at deployed n: count PCG iterations to a 1e-8 residual with (a) no preconditioner, (b) the common-alpha exact preconditioner, (c) a preconditioner from N sweeps earlier.

#### C2. Low-rank Cholesky update scheduler (#13): killed analytically

By F5, the LamInvSigLam term changes at full rank every sweep, and AlphaInd moves by discrete jumps. The predicted low-rank update would fail its residual check almost always.

#### C3. Spectral truncation (#4) and domain decomposition (#5): demoted

- Eta given everything else is already drawn exactly and jointly. Any learned Eta-only proposal in a truncated subspace is strictly dominated by the current draw. #4 is meaningful only as a joint (Eta-leading-coefficients, Λ) move, which the pitch does not specify.
- #5 replaces an exact joint draw with blocked draws plus a learned interface, which mixes worse per sweep, to save a cost that NNGP/GPP already remove classically.
- Both "why different" arguments are weak. #5's own cheap test (fitted ranges vs. domain size) is still a free and useful check if anyone wants to pursue it.

#### C4 → S2 (synthesis reframing of #2). Collapsed per-factor (λ_h, η_h) joint block draw

**#2 as written is dominated.** Λ's full conditional is already conjugate Gaussian (`updateBetaLambda` draws it exactly), so a learned proposal for λ_h given everything else has nothing to add.

**Viable reframing.** Integrate η_h out.
- Let R = Z − XB − Σ_{g≠h} η_g λ_gᵀ, and rotate rows by the eigenvectors of W(alpha_h), precomputable per grid value.
- The rotated rows are independent: r̃_k ~ N(0, s_k λ_h λ_hᵀ + Σ). The log-density costs O(n·ns) per evaluation through Sherman–Morrison and the matrix determinant lemma.
- Draw λ_h from this collapsed conditional times its Gaussian MGP prior by elliptical slice sampling. That is exact, needs no tuning, and is a local move, so the independence-MH wall does not apply.
- Then draw η_h | λ_h, R exactly. It is diagonal in the eigenbasis.
- Marginal-then-conditional is a valid joint draw of the (λ_h, η_h) block.

This removes the η_h–λ_h scale coupling. Under the Eta prior's unit-variance anchoring, that coupling is a prime suspect for Ω's slowness. An alpha_h update with η_h collapsed follows the same pattern and is the alternative to the Whitened Spatial-Range Jump that failed round 1's gate 3.

**Honesty flags.**
- This is essentially classical. Neural content is optional: a non-amortized learned proposal for the ns-dimensional collapsed conditional, which elliptical slice sampling likely makes unnecessary.
- It is another exact move inside the dominant block, so it must pass a full-scale escalation test. It must not be judged on a toy block (the MGP Ladder-Shear / Collapsed BetaSel lesson).
- The derivation above is the synthesis lead's and has not been checked by a second party. It assumes a Gaussian working likelihood given Z with diagonal Σ, and one unit per site.

### Gap D: sidestep one-shot full-block density matching

#### D1. Stochastic-localization SMC (#3): demoted, and it knowingly relocates the dimension wall

The scout itself concedes the main point: SMC weight degeneracy is the same curse-of-dimensionality wall, showing up as particle-ESS collapse instead of acceptance collapse. T localization steps with MCMC sub-sweeps per production sweep will also lose on ESS/sec to one dense draw. Its desk-only cheap test (extrapolating published T-vs-dimension scaling) is free and should be run only if someone wants it formally closed.

---

## 3. Ranked shortlist (synthesis lead's judgment)

| Rank | Idea | Directness against a diagnosed mechanism | Falsification cost | Pattern status |
|---|---|---|---|---|
| **1** | **S1: slow-mode discovery (TICA → gated VAMPnet), feeding exact moves; first consequence is re-adjudicating the Shrinkage-Absorbed Scale Move (F3)** | High. It corrects Gap A's targeting error (flat ≠ slow; Ω is O(nf)-invariant). It is trained on the realized trajectory, not a proxy (H6). Its output is about 30-dimensional, not 500 (H7). | Very low. One chain run per arm plus seconds of linear algebra. No wall-clock measurement involved, so it is immune to the battery/timing contamination that voided #19. | **Respects the pattern.** Learned component used only for discovery and selection; every deployed move is exact. |
| **2** | **S2: collapsed per-factor (λ_h, η_h) block draw** (reframed #2) | High for Ω specifically: it removes the η–λ scale coupling instead of moving along it. | Low. An exact-collapse check (the collapsed log-density against brute-force integration at small n), then a short Ω-ESS comparison. | **Respects the pattern.** Exact block Gibbs. Neural content is optional, and is stated as thin. |
| **3** | **A1 re-specified: Gauss–Seidel slow-eigenvector analysis in widened joint coordinates + certification gate** | Medium. It answers "what does Lie-Jump + #19 leave on the table" from local density geometry. | Very low. Autodiff Hessians at about 5 states. | **Respects the pattern.** Discovery only. |
| **4** | **B1: horizon-correlation diagnostic, then B2 (archive critic / surrogate-assisted CMA-ES) only if B1 passes** | High against H6 specifically. | Low. Reuses archived thetas plus short rollouts. | **Respects the pattern** (learned selection among exact moves, the Lie-Jump-policy precedent). Bounded upside; schedule after new moves exist. |
| **5** | **C1: exact PCG / perturbation-optimization Eta draw with a classical, then possibly learned, preconditioner** | Medium. It targets the measured cost, but F5 says the measured cost may be assembly, not factorization. | Low. A micro-profile split. | **Respects the pattern** (exact up to an MH-corrected solver tolerance, no proposal density). Likely a classical win if any; the neural part is marginal. |

**Explicitly not shortlisted because they knowingly take on the curse-of-dimensionality risk that has killed everything else:** #11 used as a full-block MH proposal, #12 (Ω-flow independence proposal, about 114 dimensions), #3 (SMC weight degeneracy), and #18's discriminator at about 520 dimensions. **Not shortlisted because they cannot move Ω (F1):** #16, #17. **Not shortlisted because they are dominated or analytically dead:** #2 as written, #4, #5, #13.

A frank note on "keep pushing neural". Across this pool, the only places where a learned component has an argued, non-hand-waved role are as follows. None of them is a learned density standing in for the posterior:
- **discovery**: S1's VAMPnet, A1's generator search;
- **selection**: B2, plus Lie-Jump's existing policy;
- **solver acceleration**: C1's preconditioner.

That matches the project record exactly: 0 for 25+ on learned densities, 1 real win on learned selection. The productive neural frontier here is "learn where to move, then move exactly".

---

## 4. Top recommendation: run S1's linear-TICA slow-mode diagnostic first

**Why this one first.**
- It is the cheapest test in the pool, and it involves no timing measurement.
- It decides between the other shortlisted directions instead of competing with them. Its outcome routes to #19's re-adjudication, to S2, to the collapsed-alpha move, to the VAMPnet (neural) stage, or to stopping.
- It is the only candidate that tests the premise (Ω's slowness is a specific, identifiable direction outside the orthogonal group) that every Ω-targeted idea depends on.

**Concrete test** (proposed script name `examples/run_slow_mode_tica_diagnostic.py`; follows the existing two-subprocess compile-then-sample pattern):

1. **Context.** Same simulated context and model spec as `run_block_profile_a3.py` scale2 (150 sites / 30 species / 4 factors, spatial Full), 3 seeds.

2. **Arms.**
   - (a) classical Gibbs;
   - (b) classical + `--liejump` + `--interceptsweep` (production configuration).

   1000 burn-in, then 4000 retained sweeps, **thin = 1**. Real unmodified updaters.

3. **Per-sweep feature vector** (about 35 dimensions):
   - per factor h: log‖Eta_h‖₂, log‖Λ_h‖₂, mean_j log Psi_hj, log tau_h, AlphaInd_h (as a numeric grid value), S_h = Σ_j Psi_hj Λ_hj², A_h = Eta_hᵀ iWg[AlphaInd_h] Eta_h;
   - global: trace(Ω), log λ_max(Ω);
   - the three Ω entries with the largest integrated autocorrelation time in arm (a).

   Save raw trajectories to JSON/NPZ, cast to native types; round 1 lost data to a `np.bool_` `json.dump` crash.

4. **Premise check (F4).**
   - Compute τ_int for every feature and for every Ω entry in both arms.
   - Report the ratio max_Ω τ_int / median_feature τ_int per arm.
   - **Stop and record "Ω-slowness premise resolved by production moves"** if this ratio is below 5 in arm (b).

5. **Linear TICA.**
   - Standardize the features and pool across seeds within each arm.
   - At lags τ ∈ {5, 20, 50}, solve C(τ)v = λC(0)v. Report the top-3 implied timescales t_i = −τ/ln λ_i and their loadings.
   - Check that the top implied timescale is stable across lags and across seeds: leave-one-seed-out cosine of the top eigenvector ≥ 0.8. Otherwise report "not identifiable at this run length" and double the retained sweeps once.

6. **Attribution.**
   - s(t) is the slowest Ω summary from step 3. Compute R² of s(t) regressed on the top-3 TIC projections.
   - In standardized feature coordinates, take each existing or candidate move's tangent vector:
     - Lie-Jump scaling: d log‖Eta_h‖ = +1, d log‖Λ_h‖ = −1;
     - #19 shrinkage-absorbed: −1, +1, d mean log Psi_h = −2;
     - Ladder-Shear: opposite d log tau on adjacent h;
     - AlphaInd_h unit step.
   - Report |cos| between each tangent and the top TIC weight vector.

7. **Pre-registered routing.**
   - **Top TIC |cos| ≥ 0.6 with the #19 tangent and < 0.4 with Lie-Jump scaling:** re-run round 1's already-built Shrinkage-Absorbed Scale Move test with its overhead-null control, on AC power under `caffeinate -s`, no concurrent jobs, metric = Ω-entry ESS/sec in traced production mode. Reuse the existing script after its one-line `json.dump` fix.
   - **Alignment with AlphaInd:** build the collapsed-alpha / S2 exact-collapse check next.
   - **Alignment with Ladder-Shear / tau:** stop. That territory is dead, so record a negative.
   - **R²(s ~ top-3 TICs) < 0.3** (no linear slow mode explains Ω): this is the one outcome that justifies the neural stage. Fit a VAMPnet on the same trajectories: 2-layer MLP, 32 units, VAMP-2 score at τ = 20, trained on 2 seeds, validated on the held-out seed. Advance only if the held-out VAMP-2 score beats linear TICA's by a margin larger than its seed-to-seed spread.

8. **Compute.** Six chains of 5000 sweeps at scale2 is a local-laptop job. Per standing guidance, check LUMI availability before sizing if run length has to grow. TICA and VAMPnet costs are negligible.

---

## 5. Explicit non-claims

- **Nothing in this document has been tested, run, or verified.** All 21 pool ideas and both synthesis additions (S1, S2) are unverified hypotheses.
- Facts F1–F5 come from repo reads and short hand algebra by the synthesis lead. They were not re-checked numerically:
  - F1's invariance argument and F5's full-rank argument are elementary but unreviewed.
  - F3 is read from the round-1 document. It relies on that document's own exactness confirmations and void verdict.
  - F4 is an inference from the A3 script not referencing Lie-Jump. The run configuration was not otherwise checked.
- S2's collapsed-marginal derivation is the synthesis lead's own sketch, under stated assumptions (Gaussian working likelihood given Z, diagonal Σ, one unit per site). It needs an exactness check before any use.
- Literature references (Gilavert et al. 2015 RJ-PO; Wang et al. arXiv:2507.00671; LieGAN/LieFlow/AtlasD; SLIPS; VAMPnets/TICA) are cited from the scouts or from general knowledge. They were not re-read for this synthesis, and none has been shown to transfer to this model.
- No efficiency number in this document is a measurement. No idea here is claimed to beat the current production sampler.
- The ranking is a judgment about falsifiability and alignment with diagnosed failure mechanisms, not a prediction of success. This project's base rate (3 validated positives in 25+ attempts, and 0 for standalone learned components) is the right prior for every item listed.