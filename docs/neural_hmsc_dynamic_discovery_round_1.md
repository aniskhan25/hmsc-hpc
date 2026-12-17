# Dynamic Adversarial Discovery, Round 1: Result

Date: 2026-10-12

Protocol: `docs/neural_hmsc_dynamic_adversarial_discovery_prompt_2026-10-11.md`
(first live invocation; angle generation itself promoted to a workflow phase).

Decision: **no winner.** Five angles were proposed, all five were implemented
and run against the real production updaters, and none survives independent
re-verification against its own pre-registered threshold.

> **Supersedes** the partial round-1 record written before this pass. That
> record covered four angles and listed Whitened Spatial-Range Jump as
> *falsified by inspection*. It has since been implemented with its derivation
> bug corrected and actually run, and a fifth angle (Shrinkage-Absorbed Scale
> Move) was tested. Ledger entries are renumbered **#17-#21** accordingly.
> One methodological lesson from that record is also **corrected** below
> (the inert-control anomaly was *not* replicate noise; see Lesson 3).

All five mechanisms are, on my own independent re-derivation, **exactly
correct** — this is the first round in the line's history in which no tested
mechanism failed on math. It failed on measurement instead. Three of the five
proposals shipped a *provably inert* control arm, and all three inert arms
measured an apparent **1.37x-1.71x "efficiency gain"**, at or above every real
effect the round produced. Diagnosing *why* each inert arm scored is the main
output of this round, and it yields six new standing lessons.

## Scope and verification method

I did not take any tester's verdict at face value. For each of the five
proposals I:

1. Read the cited test script in full and confirmed it imports and calls the
   real `hmsc/updaters/*.py` functions for every step not under test, and uses
   the mandatory two-subprocess compile-then-sample pattern. **All five pass:**
   7-14 real-updater imports each (`updateZ`, `updateBetaLambda`,
   `updateGammaV`, `updateRhoInd`, `updateLambdaPriors`, `updateEta`,
   `updateAlpha`, plus `updateLieJump` for the Shrinkage arm), 2-4
   `subprocess.run` calls each. **No fabrication, mock, or stand-in updater was
   found in any script.** Where I disagree with a tester below, the
   disagreement is about diagnosis, never about whether their numbers are real.
2. Re-derived each exactness claim by hand against this repo's live tensor and
   precision conventions: `updateLambdaPriors.py:45-48` (`Tau = cumprod(Delta,0)`,
   `aPsi = nu/2 + 0.5`, `bPsi = nu/2 + 0.5*Lambda^2*Tau`, hence
   `Psi ~ iid Gamma(nu/2, nu/2)`), `updateBetaLambda.py:77-114`
   (`LambdaPriorPrec = Psi * cumprod(Delta,-2)`, `iK11 = iV`, `Mu = Gamma@T'`),
   `updateGammaV.py:44-71` (`iSigmaGamma = iUGamma + kron(T'T, iV)`,
   `mg0 = iUGamma mGamma + vec_(t,c)(iV Beta T)`, `(t,c)` order with `c` fastest),
   `updateEta.py:106-144` (`Eta@Lambda` predictor; `modelSpatialFull`'s `iWs`
   block-diagonal over factors), `updateAlpha.py:34-59`
   (`log p(a|Eta_h) = log alphapw[a,1] - 0.5 detWg[a] - 0.5 Eta_h' iWg[a] Eta_h`),
   `updateSigma.py:48` (sigma pinned for probit).
3. Wrote and ran **my own** verification code, independent of every tester's,
   for the five facts this round actually turns on.

Judge-side scripts (kept, per this project's keep-the-script convention):

- `examples/run_dynamic_discovery_round1_judge_reverification.py` — exactness
  re-derivations.
- `examples/run_dynamic_discovery_round1_judge_noise_floor.py` — **new this
  pass**: the null distribution of the round's own efficiency and correctness
  statistics.

Real measured judge output:

| Judge check | Result | Bearing |
|---|---|---|
| Haar orbit conditional shape `D/2` vs `(D+1)/2`, toy `N(0,I_D)`, M=400k | `D/2`: mean 8.9996 / var 17.99 vs targets 9 / 18, KS p=**0.424**; `(D+1)/2`: mean 9.9963, KS p=**0** | Haar PX-DA's math and its implementation are correct |
| MGP slot-swap `log_alpha` vs my own from-scratch `log_joint`, 300 states x all pairs | max abs error **7.28e-12** | Slot-swap acceptance ratio is exactly right |
| Shrinkage three-way exact-Gibbs conditional, one move applied to M=400k **exact** target draws | max \|z\| = **0.63**; deliberately-wrong shape control gives \|z\| = **285** | Shrinkage move is exact, and the test has power |
| ASIS `Plik`/`blik` vs brute-force per-observation construction; the `a=0` identity | **7.1e-15** / **5.3e-15**; `a=0` reproduces `updateGammaV`'s `iSigmaGamma` to **0.0**, `mg0` to **8.9e-16** | ASIS's algebra is correct; its Gate-0 flag is **not** a derivation bug |
| Is the slot-swap test's monitored functional invariant under the move? | script's `G = Λ Λᵀ` upper triangle changes by **2.29** under a swap and **5.63** under the inert sign-flip; pre-registered `Ω = Λᵀ Λ` changes by **4.4e-16** and **0.0** | **Decisive — overturns the only "pass" in the round** |
| ESS inflation from the inert sign-flip on the monitored functional, 2000 series | median ESS **13.2 → 300** (saturates at n) at ESS/n=0.03, **x22.8** | Mechanism of the artifact, measured |
| End-to-end simulation of that artifact, exact slot-swap statistic | inert-arm ratio median **1.897**, 5th-95th **[1.375, 2.704]** | Reproduces the test's measured inert arm (1.710) and its real arm (2.063) |
| Null spread of `median_R [ min_k ESS_B / min_k ESS_A ]`, matched to each test's n/K/R | slot-swap config: median 1.006, 95th **1.246**, P(≥1.5)=**0.003**; Haar per-scalar config: 95th **1.588**, P(≥1.5)=**0.087** | Replicate noise alone does *not* explain 1.71x — the artifact does |
| False-positive rate of the `3 x combined-MCSE` correctness gate | N=3/K=20 → **0.556**; N=5/K=33 → **0.435**; N=5/K=8 → 0.129; N=10/K=20 → 0.144 | A "correctness failure" at N=3-5 is uninformative |
| False-positive rate of the `sd_ratio ∈ [0.90, 1.10]` correctness gate (ASIS Gate 0), N=5, K=6 | ESS≈15 → **0.758**; ESS≈30 → **0.402**; ESS≈60 → 0.084; at ±25% → 0.000 | The band is tighter than the SD estimator's own noise |

---

## Result 1 (#17): Haar PX-DA Probit Scale Expansion — exact, nearly free, falsified on efficiency

Script: `examples/run_haar_px_da_probit_scale_expansion_parameter_expanded_data_augmentation_on_the_albert_chib_z_block__cheap_test.py`
Raw data: `examples/haar_px_da_probit_scale_expansion_cheap_test_results.json`

**Claim.** `G = (R_{>0}, ×)` acts by `T_g: Z→gZ, Beta→gBeta, Gamma→gGamma,
Eta_r→gEta_r`, with `Lambda, V, Psi, Delta, AlphaInd, sigma` fixed. The probit
likelihood observes only `sign(Z)` and is exactly invariant; every remaining
term is exactly quadratic in `g` with zero linear term; the Jacobian is `g^D`
with `D = n_obs + nc*ns + nc*nt + sum_r np_r*nf_r`.

**Exactness: CONFIRMED.** Under the left-Haar measure `dg/g` on `(R_{>0}, ×)`,
`p(g) ∝ g^(D-1) exp(-S_tot g²/2)`, and `w = g²` gives
`g² ~ Gamma(D/2, S_tot/2)` — **not** `Gamma((D+1)/2, ·)`, which is the Lebesgue
answer and biases the stationary distribution outward by exactly one degree of
freedom. The proposer caught this error in their own assigned angle and
implemented `D/2` (script line 256). I re-derived it independently and
confirmed numerically: at `D=9`, shape `D/2` reproduces `chi²_9` (KS p=0.424),
shape `(D+1)/2` gives mean 9.996 vs target 9 (KS p=0). Verified in code that
`sigma` is pinned for probit (`updateSigma.py:48` updates only
`distr[:,1]==1` columns), so `iD = Yo` exactly and the augmentation term
carries no hidden `g`-dependence.

**Result.** T1 (correctness) **passed** on all four tracked scalars.
T4 (wall-clock) **passed**: sec/sweep ratio 1.032 against a 1.10 cap — the move
genuinely is nearly free. T2 **failed**: median ESS/sec ratios were
q1=1.359, q2=0.924, q3=1.223, q4=1.503, i.e. only 1 of 4 scalars cleared the
1.50x bar against a required 2 of 4.

**Is T2's bar calibrated?** Yes, and this is the one efficiency bar in the
round that is. My measured null for the Haar per-scalar configuration
(n=400, K=1, R=5) gives P(a given scalar ≥ 1.5) = 0.087, hence
P(≥2 of 4 by chance) ≈ 0.040. T2 is a real 4%-level test and it genuinely
failed.

**Diagnosis, and it is the proposer's own pre-registered one.** The measured
`R = sd_marginal(q1) * sqrt(2D)` was 3.67 (per-replicate 2.70-6.07), i.e.
`R >> 1`: the exact Haar conditional does *not* single-step-refresh the orbit
coordinate, because all four prior-bearing blocks (`Z, Beta, Gamma, Eta`) sit
in the orbit, forcing `S_tot ≈ D` and `sd(log g) ≈ 1/sqrt(2D)` — 4.3% at this
scale and ~0.3% at production `ny*ns ~ 1e5`. **The ceiling is structural and
shrinks with model size.** Control C2 (exact Haar vs a cost-matched random-walk
MH on the same orbit) was SUPPORTED (ESJD ratio 1.92, ESS/sec ratio 2.20,
placebo acceptance 0.70), so the closed-form conditional does beat a naive
perturbation of the same direction — but against a weak baseline, not against
the classical sweep.

**My judgment: falsified, cleanly, with a reusable diagnosis.** `R >> 1` is the
generalizable signature to check *before* investing in any future group-move
proposal: if every prior-bearing block is inside the orbit, the orbit
coordinate is already nearly refreshed by the priors and there is no ridge to
exploit.

**Caveat recorded:** the tester observed that re-running this
deterministically-seeded script produced materially different ESS/sec ratios
(q2 = 0.724 vs 0.924; T2/T3 pass-fail flipping), implicating TF op-level
nondeterminism (`parameterized_truncated_normal`). I could not re-verify that
within this pass. Note, however, that a 0.72-vs-0.92 difference sits well
inside the measured null spread for this configuration (5th-97.5th percentile
0.627-1.702), so the discrepancy does not by itself require a nondeterminism
explanation — though nondeterminism under fixed seeds would be a separate,
real defect worth confirming.

---

## Result 2 (#18): Whitened Spatial-Range Jump — exact, cheap, falsified on its own GATE 3

Script: `examples/run_whitened_spatial_range_jump_non_centered_joint_alphaind_h_eta_h_move_over_the_alpha_grid__cheap_test.py`
Raw data: `examples/whitened_alpha_jump_cheap_test_results.json`

**Claim.** With `C_a = chol(iWg[a])` (already stored as `LiWg` by
`import_utils.py:136` and currently used only by `updateHMC`), set
`L_a = C_a^{-T}`, so `L_a L_a' = (C_a C_a')^{-1} = iWg[a]^{-1} = W(a)`.
Whitening `z = L_a^{-1} Eta[:,h]` makes the GP prior's quadratic form `z'z`
*independent of a*, and the change-of-variables Jacobian `|L_a| = |W_a|^{1/2}`
exactly cancels the `|W_a|^{-1/2}` prior normalizer. Everything coupling `a` to
the field is pushed into the likelihood.

**Exactness: CONFIRMED.** Both identities are immediate and I re-derived them
by hand; the test's GATE 0 verified them against the *real compiled*
`iWg`/`detWg` of the model (not a synthetic stand-in): `|L'iWg L - I| = 3.1e-15`,
`|2 Σ log diag L - detWg| = 7.1e-15`, round-trip 5.8e-16, and the
Jacobian-vs-prior cancellation itself at **5.3e-15**, against 1e-10 bars.
`cond(W)` max 98.2.

**A real bug in the angle, found and fixed by the tester — I confirm the fix.**
The angle's shorthand "`g_u` = `updateEta`'s `mu0[:,h]`" is false for `nf ≥ 2`:
`mu0[:,h]` is the *joint* draw's sufficient statistic, not the single-factor
conditional's linear coefficient. The correct coefficient carries a
cross-factor term, `g_u = mu0[u,h] - Σ_{g≠h} LamInvSigLam[h,g] Eta[u,g]`, which
the script implements (line 430: `g = mu0[:,h] - c01 * Eta[:,other]`). I
verified this against the Gaussian partitioned-conditional form by hand. This
matters: the prior partial record closed this angle *by inspection* on exactly
this bug. With the bug fixed, the angle deserved — and got — a real run.

**Result.** The precondition check confirmed the test was informative (baseline
ESS/sweep for `min_h r_eff(AlphaInd[h])` = 0.129, under the 0.2 bar). GATE 3 is
**falsified on its own primary falsification condition**: median `R_s` =
**1.327**, below the 1.5 falsification line (a pass needed ≥ 2.0). The
Wilcoxon arm of the gate also "failed" (one-sided p = 0.375 against p < 0.05),
but **that half of the gate was structurally unreachable** at the N = 3 seeds
actually run: the smallest attainable one-sided signed-rank p at n = 3 is
1/2³ = 0.125. The proposal specified 8 seeds (minimum 6, explicitly so that
p = 1/64 < 0.05 would be attainable); the tester cut to 3 for speed and
documented the cut. So only the median condition carries information here — and
it falsifies on its own. GATE 4's ESS/sec sub-bar also
failed (1.26 vs ≥1.6), though wall-clock overhead was fine (1.03x vs a 1.30
cap). Per-seed `R_s` was [1.327, 2.080, 0.309] — a 6.7x spread across three
seeds, consistent with "no robust effect detected" rather than a consistent
negative.

**The `fresh-z` control arm (A4) is not exact — I confirm the tester's call,
having first talked myself out of it.** An MH *version* of fresh-z would be
exact: proposing `e' ~ N(0, W_{a'})` makes the prior terms cancel against the
proposal density, leaving the identical `(w_{a'} lik')/(w_a lik)` ratio. But the
script implements the **Gibbs** variant — always accept, drawing `a'` from the
exact non-centered categorical (line 439) with no accept/reject. Replacing `z`
by a draw from `N(0,I)` substitutes `z`'s *prior* for its data-reweighted
conditional, so the kernel's stationary law is `∝ N(z;0,I)·π̃(a|z) ≠ π̃`. A4's
headline 7.14x is therefore a **wrong-target** artifact — it mixes faster
because it is sampling a prior-tilted distribution. GATE 5a cannot be read as
mechanism evidence in either direction.

**My judgment: falsified on its own terms at the mechanism's most favourable
dose.** The exactness machinery is sound and the move is cheap; it simply did
not deliver the claimed ≥2x at this scale. GATE 1 (TV vs a closed-form
reference) was inconclusive rather than failing — neither the trusted REF chain
(TV 0.0568) nor NEW (TV 0.0446) met the literal TV<0.02 bar at the reduced
4000-iteration chain length, and NEW tracked the closed-form truth at least as
well as REF. The three-dose monotonicity control (GATE 5c) and the local-MH arm
were not run.

---

## Result 3 (#19): Shrinkage-Absorbed Scale Move — exact math, test VOID by its own control

Script: `examples/run_shrinkage_absorbed_scale_move_three_way_eta_h_lambda_h_psi_h_rescaling_exploiting_the_mgp_local_shrinkage_degeneracy__cheap_test.py`
Raw data: console log only (the script crashed on `json.dump` of a `np.bool_`
*after* printing every gate; full output preserved at
`…/scratchpad/shrinkage_test_run2.log`). **The crash is a serialization bug
after all computation completed, not a failed run.**

**Claim.** For `c = e^t > 0`, `T_c: Eta[:,h] → c^{-1}Eta[:,h]`,
`Lambda[h,:] → c·Lambda[h,:]`, `Psi[h,:] → c^{-2}Psi[h,:]`, with `Delta`/`tau`
held fixed. The likelihood is invariant (the rank-1 outer product
`Eta[:,h] ⊗ Lambda[h,:]` is preserved) **and** the Lambda-prior quadratic
`Σ_j Psi[h,j] tau_h Lambda[h,j]²` is invariant (the `c^{-2}` on `Psi` cancels
the `c²` on `Lambda²`).

**Exactness: CONFIRMED, independently, twice.** I re-derived the collapse by
hand:

| term | contribution |
|---|---|
| likelihood | 0 |
| Eta spatial prior | `-0.5(c^{-2}-1)·A_h` |
| Lambda prior quadratic | 0 |
| **Lambda prior log-normalizer** `0.5 Σ_j log(Psi[h,j] tau_h)` | **`-n_species·t`** |
| Psi prior shape `(nu/2-1) Σ_j log Psi` | `-(nu-2)·n_species·t` |
| Psi prior rate | `-(nu/2)(c^{-2}-1)·S_h` |
| Jacobian `c^{-n_sites}·c^{+n_species}·c^{-2n_species}` | `-(n_sites+n_species)·t` |

The `t`-linear terms sum to exactly `-(n_sites + nu·n_species) =: -m_h` and the
`(c^{-2}-1)` terms to `-0.5(A_h + nu·S_h) =: -0.5 K_h`, giving
`log π(t) = -0.5 e^{-2t} K_h - m_h t`, i.e. with `u = e^{-2t}`,
**`u ~ Gamma(m_h/2, K_h/2)`** — an exact Gibbs draw, acceptance 1, no tuning
constant. The bolded row is the term the angle as handed to the prover omitted;
the prover found it, reported it, and escalated to the Gibbs form. The script
implements the Gibbs form correctly (lines 310-320: `u = rng.gamma(m_h/2,
2.0/K_h)`, `g = sqrt(u)`, `Eta *= g`, `Lambda /= g`, `Psi *= g²`).

My own invariance test — M=400,000 draws taken **exactly** from the local
target, one move applied, four statistics compared with combined MCSE — gives
**max |z| = 0.63**, with a deliberately-wrong-shape control at **|z| = 285** to
prove the test has power.

**Result, and I overturn the tester's framing on two counts.**

*Gate 1 ("correctness FAIL") is a false positive, not a bug.* The measured
violation was **1 scalar out of 20**, at `|diff| = 0.3336` against a tolerance
of `0.3229` — a **3.3% overshoot of a 3σ bar**, with `N = 3` replicates, i.e.
an MCSE estimated from 2 degrees of freedom. I measured the false-positive rate
of exactly this gate: **P(≥1 violation | sampler correct) = 0.556.** A gate that
fires on a correct sampler more than half the time is not evidence of anything.
Combined with the independent exactness confirmation above, I rule the Gate-1
failure a test-design artifact. The tester flagged this possibility honestly and
declined to resolve it; I am resolving it.

*Gate 2 is the real verdict, and it VOIDS the test.* The overhead-null arm C' —
which performs the full `A_h`/`S_h`/Gamma-draw arithmetic and then sets `g := 1`,
so it is **distributionally identical to arm B by construction** — measured
min-ESS/sec of 0.2016 against B's 0.1345, a ratio of **1.4988**, against a
pre-registered band of [0.97, 1.03]. The proposal pre-registered: *"if C' alone
shows ≥ 1.10x B, the harness is confounded … NO number from this test may be
trusted; the whole test is void."* By the proposal's own rule, Gate 3's nominal
PASS (geometric mean 1.5655, 2/3 replicates ≥ 1.05) **cannot be read**.

The wall-clock half of that anomaly is unambiguous: `wall_B = 40.42s`,
`wall_C' = 30.55s`. **C' does strictly more arithmetic than B and ran 24%
faster.** That is a timing-measurement failure. The machine was on battery
during the run (confirmed `pmset -g batt` → discharging) with concurrent
sibling cheap-tests on an 8-core laptop.

**What is genuinely encouraging, and must not be laundered into a win.** Both
mechanism controls moved in the predicted direction: Gate 4a (nu=50, which
collapses Psi to 1 and should make the move a no-op) gave a C/B ratio of
**0.784** against a ≤1.05 pass bar, and Gate 4c (dose-response) gave
**0.577 at lambda_scale 0.4** (predicted ≤1.0 — the move is *supposed* to lose
there, per the conserved-budget identity `E[B_h|Λ] + nu·E[S_h|Λ] = (nu+1)·n_species`)
rising monotonically to **1.566 at 2.5**. Two independent, self-incriminating
mechanism predictions both held. But they are ratios computed on the same
contaminated apparatus that scored an inert arm at 1.50, so they are
*suggestive and unadjudicable*, not support. Gate 5 also showed arm D (three-way
alone, no Lie-Jump) ≥ arm C, contradicting the proposal's own
complement-not-replacement framing.

**My judgment: NOT survived, but NOT closed.** Exact math independently
confirmed; cost structurally negligible (`~6/(nf² n_sites)` of a single `updateEta`
Cholesky); test void by its own Control 3; correctness "failure" a false
positive. **This is the round's strongest unresolved lead and the round-2
priority** — see Decision.

---

## Result 4 (#20): Gamma-Beta ASIS Interweaving — exact, falsified on control validity and its own sham

Script: `examples/run_gamma_beta_asis_interweaving_centered_non_centered_interweaving_of_the_trait_level_hierarchical_regression__cheap_test.py`
Raw data: `examples/gamma_beta_asis_cheap_test_results.json`

**Claim.** `updateGammaV` draws `Gamma | Beta, V, T` — the data enter *only*
through `Beta`, which is the centered (sufficient) augmentation. The ancillary
augmentation `E = Beta - Gamma@T'` gives a second exact Gaussian conditional in
which `Gamma` enters the likelihood linearly through `X@(Gamma T')`. Interweave
the two (Yu & Meng ASIS). The map `(Gamma, Beta) → (Gamma, E)` is a linear
block-triangular shear with `|det J| = 1`.

**Exactness: CONFIRMED.** I verified against the live code that
`updateGammaV.py:60-61` contains no `Z`, `X`, or `iD` (so it genuinely is the CP
conditional), and that the `(t,c)` vectorization with `c` fastest matches line
71's `reshape([nt,nc])`-then-transpose. The NCP precision and linear term,
`Plik[(t,c),(t',c')] = Σ_j T[j,t]T[j,t'](X'diag(iD[:,j])X)[c,c']` and
`blik = X'(iD∘S)T`, reproduce a brute-force per-observation construction from
regressors `a_{(i,j),(t,c)} = X[i,c]T[j,t]` to **7.1e-15 / 5.3e-15**, and the
`a=0` member of the partial-non-centering family reproduces `updateGammaV`'s own
`iSigmaGamma` to **0.0** and `mg0` to **8.9e-16**.

**Result** (from the fresh rerun on disk, which supersedes the tester's
hand-transcribed earlier numbers):

- `k_hat_A` = **0.6285** against a GATE-1 requirement of **≤ 0.35**. The
  strong-shrinkage configuration never reached the regime the mechanism needs.
  Per the proposal's own rule: *"NO mechanism verdict in either direction;
  re-tune `beta_scale`/`ns` and rerun."*
- `frac_log_gain_reproduced_by_sham` = **1.0186**. The `a=0` sham — which I have
  confirmed is a *bit-identical* redraw from the same centered conditional,
  leaving `Beta` unchanged — reproduced **102%** of the real arm's log-gain,
  against a pre-registered falsification bar of ≥50%. Threshold 4: **mechanism
  FALSIFIED**.
- Primary efficiency 1.363x against a 3.0x bar (per-replicate
  [1.428, 2.366, 0.685, 1.363, 1.221], range includes 1.0). Threshold 3
  (dose-response, Config B) also failed, at 0.815 against a [0.85, 1.25] band.
- Gate 0 ("correctness") failed — but **not** on any mean comparison. All eight
  `|diff| vs 2·combined-MCSE` checks passed. The two violations are on the
  **posterior-SD-ratio band** `sd_ratio ∈ [0.90, 1.10]`: `Gamma[1,0]` gave
  **1.135** (ASIS) and **1.104** (**the sham**). The sham is a bit-identical
  redraw from the same conditional, so that second violation is in-run proof
  the gate is miscalibrated, needing no simulation. I measured its null firing
  rate anyway: at N=5 over K=6 checks, **P(≥1 violation | correct) = 0.40-0.76**
  depending on mixing, because a ±10% band is tighter than the relative
  standard error of an SD estimated from a chain with ESS ≈ 15-30
  (≈ `1/sqrt(2·ESS·N)` per arm). Widening the band to ±25% drops the rate to
  0.000. **Gate 0 is not evidence of a derivation bug**, and the script's own
  verdict string ("derivation bug, re-derive Prec/lin and (t,c) ordering") is
  wrong — I verified that algebra to 7.1e-15.
- Wall-clock: base 35.27s, ASIS 32.85s, **sham 27.23s**. The sham does strictly
  more work than the baseline and ran 23% faster. Same timing failure as
  Result 3. The tester's earlier run under load average ~62 showed a 14.6x
  spread on the same comparison.

**My judgment: falsified, on Gate 1 and Threshold 4 — not on Gate 0.** Unlike
Result 3, this proposal fails on a gate that is *not* an apparatus artifact:
`k_hat` is computed from the chain's own sufficient statistics and does not
depend on wall-clock or on any ESS estimate at all. The configuration simply
did not span the mechanism axis, and the proposal's own rule then forbids a
mechanism verdict. The sham result independently kills the mechanism claim
(subject to the caveat that it, too, rides on the contaminated wall-clock). The
underlying ASIS algebra is correct and remains available for a
properly-configured retry.

---

## Result 5 (#21): MGP Factor-Slot Transposition — exact, nearly free, and its only "pass" is VOID

Script: `examples/run_mgp_factor_slot_transposition_discrete_swap_move_over_the_non_exchangeable_shrinkage_ordering__cheap_test.py`
Raw data: `examples/slot_swap_cheap_test_results.json`

**Claim.** `tau = cumprod(Delta,0)` makes the factor slots strictly
non-exchangeable; no updater ever moves content between slots. The deterministic
involution swapping slots `h, h'` across *all four* slot-indexed tensors
(`Eta[:,h]`, `Lambda[h,:]`, `Psi[h,:]`, `AlphaInd[h]`) while leaving `Delta` in
place leaves the likelihood, the Eta prior (because `AlphaInd` travels with its
column), the `AlphaInd` prior (iid across slots) and the `Psi` prior (iid)
invariant, and has `|det J| = 1`. Only the `tau`-reweighting of the Lambda prior
quadratic survives:
`log α = -0.5(tau_h - tau_h')(S_h' - S_h)`, `S_k = Σ_j Psi[k,j] Lambda[k,j]²`.

**Exactness: CONFIRMED.** My own from-scratch `log_joint` (summing the Lambda
prior *including both* the `0.5 log Psi` and `0.5 log tau_h` normalizers, the
Psi and Delta Gamma priors, and the per-column Eta/`AlphaInd` terms with
`-0.5 detWg[AlphaInd[h]]`) agrees with the closed form to **7.28e-12** over 300
random states × all pairs. The script's in-run Step 0, against the *real
compiled model*, gives **7.39e-13** (spatial_full) and **6.82e-13** (iid). The
`0.5·log(tau_h)` normalizer genuinely cancels — but only because every slot
holds the same number of loadings, which is worth stating explicitly since a
careless derivation drops it. Cost is real and tiny: 0.82% measured sweep
overhead, acceptance rate 31.9%.

**And yet I overturn the "pass".** The script's Stage-2 metric is
`omega_upper_tri(Lambda)`, which computes **`G = Lambda @ Lambda.T`** — the
`nf × nf` factor-space Gram — not the pre-registered **`Ω = Lambda.T @ Lambda`**.
Its own in-code comment asserts `G` is *"permutation-invariant under joint swap
of row pairs"*. **That assertion is false.** Measured:

| functional | change under the swap | change under the inert sign-flip control |
|---|---|---|
| script's `G = Λ Λᵀ` upper triangle | **2.29** | **5.63** |
| pre-registered `Ω = Λᵀ Λ` | 4.4e-16 | **0.0** |

A swap permutes `G`'s rows *and* columns, so its upper-triangle entries are
shuffled among themselves. Worse, the null control — a sign flip of rows `h, h'`
for a uniformly random pair, whose log-ratio is identically 0 by evenness and
which is therefore *provably inert* — flips the sign of `G[a,b]` whenever
exactly one of `a,b` is in the flipped pair. For `nf = 3` that means **every
off-diagonal entry flips with probability 2/3 per sweep**, giving the sign
process lag-1 correlation `1·(1/3) + (-1)·(2/3) = -1/3`. Multiplying a slow
series by a strongly anti-correlated sign process **whitens it**.

I measured the consequence: at ESS/n = 0.03, median ESS goes from **13.2 to
300** — saturating at the series length — a **22.8x inflation**, with zero
change to the chain's law. Simulating the full end-to-end statistic (the inert
move whitening the 3 slowest of 30 monitored functionals, min over functionals,
median over 5 replicates) gives **median 1.897, 5th-95th [1.375, 2.704]**.

The test measured **1.710** for its inert arm and **2.063** for the real swap
arm. **Both sit inside the artifact's own distribution.** The real move
permutes the same off-diagonals at a 32%-per-sweep dose, which is the same
artifact class at a lower dose — so the two arms are not separable and no
attribution is possible.

For contrast, replicate noise alone does *not* explain this: my measured null
for the slot-swap configuration (n=300, K=30, R=5) has median 1.006, 95th
percentile 1.246, and **P(statistic ≥ 1.5) = 0.003**.

**My judgment: the Stage-2 pass is void and the proposal does not survive.**
Had the pre-registered `Ω = Λᵀ Λ` been used, both moves would have left it
*exactly* invariant (4.4e-16 and 0.0) and the artifact would not exist. The
exact-Metropolis machinery — the involution, the `|J| = 1` argument, the
`O(ns + np)` cost, and the correctly-identified Hastings caveat for
state-dependent pair selection — is correct and reusable; the efficiency claim
is not evidence.

---

## What this round adds to the project's understanding

**Ledger: 5 new entries (#17-#21), bringing the line to 21 negative/falsified
results against the same 3 validated positives** (Lie-Jump, its CMA-ES policy
upgrade, Intercept-Sweep). Five previously-untouched choice-points were
covered for the first time: the Albert-Chib `Z` *orbit* (as opposed to its
conditional — failure #12 was a collapsing attempt), the discrete spatial-range
index `AlphaInd`, the MGP local-shrinkage `Psi` block, the trait-level
`updateGammaV` hierarchy, and the factor-slot labelling of the `tau` ladder.
None was closed for a mathematical reason — this is the first round in which
*every* tested mechanism's exactness survived independent re-derivation.

### Lesson 1 (new, strongest): a symmetry move must be scored on a functional *numerically verified* invariant under it

A relabeling, permutation, sign, or rotation move will **whiten any monitored
functional that is not invariant under the relabeling it performs**, inflating
that functional's ESS by an order of magnitude (measured: **x22.8**, 13.2 → 300)
with no change whatsoever to the chain's law. This is a reward-hacking surface
that exists *even when the move itself is exactly correct*, and it is most
dangerous for exactly the class of move that has produced this project's only
wins — group/invariance moves — because the functional one naturally reaches
for is often the one the group acts on. **Standing requirement: before any
efficiency run, assert `max|f(x) - f(T x)| < 1e-12` for every monitored
functional `f` and every move `T` in the arm set, including the control arms.**
A comment asserting invariance is not a check; the slot-swap script carried
such a comment and it was false.

### Lesson 2 (new): the inert-control arm *is* the noise floor, and must gate the headline number

Three of this round's five proposals shipped a provably-inert control; all
three inert arms scored **1.37x-1.71x**, at or above every real effect the
round produced. A proposal that had *not* shipped one would have reported a
false positive — the slot-swap test's nominal `overall_survives: true` is
exactly that, caught only by its own B5 arm. **Standing requirement: every
efficiency test carries an arm that is distributionally identical to the
baseline by construction (full arithmetic, result discarded; or a
zero-log-ratio always-accepted move), and no claimed effect smaller than that
arm's measured ratio may be reported.**

### Lesson 3 (new, and it CORRECTS the prior partial record)

The earlier partial round-1 record attributed the slot-swap inert arm's 1.71x
to *"N=5-replicate noise alone"* and concluded that this project's 1.25x-1.5x
bars are not real falsification criteria. **That attribution is wrong, and the
conclusion drawn from it is too pessimistic.** Measured null spreads, matched
to each test's own `n`, `K`, `R`:

| configuration | null median | 95th pct | P(≥1.25) | P(≥1.5) |
|---|---|---|---|---|
| n=300, K=30, R=5 (slot-swap) | 1.006 | 1.246 | 0.045 | **0.003** |
| n=300, K=14, R=3 (shrinkage) | 1.004 | 1.423 | 0.140 | 0.033 |
| n=900, K=2, R=3 (whitened) | 1.011 | 1.418 | 0.135 | 0.022 |
| n=400, K=1, R=5 (Haar, per-scalar) | 1.015 | 1.588 | 0.203 | **0.087** |

Replicate noise alone could not have produced 1.71x in the slot-swap
configuration (p = 0.003); the artifact of Lesson 1 did, and reproduces it
(median 1.897). The refined, actionable lesson is that **the noise floor depends
sharply on `K`, and taking a `min` over many functionals *stabilizes* the
ratio**: a `min`-over-30 bar at 1.25x is a ~4.5%-level test, while a
*per-scalar* bar at 1.25x is a 20%-level test. Lessons 1 and 2 are the same
failure seen twice; they should not be recorded as three separate causes.

### Lesson 4 (new): the chain-level correctness gates used this round fire on correct samplers 40-76% of the time

Measured false-positive rates under a *correct* sampler, for the two gate shapes
this round actually used:

| gate as run | shape | N | K | P(one flags) | **P(≥1 flag)** |
|---|---|---|---|---|---|
| Shrinkage Gate 1 | 3 × combined MCSE | 3 | 20 | 0.040 | **0.556** |
| slot-swap Stage 1 | 3 × combined MCSE | 5 | 33 | 0.017 | **0.435** |
| Haar T1 | 3 × combined MCSE | 5 | 8 | 0.017 | 0.129 |
| project standard | 3 × combined MCSE | 10 | 20 | 0.008 | 0.144 |
| ASIS Gate 0 | `sd_ratio ∈ [0.90,1.10]` | 5 | 6 | 0.21 (ESS≈15) | **0.758** |
| ASIS Gate 0 | same, ESS≈30 | 5 | 6 | 0.080 | **0.402** |
| ASIS Gate 0 | widened to ±25% | 5 | 6 | 0.000 | 0.000 |

Two distinct miscalibrations. For the **mean** gate, with `N` replicates the
MCSE is estimated from `2(N-1)` degrees of freedom, so a "3σ" bar is really a
`t_{2(N-1)}` bar with much heavier tails, and multiplicity over `K` scalars
finishes the job. For the **SD-ratio** gate, a ±10% band is simply tighter than
the relative standard error of an SD estimated from an autocorrelated chain
(≈ `1/sqrt(2·ESS·N)` per arm, ≈ 8-12% at ESS ≈ 15-30, N = 5) — the gate is
narrower than its own estimator's noise. **Two proposals this round were
reported as correctness failures on gates with 40-76% null firing rates, and in
the ASIS case the provably-no-op sham arm violated the gate too** — which is
in-run proof of miscalibration requiring no simulation at all. The remedy is
not merely more replicates: settle exactness **analytically, against a target
you can draw from exactly** — which is precisely what the Shrinkage move's
Gate 0 (M=400k exact draws, |z| < 3 with a power control at |z| = 285) and the
slot-swap's Step 0 (brute-force `log_joint`, 1e-12) both did successfully, in
seconds, with far more power than any chain comparison. **Reserve chain-level
correctness checks for `N ≥ 10` with an explicit multiplicity correction, and
treat an analytic gate as the primary evidence.**

### Lesson 5 (new, operational): sequential-arm wall-clock on a loaded or battery-powered host is not a measurement

Two independent inert arms this round ran **23-24% faster than baselines they
do strictly more work than** (ASIS sham 27.23s vs base 35.27s; Shrinkage C'
30.55s vs B 40.42s), and an earlier ASIS run under load average ~62 produced a
**14.6x** spread between algebraically-equal-cost arms. Running arms
sequentially inside one long process aliases thermal/load drift directly onto
arm identity. `ESS/sec` is a product of two noisy quantities; contaminating the
denominator manufactures effects. This extends the existing
`caffeinate -s` + AC-power lesson: **serialize cheap tests (never run siblings
concurrently), confirm AC power, and gate every wall-clock-derived number
behind a blocking timing-sanity arm whose measured cost ratio must land in
[0.97, 1.03].** `[[feedback_check_lumi_before_sizing_local]]` applies directly.

### Lesson 6 (new, mechanism-side): `R >> 1` is a cheap pre-screen for any group-move proposal

For a one-parameter group move, compute `R = sd_marginal(orbit coordinate) /
(the move's own predicted single-step refresh scale)` from a *baseline* chain,
before building anything. `R ≈ 1` means one step refreshes the orbit and a large
gain is plausible; `R >> 1` means the move itself random-walks and the ceiling
is low. Haar PX-DA measured `R = 3.67` and failed exactly as its own
pre-registration predicted, because every prior-bearing block sat inside the
orbit, forcing `sd(log g) ≈ 1/sqrt(2D)` — which *shrinks* as the model grows.
This costs nothing and would have been visible before a line of move code was
written.

## Decision

**No winner. No production change. No escalation to LUMI.**

Round-2 priority, in order:

1. **Re-run Shrinkage-Absorbed Scale Move on a valid apparatus.** It is the only
   angle whose test was *void* rather than negative: exact math independently
   confirmed (|z| = 0.63 at M=400k), cost structurally negligible, and both
   self-incriminating mechanism controls (nu=50 → 0.784; dose-response
   0.577 → 1.566, monotone) moved as predicted. Required changes: `N ≥ 10`
   replicates, serialized execution on an idle AC-powered host or LUMI, a
   blocking timing-sanity arm, a numerically-verified-invariant monitored
   functional set, and an analytic correctness gate in place of the N=3
   MCSE comparison. Also re-examine Gate 5 (arm D ≥ arm C contradicts the
   complement-not-replacement framing).
2. **Re-run MGP Factor-Slot Transposition on `Ω = Λᵀ Λ`.** The move is exact and
   costs 0.82%; only its metric was invalid. This is a one-line fix to a script
   that otherwise works, and the proposal's Stage-0 headroom check already
   confirmed a real pathology to repair (slot content turns over ~10x slower
   than the kill-switch bar).
3. **Re-run Gamma-Beta ASIS with `beta_scale` retuned** (well below 0.02, or `ns`
   raised relative to `ny`) so `k_hat_A ≤ 0.35` is actually reached — this is
   the only gate that failed for a reason the apparatus did not manufacture.
   Also replace the `sd_ratio ∈ [0.90, 1.10]` gate (null firing rate 0.40-0.76
   here) and fix the script's verdict string, which currently reports a
   "derivation bug" the algebra does not have. The sham result must be
   re-measured on a clean host before it can be trusted as a mechanism
   refutation rather than a timing artifact.

Haar PX-DA (#17) and Whitened Spatial-Range Jump (#18) are **closed**: both are
exact and cheap, both were falsified on a bar that *was* informative (Haar's T2
is a genuine 4%-level test; Whitened's median-`R_s` line does not depend on the
unreachable Wilcoxon arm), and both have a specific structural reason not to
pay off — `R >> 1` and a `sd(log g) = 1/sqrt(2D)` that *shrinks* with model
size for the former; no detectable `AlphaInd` mixing gain at the mechanism's
own most favourable dose for the latter. A re-run of Whitened at the
proposal's specified 8 seeds would sharpen the estimate but cannot rescue a
median of 1.33 against a 2.0 bar.

## Explicit non-claims

- **No claim that any of the five moves is incorrect.** All five are exact,
  and I verified each independently by hand and
  by my own code. The two reported "correctness failures" (Shrinkage Gate 1,
  ASIS Gate 0) are false positives of gates with 40-76% null firing rates; in
  the ASIS case a provably-no-op arm violated the same gate.
- **No claim that Shrinkage-Absorbed works.** Its Gate 3 result is void by its
  own Control 3 and must not be cited as 1.57x or as anything else. Its two
  passing mechanism controls are suggestive and unadjudicable, not support.
- **No claim that MGP slot transposition does not work.** Its efficiency is
  *unmeasured*, not measured-and-negative; the artifact makes B2 and B5
  inseparable in both directions.
- **No claim about production behaviour for any of the five.** Everything here
  is eager-mode, 20-30 sites, 8 species, 2-3 factors, 300-1200 sweeps, 3-5
  replicates. This project has measured an eager-to-traced-production dilution
  of ~1.7x before (Intercept-Sweep: 2.84x → 1.64x); none of this round's
  numbers would survive it even if they were valid.
- **No wall-clock number from this round is trustworthy**, including the ones
  that look benign (the slot-swap's 0.82% overhead and the Haar's 1.03x were
  measured per-sweep inside a single loop and are the most credible, but they
  share the host conditions that produced two impossible 23-24% inversions).
- **No claim that TF nondeterminism under fixed seeds is confirmed.** The Haar
  tester reported it; I could not re-verify it in this pass, and the magnitude
  they observed also fits inside the measured null spread.
- **Control C1 for Haar PX-DA (the signal-strength dose-response), GATE 5c and
  the local-MH arm for Whitened, and Gate 4b for Shrinkage were not run.** They
  are untested, not passed.

## Scripts and raw data referenced

- `examples/run_haar_px_da_probit_scale_expansion_parameter_expanded_data_augmentation_on_the_albert_chib_z_block__cheap_test.py`, `examples/haar_px_da_probit_scale_expansion_cheap_test_results.json`
- `examples/run_whitened_spatial_range_jump_non_centered_joint_alphaind_h_eta_h_move_over_the_alpha_grid__cheap_test.py`, `examples/whitened_alpha_jump_cheap_test_results.json`
- `examples/run_shrinkage_absorbed_scale_move_three_way_eta_h_lambda_h_psi_h_rescaling_exploiting_the_mgp_local_shrinkage_degeneracy__cheap_test.py` (console log only; `json.dump` crashes on a `np.bool_` after all gates print — one-line fix needed before the round-2 rerun)
- `examples/run_gamma_beta_asis_interweaving_centered_non_centered_interweaving_of_the_trait_level_hierarchical_regression__cheap_test.py`, `examples/gamma_beta_asis_cheap_test_results.json`
- `examples/run_mgp_factor_slot_transposition_discrete_swap_move_over_the_non_exchangeable_shrinkage_ordering__cheap_test.py`, `examples/slot_swap_cheap_test_results.json`
- Judge-side: `examples/run_dynamic_discovery_round1_judge_reverification.py`, `examples/run_dynamic_discovery_round1_judge_noise_floor.py`
- Production code cross-checked: `hmsc/updaters/updateZ.py`, `updateBetaLambda.py`, `updateGammaV.py`, `updateLambdaPriors.py`, `updateEta.py`, `updateAlpha.py`, `updateSigma.py`, `updateLieJump.py`, `hmsc/gibbs_sampler.py`, `hmsc/utils/export_native_utils.py`, `hmsc/utils/import_utils.py`
