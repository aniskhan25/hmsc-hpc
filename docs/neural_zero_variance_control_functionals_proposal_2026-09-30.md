# Neural Zero-Variance Control Functionals for the Eta/Lambda Block: A Post-Hoc, Sampler-Preserving Efficiency Correction

Status: proposal (tournament winner, aggregate score 17/30 across 3 judges), not yet implemented. Written after a 5-proposal tournament judged independently by 3 reviewers; this document is the base proposal (Neural Zero-Variance Control Functionals, Second-Order, Quadratic-Matched) with specific reinforcements grafted in from the three closest runners-up, each credited inline at the point it is used.

## 0. Framing: what this is and is not

Every prior attempt at a neural HMSC accelerant (8 documented failures, plus a 9th — NIS-HMSC v0.1's Beta-block SNIS collapse — discovered after those 8 were enumerated) tried to either *replace* the Gibbs sampler's generative mechanism (attempts 1-4, 7, 8) or *replace its dynamics* (attempts 5, 6, and this round's GF-mSVGD competitor). This proposal does neither. It leaves `hmsc/updaters/updateEta.py` and `updateBetaLambda.py` completely unmodified — the classical Gibbs kernel is already exact (attempt 5 confirmed this directly) — and instead corrects the *estimator* built from its output, using a neural **zero-variance control functional** (Stein-identity control variate). This is an axis orthogonal to everything tried before: it has no generative identifiability problem because it never generates anything, and no sampling-dynamics problem because it never touches how a draw is produced.

The honest scope: this is a bounded, composable efficiency multiplier (target: 1.5-3x ESS/wall-clock-second) on top of an *already-adequate* sampler, not a fix for the mixing-rate wall that sank attempts 5 and 6 (HMC, 193x short; preconditioned HMC, 1.3x). It should be judged against production Gibbs, not against the unmet HMC bar.

## 1. Core mechanism

At each retained post-burn-in Gibbs sweep $t$, the sampler already computes the exact Gaussian conditional $p(\mathrm{Eta}_t, \mathrm{Lambda}_t \mid \mathrm{rest})$ and, incidentally, everything needed to evaluate its closed-form score

$$s_t = \nabla_{\mathrm{Eta},\mathrm{Lambda}} \log p(\mathrm{Eta}_t, \mathrm{Lambda}_t \mid \mathrm{rest})$$

— the same exact-gradient machinery attempt 5 already built for HMC, reused here for free.

Build a neural (non-conservative) vector field $g_\phi$ and form the generalized Stein/Langevin control variate

$$Sg_\phi(\theta_t) = \operatorname{div}(g_\phi)(\theta_t) + g_\phi(\theta_t) \cdot s_t$$

By Stein's identity, $\mathbb{E}_p[Sg_\phi] = 0$ exactly for **any** $\phi$ — this holds regardless of how well $\phi$ is fit, which is the source of the method's core safety property (see §2). The corrected estimator for the identified functional $f(\Omega_t) = \operatorname{vec}(\mathrm{Lambda}_t^\top \mathrm{Lambda}_t)$ is

$$\hat f_{CV} = \overline{f(\Omega_t)} - \overline{Sg_\phi(\theta_t)}$$

unbiased for any $\phi$, lower-variance than the naive mean whenever $\phi$ is fit well.

### Two-tier gain

**Tier 0 (fallback, and the literal object the cheap test fits):** $g_\phi[:,h] = a_\phi(\text{context}_h, t) \cdot s_t[:,h]$ — one learned scalar gain per factor $h$. Fit in closed form via OLS; no network.

**Tier 1 (the actual neural upgrade, built only if Tier 0 clears the falsification bar):** replace the scalar with an elementwise Hadamard gain $a_\phi(\text{context}_h, j, t) \in \mathbb{R}^{n_\text{species}}$ (Lambda block) / $\mathbb{R}^{n_\text{sites}}$ (Eta block), so $g_\phi[h,j] = a_\phi(\text{context}_h, j, t)\cdot s_t[h,j]$. This is the standard classical-ZV-CV move (first-order linear-in-score trial function to a richer basis), motivated by the fact that $f$ is exactly *quadratic* in Lambda while a scalar-times-score gain is only linear-in-state; it matters concretely because the shrinkage precision $\mathrm{Psi}[h,j]$ is species-specific, not merely factor-specific. Tier 1 is a strict generalization of Tier 0 (recovers it exactly when $a_\phi$ ignores the species/site argument), so it can only help or match, never architecturally regress.

### Context vector

$(\tau[h], \Delta[h], \mathrm{Psi}[h,j]\text{ or }\sum_j \mathrm{Lambda}[h,j]^2, \mathrm{AlphaInd}[h]/\text{level } r, \text{sweep index}, n_\text{sites}, n_\text{species})$ — enriched to cover multi-level random-effect structure so the gain can legitimately differ across levels with different $W_g^{(r)}(\alpha_r)$ structure rather than pretending every factor is exchangeable. **Grafted from HMSC-PFN v2** (this round's per-level, AlphaInd-grouped decomposition) and independently reinforced by **SEC-FM v2**'s emphasis on conditioning on realized $\tau[h]/\mathrm{AlphaInd}[h]$ as the signal that tells a downstream component where the model's shrinkage-order structure actually lives, rather than asking it to rediscover this from samples alone.

## 2. Identifiability

The estimated functional $f(\theta) = \mathrm{Lambda}^\top\mathrm{Lambda}$ is invariant under the full nuisance group under **any** of the three candidate group structures this round's other proposals individually commit to and disagree about (full $O(n_f)$ rotation per SEC-FM's fallback case; the provably-exact $(\mathbb{Z}_2)^{n_f}$ sign group per SEC-FM's generic case; block-$O(k_r)$ per random-effect level per HMSC-PFN and ILRE-v2). This proposal does not need to resolve that disagreement to be valid — it is the only proposal in the tournament with this property, per all three judges' top-pick rationale.

Two further facts hold regardless of orbit structure:

1. Stein's identity requires only that $p(\theta)$ and its score be well-defined smooth objects on their own unconstrained coordinates — not that $\theta$ itself be identified.
2. Equivariance of $g_\phi$ under whichever group is actually operative is preserved **by construction**: $a_\phi$ is a function only of group-invariant summaries ($\tau[h]$, $\Delta[h]$, $\mathrm{Psi}[h,j]$, $\mathrm{AlphaInd}[h]$) — never of signed/raw Lambda or Eta values — and enters only as an elementwise multiplier of the score, never mixing across factor index $h$. This block-diagonal-in-$h$ restriction is required, not a simplification of convenience: under the one symmetry all four other tournament proposals agree is real (independent per-factor sign flip), any off-diagonal coupling $a_\phi(\dots)\cdot s_{h'}$ contaminating $g_h$ would fail to flip sign when factor $h$ alone is sign-flipped. Tier 1's species/site-indexed richness stays strictly inside this required structure, so the upgrade introduces no new identifiability risk.

Boundary-term note: $g_\phi$'s field lives only over the unconstrained Gaussian (Eta, Lambda) block; $\mathrm{Psi}/\Delta/\tau/\mathrm{AlphaInd}$ enter only as conditioning covariates, never as coordinates the field acts on, so no boundary-vanishing assumption is needed on the Gamma-supported blocks.

### An explicit unverified-assumption statement (grafted from ILRE-v2)

ILRE-v2's strongest structural habit, and the thing its own judges cited as the discipline this project most needs, is stating in writing exactly what a method's correctness *doesn't* establish rather than letting a clean-looking result imply more than it proves (this is precisely the gap that made attempt 7's 0.35 correlation misleading). Stated plainly for this method: **unbiasedness of $\hat f_{CV}$ for any $\phi$ is a theorem; a favorable *variance* reduction is not.** A poorly-fit or poorly-chosen $\phi$ still yields a valid but not-necessarily-improved estimator. The method's entire empirical burden is therefore variance/efficiency, not correctness — which is why §4's falsification bar is framed purely in terms of variance-reduction and integrated-autocorrelation-time ratios, never in terms of "does the corrected mean look more plausible," a softer and more gameable signal of exactly the kind that produced attempt 7's illusion.

## 3. Training objective

Two-stage, fit-then-freeze, per-chain (no cross-dataset amortization claimed as a core result):

1. Split $T$ retained post-burn-in sweeps into fit/held-out halves, or (mandatory, not optional — OLS/CV-regression control variates are documented to overfit their fitting segment) $k$-fold cross-fitting.
2. On the fit fold(s): $\phi^* = \arg\min_{\phi,c} \frac{1}{|\text{fit}|}\sum_t \|f(\Omega_t) - Sg_\phi(\theta_t) - c\|^2 + \lambda\|\phi\|^2$, via Adam ($Sg_\phi$ is differentiable in $\phi$ by autodiff through the tiny network and the closed-form score). Fit Tier 0 first (closed-form OLS, seconds); proceed to Tier 1 only if Tier 0 clears the falsification bar in §4.
3. On held-out folds, report:
   - (a) the realized variance-reduction ratio $\mathrm{Var}(f - Sg_{\phi^*})/\mathrm{Var}(f)$ via block bootstrap (sweeps are autocorrelated; naive i.i.d. variance-of-variance is invalid).
   - (b) **critically**, the realized integrated autocorrelation time (IAT) of the corrected series $(f_t - Sg_{\phi^*}(\theta_t))$ versus raw $f_t$ — not just the marginal variance ratio. This is what determines whether the correction actually improves ESS/wall-clock-second under the MCMC CLT ($\sigma^2 = \mathrm{Var}(f) + 2\sum_k \mathrm{Cov}(f_0,f_k)$), rather than only shrinking the $t{=}0$ term while leaving long-range correlation untouched.
4. Report wall-clock overhead of evaluating $g_\phi$ and its divergence per retained sweep, folded honestly into the ESS/wall-clock-second denominator — a control variate that is expensive per sweep can lose on net efficiency even with a favorable variance ratio. **Grafted from GF-mSVGD v2**: that proposal made its efficiency gate (Stage B, measuring wall-clock ESS/sec with a cost breakdown by mechanism) mandatory and immediate after its correctness gate passed, explicitly because attempts 5 and 6 both failed specifically at the efficiency step, not the correctness step, and a method that passes a correctness check and only *later* discovers it is too slow repeats that project's single most expensive mistake. This proposal adopts the same discipline: point 4 here is not an optional follow-up measurement, it runs in the same pass as point 3.
5. Cross-dataset amortization of $a_\phi$ as a pure function of context (in the spirit of HMSC-PFN's meta-training, reusing its simulator infrastructure) is noted as a plausible follow-up once the per-chain version validates, explicitly deferred to avoid this round's largest engineering-lift risk (HMSC-PFN's own risk #5).

## 4. Why this is genuinely different from all 9 prior failures

**1 (independence-MH proposal, 0/4000 then 0/8000 accepted):** no accept/reject step anywhere in this method; there is no proposal/target mismatch to grow exponentially because nothing is proposed.

**2 (joint Gaussian over raw Eta/Lambda, collapsed on rotation):** generates nothing; applied post-hoc to draws the unmodified Gibbs kernel already produced, so there is no generative object to collapse.

**3 (O(2)-orbit-averaged + IWAE, non-finite gradient):** no orbit integral, no importance weights anywhere in this method's loss.

**4 (O(2)-orbit-averaged plain ELBO, 0.156/-0.001 median/p10 despite clean convergence — "converged but learned nothing real"):** this proposal's identifiability handling is explicitly agnostic to which symmetry group is operative (§2) rather than betting on one, and its falsification bar (§5, §3 point 3) is a hard variance/IAT ratio against held-out data, not a training loss that can converge while being substantively empty.

**5/6 (exact/preconditioned HMC, 193x/1.3x short of the ESS/wall-clock-second bar):** both targeted sampling *dynamics* on the funnel-shaped MGP geometry and hit the same wall — a fixed mechanism cannot track a scale ($\tau[h]/\Delta[h]$) that changes sweep to sweep. This method never touches the draw mechanism at all (each conjugate Gibbs draw is exact regardless of current $\tau$ scale); it corrects the *estimator* built from Gibbs output, attacking $\sigma^2 = \mathrm{Var}(f) + 2\sum_k\mathrm{Cov}(f_0,f_k)$ through a mechanism composable with, not competing against, any future mixing-rate fix. The baseline here is production Gibbs, not the unmet HMC bar — this proposal does not claim to close the 193x gap, only to buy a bounded multiplier on top of an already-adequate chain.

**7 (diffusion SBI, plateaued 0.35/0.32, decisively shown to be no closer to the true typical set than random noise):** produces no density and no samples to be an illusion about; its correctness (unbiasedness, §2) is a theorem for any $\phi$, not an aggregate correlation number that could look good while reflecting nothing real.

**8 (direct point regression, 0.106-0.116/0.02-0.06):** not a point estimate with no self-diagnostic — the corrected estimator comes with a mandatory held-out variance-ratio and IAT-ratio report, and is provably unbiased regardless of how well the correction is fit.

**9 (new — NIS-HMSC v0.1's Beta-block SNIS/flow, terminal failure on a *fully identified* block: ESS ratio 0.0005 vs. required ≥0.10, Pareto k-hat 1.265 vs. required ≤0.7, median 95% interval overlap 0.0):** the closest prior failure to this proposal in spirit (a learned correction to a sampling-related quantity), and worth confronting directly rather than leaving unaddressed. **Grafted from ILRE-v2**, whose own judged strength was doing exactly this confrontation point-by-point for its own method: NIS-HMSC's failure mode was a single flow trained once and asked to *directly generate* a full proposal distribution for a fresh context, zero-shot — the same cross-context generative-amortization pattern underlying attempts 2-4/7/8. This proposal's $\phi$ is fit per-chain, on the *same* dataset it is later evaluated on (no fresh-context zero-shot generalization is asked of it at all in the core, non-amortized version of §3), and it is never asked to generate a distribution — only to learn a bounded scalar-or-diagonal gain multiplying an already-exact score. This is a materially easier target and a structurally different failure surface than NIS-HMSC's, though, following ILRE-v2's own discipline, this is stated here as a *hypothesis the held-out gates below are specifically designed to falsify cheaply*, not as a settled mitigation. Any future cross-dataset-amortized version of $a_\phi$ (§3 point 5) would reintroduce exactly NIS-HMSC's risk surface and should be gated with NIS-HMSC's own unrelaxed ESS-ratio/Pareto-k-hat thresholds before being trusted, not a newer or looser bar.

## 5. Cheap first test (run before any network is built)

**Test 0 — pure post-hoc analysis, zero new sampling, reuses data already on disk from attempt 5's 360,000-sweep chains (minutes, no new compute):** compute the empirical integrated autocorrelation time of $f_t = \operatorname{vec}(\mathrm{Lambda}_t^\top\mathrm{Lambda}_t)$ directly from an existing attempt-5 chain, and decompose its sample variance into short-lag (within ~10-50 sweeps) vs. long-lag (hundreds to thousands of sweeps) contributions. If the long-lag component dominates overwhelmingly (e.g. >90% of $\sigma^2$ from correlations beyond lag 500), that is strong prior evidence that a smooth, per-sweep, local control variate is structurally unlikely to remove much of it — this informs how to interpret Test 1 and whether to abandon before fitting anything.

**Test 1 — closed-form OLS on an existing small dataset already used in this project's prior attempts (few hundred sites, handful of species, $n_f{=}2$-$3$):** run the completely unmodified Gibbs sampler for a few thousand post-burn-in sweeps. Fit the Tier-0 degenerate case — one scalar gain per factor, shared across all sweeps — via closed-form OLS on the first half of the chain (seconds, no network, no SGD). Evaluate on the held-out second half, via block bootstrap:
- the realized variance-reduction ratio $\mathrm{Var}(f - aSg)/\mathrm{Var}(f)$, and
- the held-out IAT ratio (not just the marginal variance ratio — see §2's unverified-assumption note and §4's distinction from attempt 5/6's wall-clock failures).

**Falsification:** if Test 0 shows autocorrelation is overwhelmingly long-range, or Test 1's variance-reduction ratio is $\geq{\sim}0.9$ (i.e. negligible reduction), or the IAT ratio shows no material improvement even when the variance ratio looks favorable, the core premise is false and the idea is dropped before any network is built — at a cost of at most a few thousand sweeps of an already-implemented sampler plus an OLS fit.

**Promotion bar to Tier 1** (species/site-indexed neural gain, §1): Test 1 must show a real, reproducible gain of at least 1.5-2x ESS-equivalent on *both* the variance-ratio and IAT-ratio diagnostics — a bar deliberately set above attempt 6's 1.3x achieved with strictly more machinery (a full analytic preconditioned-mass-matrix HMC variant), so that Tier 1 is only built if the cheaper Tier 0 has already demonstrated it is worth doing better.

## 6. Risks and limitations

1. **(Dominant risk, with a direct cheap diagnostic via Test 0, not left implicit.)** If poor ESS/sec is driven by genuine long-range drift in $f$ (the chain traversing the funnel/ridge slowly) rather than sweep-to-sweep conditional noise, a smooth per-sample correction has structurally little to correct against. A control variate can look good on the marginal $\mathrm{Var}(f)$ ratio while doing nothing to the $\mathrm{Cov}(f_0,f_k)$ terms that actually dominate the MCMC CLT asymptotic variance — this is why held-out reporting mandates the IAT ratio as a first-class pass/fail metric, not an afterthought, and why Test 0 is designed to catch this before any fitting is attempted at all.
2. OLS/CV-regression control variates are known to overfit; mitigated by mandatory $k$-fold cross-fitting plus block bootstrap, but this adds implementation discipline that must not be skipped under time pressure.
3. The gain is capped by construction to a fixed, valid chain's constant-factor efficiency — it cannot fix a badly-mixing or biased chain. The honest comparison baseline is production Gibbs, and the payoff (even 1.5-3x) should be reported to the user as a bounded efficiency complement, not a fix for the mixing-rate problem attempts 5/6 diagnosed as the real bottleneck.
4. Functional-specific: $\phi$ must be refit per target quantity of interest ($\Omega$ vs. per-cell predictive probabilities). Tier 1's richer context (AlphaInd/level index, per-species Psi) makes refitting cheap but does not remove the need to refit.
5. Tier 1 multiplies per-sweep evaluation and differentiation cost by roughly $n_\text{species}$ (or $n_\text{sites}$ for the Eta block). §3 point 4 mandates this overhead be folded honestly into the reported ESS/wall-clock-second; a richer gain that wins on variance ratio but loses on net wall-clock would be a false positive for the whole method.
6. The block-diagonal-in-factor restriction on $a_\phi$ (required for sign-equivariance, §2) caps how much cross-factor correlation in $f$'s fluctuation the control variate can ever capture. If a meaningful share of $f$'s variance comes from genuine Eta-Lambda or factor-factor co-fluctuation rather than within-factor noise, this design leaves that portion uncorrected by construction — a ceiling that should be measured (via residual variance after Tier 1 fitting) rather than assumed away.
7. **(Grafted concern from ILRE-v2's risk #1, applied to this method's own future extension.)** The core, per-chain version of this method (§3) has no cross-context amortization and therefore no fresh-context generalization gap to fail on — this is the structural reason it is not simply a repeat of NIS-HMSC's failure (§4, item 9). But the explicitly-deferred cross-dataset-amortized extension of $a_\phi$ (§3 point 5) would reintroduce exactly that risk surface, and per ILRE-v2's own precedent should not be pursued casually; any future version of this work that amortizes $a_\phi$ across datasets must clear NIS-HMSC's own unrelaxed ESS-ratio (≥0.10) and Pareto-k-hat (≤0.7) gates on held-out contexts before being trusted, with no post-hoc threshold relaxation.
8. Sequencing discipline: Test 0 and Test 1 (§5) must both be run, and both must clear their bars, before Tier 1 is built — committing network-training effort ahead of Test 1's promotion bar would repeat the sequencing mistake that made NIS-HMSC's failure expensive to discover (full production training before fixed-validation on fresh contexts) rather than cheap.

## 7. Provenance of grafted ideas

- **From ILRE-v2** (runner-up, score 16): the explicit "what this does and does not prove" discipline applied to identifiability (§2) and to the method's own honest hypothesis-not-mitigation framing relative to NIS-HMSC (§4 item 9); the direct, point-by-point confrontation with NIS-HMSC v0.1 as a 9th, structurally-closest prior failure rather than leaving it undiscussed; the insistence that any future amortized extension be gated on NIS-HMSC's own unrelaxed thresholds rather than a new, possibly laxer bar (§6 item 7).
- **From GF-mSVGD v2** (score 14.5): making the wall-clock efficiency measurement (§3 point 4) mandatory and immediate in the same validation pass as the variance/IAT diagnostics, with cost attributed mechanistically — directly motivated by that proposal's own Stage A/Stage B sequencing, itself motivated by attempts 5 and 6 failing specifically at the efficiency step after passing correctness.
- **From SEC-FM v2** (score 13.8) and **HMSC-PFN v2** (score 7.2): the enriched, level-respecting context vector conditioning $a_\phi$ on $\tau[h]$, $\Delta[h]$, and $\mathrm{AlphaInd}[h]$/level index (§1), so the gain can differ legitimately across random-effect levels with distinct $W_g^{(r)}(\alpha_r)$ structure instead of treating all factors as exchangeable — HMSC-PFN's per-level AlphaInd grouping and SEC-FM's tau/AlphaInd-conditioned architecture independently converged on this same signal being necessary.
