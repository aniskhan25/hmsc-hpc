# Dynamic Adversarial Discovery, Round 2: Winner

## Collapsed Variable-Selection Indicator — Rao-Blackwellize `Beta[covGroup,:]` out of `updateBetaSel`'s Bernoulli conditional

> **Status (2026-10-21): survives independent judge re-verification; authorized
> for one escalation step only (a probit + random-effects cheap test through
> the real sweep), NOT for a production port.** This is the 4th candidate in
> this research line to survive a synthesis-judge re-verification, and the
> first to target a *discrete* model block. Five proposals were tested this
> round; four were falsified or left incomplete against their own
> pre-registered thresholds. The judge's verdict on this one **overturns the
> tester's own "INCONCLUSIVE"** — see "Where I disagree with the tester".

---

## Scope

Round 2 of the dynamic adversarial discovery protocol
(`docs/neural_hmsc_dynamic_adversarial_discovery_prompt_2026-10-11.md`)
generated five angles, all of which reached a real executed cheap test:

| # | Angle | Block | Tester verdict |
|---|---|---|---|
| 22 | MGP Ladder-Shear (exact GIG joint move on adjacent `Delta[h], Delta[h+1]`) | `updateLambdaPriors` | FALSIFIED on efficiency |
| 23 | RRR Bilinear Orbit (exact `GL(ncRRR)` move on `wRRR x BetaRRR`) | `updatewRRR` + `updateBetaLambda` | FALSIFIED on efficiency |
| 24 | Anti-Correlated Over-Relaxation (Adler-reversible AR(1) innovation) | Gaussian draws in `updateEta`/`updateBetaLambda` | BLOCKED at its own exactness gate; no efficiency data |
| 25 | **Collapsed Variable-Selection Indicator** | **`updateBetaSel` + `Beta[covGroup,:]`** | **"INCONCLUSIVE" — overturned below** |
| 26 | Exact Reversible-Jump Birth/Death for `nf` | `updateNf` | INCOMPLETE (1 of 6 gates run) |

This document covers the survivor. The four non-survivors are recorded in
"Falsification ledger, round 2" below with their real measured numbers.

**What the judge independently did**, per Section 4 of the protocol (the
tester's reported verdict was not taken on trust):

1. Re-read `hmsc/updaters/updateBetaSel.py`, `updateBetaLambda.py` and
   `updateGammaV.py` in full, confirming the proposal's description of each
   against live code rather than against its own summary.
2. Re-derived the collapsed Bayes factor by hand against this repo's actual
   conventions (`iV` is a Wishart-sampled **precision**, `updateGammaV:57`;
   `Mu = Gamma @ T'`, `updateBetaLambda:78`; the Lambda prior block stays a
   `LinearOperatorDiag` even under phylogeny, `updateBetaLambda:90,135`).
3. Wrote and ran a **from-scratch verification script that shares no code and
   no algebra with the tester's**, built on a deliberately *different*
   derivation, to answer three questions the tester's design could not:
   `examples/run_dynamic_discovery_round2_judge_reverification.py`.

---

## Result

### The mechanism, restated from live code

`updateBetaSel.py:80-108` draws each selection indicator by masking `Beta`
(`bsMask0/bsMask1` at lines 86-87, applied as `BetaEff = bsMask * Beta` at
88-89) **while holding the `Beta` values themselves fixed**, then softmaxing
two full log-likelihood fields (lines 98-105). This is Kuo-Mallick blocking:
the indicator's two competing likelihoods are evaluated at *one arbitrary
current `Beta`* rather than averaged over `Beta`'s conditional.

The consequence is an absorbing off-state, and it is mechanical. When an
indicator is 0, `Xeff`'s `covGroup` columns are zeroed (lines 113-117), so
`updateBetaLambda`'s `iU = iK + XE' iD XE` (line 97-104) receives zero
likelihood information for that block and returns it to its **conditional
prior**. The next sweep's `updateBetaSel` then asks "turn it back on?" at a
prior draw. The probability a prior draw lands inside the likelihood's
acceptance region falls exponentially in `|covGroup|`.

The move replaces that with a two-stage blocked Gibbs update of the pair
`(BetaSel[i], Beta[C,:])`:

- **Stage 1 (marginalize).** Draw the indicator from its conditional with
  `Beta[C,:]` exactly integrated out. With `C = None`, `Beta[:,j] ~ N(Mu[:,j],
  iV^-1)` independently across species, so with
  `P0 = iV[C,C]`, `m0 = Mu[C,j] - P0^-1 iV[C,-C](Beta[-C,j] - Mu[-C,j])`,
  `r_j = S[:,j] - Xbase[:,-C] BetaEff[-C,j]`, `P_lik = Xc' D_j Xc`,
  `b_lik = Xc'(iD[:,j] * r_j)`, `P1 = P0 + P_lik`, `h = b_lik + P0 m0`:

  ```
  log BF = 0.5 log|P0| - 0.5 log|P1| + 0.5 h' P1^-1 h - 0.5 m0' P0 m0
  ```

- **Stage 2 (condition).** Immediately redraw `Beta[C,:]` from its exact
  Gaussian conditional given the NEW indicator: `N(P1^-1 h, P1^-1)` if 1, the
  conditional prior `N(m0, P0^-1)` if 0.

Since `p(a,b|R) = p(a|R) p(b|a,R)` exactly, this is a plain blocked Gibbs
update — not a trimmed/permuted partially-collapsed sampler whose validity
depends on ordering. **Acceptance is identically 1; there is no MH ratio, no
Jacobian, and nothing to tune.**

### Judge's hand re-derivation: confirmed

I re-derived the integral independently. Writing the likelihood kernel in `b`
as `exp(b'b_lik - 0.5 b'P_lik b)` and the conditional prior as
`|P0|^{1/2}(2π)^{-p/2} exp(-0.5(b-m0)'P0(b-m0))`, the Gaussian integral gives
`|P0|^{1/2}|P1|^{-1/2} exp(0.5 h'P1^-1 h - 0.5 m0'P0 m0)`, and the
`-0.5 r'Dr` and `0.5 Σ log iD` terms (the code's `log_iD05`, line 97) are
identical in both branches and cancel exactly. This reproduces the proposal's
formula term for term, including the detail that the collapsed arm never needs
to form the full `ny x ns` likelihood fields that lines 98-99 build twice per
selection variable. The conditional-prior precision being `iV[C,C]` (not a
Schur complement of a covariance) is correct **because `iV` is a precision
matrix** — confirmed at `updateGammaV.py:57`, where it is drawn from
`WishartTriL`. This is exactly the kind of convention slip that would have
silently broken the move, and it is right.

### Judge's independent numerical verification

The tester's own gates were: a prior-Monte-Carlo check of the Bayes factor
(T1), agreement with the baseline at `|C|=1` (T2), and efficiency measured as
*flip rate* and *start-dependence gap* (T3/T4/T6). Both efficiency metrics are
computed from the very indicator series the move perturbs, and neither has a
known truth. So I built a different instrument.

Freezing `Gamma` and `iV`, with the Gaussian identity link, `iD = 1`, `nr = 0`
and one indicator per species, each species is an independent problem whose
indicator posterior is available in **closed form by a completely different
route** — integrate out *all* of `Beta[:,j]` (not just the `C` block) to get
the `ny`-dimensional Gaussian marginal likelihood:

```
Z[:,j] | s  ~  N(Xs mu_j,  I + Xs Sigma Xs'),    Sigma = iV^-1
P(s=1)      =  q N1 / (q N1 + (1-q) N0)
```

That is a ground truth neither arm can influence. Measured
(`examples/run_dynamic_discovery_round2_judge_reverification.py`, 1500 sweeps,
first 20% discarded, 5 seeds, **real `updateBetaLambda` and `updateBetaSel`**):

| | arm A (real production sweep) | arm B (collapsed move) | ratio |
|---|---|---|---|
| `\|C\|=1` RMSE vs exact | 0.0279 | 0.0102 | **2.74x** (7.5x variance) |
| `\|C\|=6` RMSE vs exact | 0.1446 | 0.0138 | **10.46x** (109x variance) |

Per-seed values, `|C|=6`: arm A `[0.1446, 0.1062, 0.1645, 0.0797, 0.2209]`,
arm B `[0.0138, 0.0140, 0.0160, 0.0097, 0.0079]` — no overlap whatsoever.

Three things follow, and they answer the three questions the tester's design
left open:

1. **The collapsed move targets the correct posterior.** Arm B's estimate sits
   within ~0.01 of an analytically exact value derived by an independent route,
   at both `|C|`. This is a far stronger exactness statement than T2 (agreement
   with the baseline at `|C|=1` only) and it covers `|C|=6`, which is where the
   efficiency claim lives and where T2 was silent.
2. **The gain is not the extra redraw.** Arm C (the real `updateBetaSel`
   followed by the same exact `Beta[C,:]` redraw) comes out **bit-identical** to
   arm A. That is the expected result here and it is *analytic*, not
   statistical: with `Gamma`/`iV` frozen, nothing reads `Beta` between the extra
   redraw and the next sweep's `updateBetaLambda`, which then redraws all of
   `Beta` from its exact conditional — so the extra redraw is a provable no-op.
   The entire A-vs-B difference is therefore attributable to the collapsing and
   to nothing else. This is a stronger mechanism isolation than the tester's own
   arm C, which could only bound the redraw's contribution empirically.
3. **The dose-response holds.** 7.5x variance reduction at `|C|=1` rising to
   109x at `|C|=6` — steeply increasing in `|C|`, as the exponential-in-`|C|`
   prior-draw argument predicts.

### Tester's own measured numbers (reproduced here for the record)

Script:
`examples/run_collapsed_variable_selection_indicator_rao_blackwellize_beta_s_selected_rows_out_of_updatebetasel_s_bernoulli_conditional_then_redraw_them_partially_collapsed_gibbs__cheap_test.py`
(R=8 replicates x 200 sweeps, `|C|` in {1,6}, four arms, real unmodified
`updateBetaLambda`/`updateBetaSel`/`updateGammaV`):

- **T1 exactness** (closed form vs independent K=2e6 prior-MC, 10 harvested
  states, 3x-MC-SE criterion): PASS, worst `|diff|/SE` = 2.23 (`|C|=1`), 2.20
  (`|C|=6`).
- **T2 correctness at `|C|=1`**: PASS. `P_hat_A = 0.587(se 0.033)`,
  `P_hat_B = 0.570(se 0.032)`, `|diff| = 0.017` vs `2 x` combined SE `= 0.093`.
- **T3 efficiency at `|C|=6`**: PASS with wide margin. Start-dependence gap
  `A = 0.89`, `B = 0.036`, `C = 0.90`; flip rate `A = 0.004`, `B = 0.105`,
  `C = 0.011` per sweep per species → `flip_B/flip_A = 25.8x` (bar 5x),
  `flip_B/flip_C = 9.6x` (bar 3x).
- **T4 mechanism control at `|C|=1`**: PASS. `flip_B/flip_A = 1.49`,
  `flip_B/flip_D = 1.57`, both inside `[0.8, 1.6]`.
- **T7 cost at `|C|=6`**: PASS. median s/sweep `B/A = 0.82x` — the collapsed
  move measured **cheaper** than the baseline it replaces, against a 1.5x
  ceiling and a 1.03-1.13x prediction.
- **T6 noise floor**: PASS at `|C|=6` (`flip_D/flip_A = 0.92`,
  `gap_D/gap_A = 1.04`); VIOLATED at `|C|=1` (`gap_D/gap_A = 0.57`).
- **T5 monotonicity**: NOT TESTED (only two `|C|` values measured).
- **T0 timing sanity**: OK at `|C|=6`; violated at `|C|=1` by <1%
  (24.35ms vs 24.54ms) — sub-millisecond host jitter.

---

## Interpretation

### Where I disagree with the tester, and why

The tester reported **"INCONCLUSIVE"** because the proposal's own verdict rule
required T6 (the inert-arm noise floor) to hold *"at EVERY `|C|`"*, and
`gap_D/gap_A = 0.57` at `|C|=1` falls outside `[0.7, 1.4]`.

I overturn that, for a reason specific to the metric rather than to the
result. At `|C|=1` the baseline mixes freely (0.19 flips/sweep/species), so
both the real arm and the inert arm have a start-dependence gap near zero. The
T6 statistic at `|C|=1` is therefore a **ratio of two near-zero quantities** —
ill-conditioned by construction, and not fixable by raising R, which the tester
already tried (R=4 → R=8 did not resolve it). T6's stated purpose is to
establish that the harness can resolve an efficiency claim; at `|C|=1` there is
no efficiency claim being made, and at `|C|=6`, where the claim *is* made, T6
passes cleanly (0.92, 1.04). The gate fires on a regime it was not designed to
police.

The honest resolution is not to waive the gate but to **replace the
instrument**, which is what the judge re-verification above does: a metric with
a known truth cannot be ill-conditioned in this way, and on it the result is
unambiguous at both `|C|` values. T6 is superseded, not ignored.

### One real correction to the proposal, found by the judge

The proposal predicted — and used as its primary mechanism control (T4) — that
there would be **essentially no gain at `|C|=1`**, on the grounds that the
baseline already mixes there. On flip rate that prediction appeared to hold
(1.49, inside the band). On the truth-anchored metric it does **not**: arm B is
2.74x better in RMSE (7.5x in variance) at `|C|=1` too.

This does not falsify the mechanism — the dose-response is still steep (7.5x →
109x in variance from `|C|=1` to `|C|=6`), which is what the
exponential-in-`|C|` argument actually predicts. But it shows that **flip rate
saturates and hides a real accuracy gain**, so T4 passed for the wrong reason.
The correction cuts in the proposal's favour on practical relevance, and that
matters a great deal here: every `XSelect` fixture in this repository
(`hmsc/test/update*_test.py`) uses `|covGroup| = 1`, and the proposal's own
"honest failure mode (c)" warned that a `|C|=1`-only world would make the move
buy nothing. On the correct instrument, it buys 7.5x in variance even there.

### Why this does not reduce to closed territory

`updateBetaSel` appears in **zero** of the 21 prior ledger entries; its only
mention is as a *precondition guard* in the Intercept-Sweep production port
(which hard-requires `ncsel == 0`). I checked the two nearest neighbours
against live code:

- **Ledger #12, Collapsed Holmes-Held probit Z** — the only prior
  Rao-Blackwellization. It marginalized the per-observation Albert-Chib
  augmentation with an `O(ny*ns)` *sequential* sweep and died on 6.17x
  per-sweep overhead (net 0.116-0.495x). This move does not touch `Z` or `iD`
  at all (they enter only through `S`, already formed at `updateBetaSel.py:35`),
  marginalizes a `|covGroup|`-dimensional *coefficient* block out of a
  *discrete* conditional, is vectorized over species with no sequential
  structure, and measured **0.82x** — cheaper than what it replaces. Shared
  word, unrelated structure.
- **Ledger #20, MGP Factor-Slot Transposition** — the other discrete proposal,
  which was voided because its metric was not invariant under its own move.
  That failure mode is structurally unavailable here: the metric is the
  indicator itself (the literal sampled variable), and the judge's headline
  metric is anchored to an externally computed truth.

It is also the first proposal in this line to target a discrete block at all.

---

## Decision

**Escalate to exactly one next test. Do not port to production.**

The next test is pre-registered here, before any of it is run:

**Test N+1 — probit + random effects, through the real sweep, at `|C|` in
{1, 3, 6}.** Everything that made the cheap test tractable is also what makes
it non-decisive:

- Use `pyhmsc.neural.simulator.simulate_spatial_latent_effect_dataset` with
  `distribution="probit"` and one `spatial_full` random level, compiled via
  `HmscModel(...).compile(...)`, with `XSel` injected afterwards (the native
  export path hardcodes `ncsel = 0` at `export_native_utils.py:52`; the rds
  import path at `import_utils.py:38-47` supports `XSelect` fully, so this is a
  gap in one exporter, not in the model).
- **Mandatory two-subprocess compile-then-sample pattern** (macOS/ARM64 hang
  risk), which the cheap test legitimately skipped because it never compiled a
  model, and which is unavoidable now that it does.
- Full sweep: `updateZ → updateBetaLambda → updateBetaSel/collapsed →
  updateGammaV → updateRhoInd → updateLambdaPriors → updateEta → updateAlpha →
  updateSigma`. `iD` is no longer the constant 1, so `P_lik = Xc' D_j Xc` must
  be formed per species — the branch of the cost estimate that was never
  exercised.
- **N = 10 seeds** (round-1 Lesson 4: `3 x` combined-MCSE gates fire on correct
  samplers 44-76% of the time at N=3-5), serialized, one TF process at a time,
  on AC power under `caffeinate -s` or on LUMI (`project_462000131`).
- Primary metric: ESS/sec on reported quantities (`Beta` entries, `Gamma`,
  `iV`, `tau`), **not** on the indicator series alone. Keep the truth-anchored
  RMSE check as a correctness gate wherever a frozen-hyperparameter sub-run
  makes it computable.
- Pre-registered pass bar: median ESS/sec ratio `>= 1.5` on at least two
  reported scalars with a bootstrap CI lower bound above the inert arm's, AND
  per-sweep wall-clock `<= 1.10x`, AND no correctness violation at `|C|=1`.

**Also required before any production port**, and explicitly not claimed by
this document: a TF/graph-mode implementation. Both the tester's move and the
judge's are NumPy. The 0.82x cost figure compares a NumPy implementation
against a TF ragged-tensor one and **will not transfer**. Ledger #12 died
precisely on the gap between a FLOP count and a wall-clock measurement.

**Housekeeping to settle first.** The working tree currently carries
uncommitted edits to `hmsc/updaters/updateEta.py` and
`hmsc/updaters/updateBetaLambda.py` (the `orAlpha` over-relaxation kwarg from
angle #24, proven bit-identical at the default by that test's Gate 0a but left
behind by a proposal that never produced an efficiency number). Decide
explicitly whether to keep or revert them; do not let them ride into a port of
an unrelated mechanism.

---

## Why this might still fail at the next scale

Stated before the next test is run, in descending order of my own estimated
risk:

1. **Wall-clock in TF, not FLOPs.** This is the most likely death, and it has a
   named precedent. The baseline `updateBetaSel` is two large dense einsums,
   which TensorFlow does extremely well. The collapsed arm adds per-species
   column gathers, a batched small-matrix Cholesky (`[ns,p,p]`), and
   interaction with the existing ragged-tensor `BetaSel` plumbing. The
   measured 0.82x is a NumPy-vs-TF comparison and carries no information about
   the ported cost.
2. **The indicator may not be what limits anything reportable.** The move makes
   `BetaSel` mix ~100x better in variance. If, in a full probit chain with
   spatial `Eta`, the autocorrelation of `Beta`, `Gamma`, `iV` and `tau` is
   dominated by other blocks, the headline ESS/sec on reported quantities could
   sit at 1.0x while the indicator is transformed. The cheap test could not see
   this, because it had no other blocks. This is the same shape as the
   residual risk the Ladder-Shear proposal named and then died of.
3. **Probit changes the regime.** With Albert-Chib augmentation, `Z` is redrawn
   every sweep, which injects its own noise into `S` and may already be
   unsticking the indicator for reasons unrelated to collapsing — shrinking the
   available gain. Equally, `iD` is no longer constant down columns, so the
   `P_lik` fast path disappears and the cost rises.
4. **The eager-to-production retention factor.** The Intercept-Sweep precedent
   is 1.64/2.84 = 0.58 from eager mode to the production `tf.function` path,
   with only `Beta[0,:]` decisive. A 1.5x eager result would project to ~1.2x
   in production. This document's numbers are eager-mode, single-block.
5. **Untested generalizations.** `ncsel > 1` with overlapping `covGroup`s
   (the residual `r_j` must be recomputed after each selection variable's stage
   2, not cached across the loop — exact, but easy to implement wrong);
   non-trivial `spGroup` (species sharing one indicator, requiring the evidence
   product over the group); and `C is not None` (phylogeny), where
   `updateBetaLambda.py:131-132` builds an `(nc*ns) x (nc*ns)` precision `PB`
   coupling species, so the per-species evidence product is **wrong** and the
   move must be gated off or re-derived at `|spGroup|^3` cost.
6. **Practical relevance of `|C| > 1`.** Every `XSelect` fixture in this repo
   uses `|covGroup| = 1`. The 109x figure is at `|C|=6` and the honest
   deployment-relevant number may be the 7.5x at `|C|=1`. That is still a real
   gain, but it is a quarter of the headline and should be quoted as such.

---

## Falsification ledger, round 2 (entries #22-#26)

**#22 — MGP Ladder-Shear: exact GIG joint move on adjacent `(Delta[h],
Delta[h+1])`.** Script:
`examples/run_mgp_ladder_shear_..._cheap_test.py`.
*Exactness confirmed by the judge, by hand.* Under
`(Delta[h], Delta[h+1]) -> (c Delta[h], Delta[h+1]/c)` only `tau_h` moves; with
the left-Haar `dc/c` from `dx dy = dv dw/(2w)` the exponent collects to
`ncol/2 + a_h - a_{h+1} - 1 = p - 1`, giving exactly
`GIG(p, chi = 2 b_{h+1} Delta[h+1], psi = tau_h S_h + 2 b_h Delta[h])`.
Gate 0 numerical: 1.364e-12. **Falsified on efficiency**: Gate 2 measured
1.292x on `log tau_0` (90% CI 0.810-1.774) against its own pre-registered 1.8x
bar with CI lower bound > 1.3 — 72% of the required bar, with a CI including
no-gain. Mechanism controls (Gate 5 terminal-only placebo 1.22x; Gate 6
dose-response 0.563 → 1.292 → 1.530, monotone, CIs non-overlapping) both
passed, so this is an *exact, mechanistically understood move whose gain does
not survive contact with the full chain* — the cleanest instance yet of this
project's canonical failure mode.

**#23 — RRR Bilinear Orbit: exact `GL(ncRRR)` move on `wRRR x BetaRRR`.**
Script: `examples/run_rrr_bilinear_orbit_..._cheap_test.py`.
Exact-math core verified: `F`-invariance 1.4e-16, Jacobian formula vs
brute-force determinant 3.9e-16, implemented log-alpha vs brute force 4.4e-16.
**Falsified on efficiency**: T1 median orbit ESS/sec ratio 1.788 against its own
2.0 bar, and Control A (forced-reject null) landed at 0.738, outside its
required `[0.85, 1.15]` band — which by the proposal's own rule makes T1
ungrounded before it is even compared to 2.0. T2 also missed its secondary
criterion (0.87 of scalars with `|z| < 2.0` vs a 0.90 bar) while Control C
confirmed T2 had real power (a deliberately broken Jacobian separates at
`|z| = 9.55`). Compounding: `export_native_utils.py:53` hardcodes
`ncRRR = 0`, so this block is unreachable from the compiled native path today.
*Confound on the record*: ~8 concurrent sibling processes (load ~20) during the
run, which plausibly explains Control A's excursion.

**#24 — Anti-Correlated Over-Relaxation (Adler-reversible AR(1)).** Script:
`examples/run_anti_correlated_over_relaxation_..._cheap_test.py`.
The identity is classical and the judge confirms it in two lines:
`pi(x)K_alpha(x,x')` reduces to
`exp{-[y'S^-1 y + y''S^-1 y' - 2 alpha y''S^-1 y]/2(1-alpha^2)}`, manifestly
symmetric under `(y,y')` swap. Gate 0a (bit-identity at `orAlpha = 0`) passed.
**Blocked at Gate 0b** — max `|z| = 4.292` against a 4.0 bar for `alpha = -0.8`.
The judge agrees with the tester that this is almost certainly a
measurement-resolution artifact, not an exactness bug: the tester reduced the
reference ensemble from M=20,000 to M=2,000, which pushed the gate's own
pure-noise baseline (`alpha = 0` vs independent `alpha = 0`) to `|z| = 3.537`,
leaving no headroom against a max over 75 coordinates; the global covariance
metric passed symmetrically for both signs (0.968, 0.936, both *better* than
the noise baseline). **Not carried forward anyway**: no efficiency arm was ever
run, so there is zero evidence of a gain. This is the round's strongest
unresolved lead and the cheapest to settle — re-run Gate 0b alone at
M >= 20,000 with the KS-functional check the tester omitted.

**#25 — Collapsed Variable-Selection Indicator.** The survivor; see above.

**#26 — Exact Reversible-Jump Birth/Death for the factor count.** Script:
`examples/run_exact_reversible_jump_birth_death_..._cheap_test.py`.
The judge independently confirms the acceptance ratio: with the auxiliary
variables `(delta', psi', alpha', e')` proposed from their own priors and
`lambda'` from its exact conditional, four prior factors cancel against the
proposal density, the likelihood ratio `prod_j exp(b_j l_j - 0.5 a_j l_j^2)`
cancels against the conditional, `lambda'` itself drops out, and
`log A_b = sum_j [0.5 log(p_j/A_j) + 0.5 b_j^2/A_j]` plus the prior/proposal
ratio — standard conjugate RJMCMC with an identity dimension-matching map.
Gate 0a measured `3.806e-13` against a 1e-9 bar, with a powered control
(dropping `delta'`) separating at 10.18. **INCOMPLETE, not falsified**: 1 of 6
pre-registered gates was run; the proposal's own compute budget for the rest is
7-15h locally or a LUMI allocation. Its own rule is conjunctive, so this cannot
be reported as a pass. Carry forward as a *costed* candidate.

---

## New methodological lesson for future rounds

**Lesson 7: a gate built from a ratio of two quantities that both approach zero
in the control regime is not a gate — it is noise amplification, and raising
the replicate count will not fix it. Prefer a metric with an externally known
truth.**

Round 1's Lesson 2 established that an inert-control arm *is* the noise floor
and must gate the headline. Round 2 shows that this is necessary but not
sufficient: the *form* of the statistic matters as much as the presence of the
control. The Collapsed-BetaSel test's T6 compared the inert arm's
start-dependence gap to the baseline's — a sound idea at `|C|=6`, where both
gaps are large and the ratio is well-conditioned, and a meaningless one at
`|C|=1`, where both are near zero. The tester correctly refused to waive the
gate and correctly refused to reinterpret the raw numbers past it, and
correctly tried the prescribed remedy (R=4 → R=8). It did not help, and it
could not have: the problem was conditioning, not power.

The fix generalizes beyond this proposal. In three of this round's five tests
(#22's Gate 1, #23's Control A, #25's T6), the decisive statistic was a ratio
of two *measured* quantities, each carrying its own sampling error, with no
external anchor. Where a tractable sub-regime admits a closed-form answer —
freeze the hyperparameters, drop to a conjugate link, shrink to one block — an
error-against-truth metric is strictly better: it cannot be inflated by
injected randomness (the reward-hacking surface that voided #20 in round 1), it
is not ill-conditioned when the effect is small, and it decides exactness and
efficiency *at the same time*, since a biased sampler and a slow one both show
up as error against the same known value. Building that sub-regime cost roughly
an hour here and produced the only unambiguous number in the round.

A corollary, which is the second half of this lesson: **a self-referential
metric can saturate and hide a real effect, not just manufacture a false one.**
Flip rate said the collapsed move bought ~nothing at `|C|=1` (1.49, inside the
control band); error-against-truth said it bought 7.5x in variance. The
proposal's mechanism control passed, but for the wrong reason, and the
practical relevance of the whole proposal turned on exactly that number.

---

## Explicit non-claims

- **No production claim.** Nothing here authorizes a port into
  `hmsc/gibbs_sampler.py`. The gating step is a graph-mode implementation plus
  the probit/random-effects test pre-registered above.
- **The 109x figure is a variance ratio on one metric, in one regime** —
  indicator-posterior RMSE, Gaussian identity link, `iD = 1`, `nr = 0`,
  `Gamma`/`iV` frozen, `|C| = 6`. It is **not** an ESS/sec claim, not a
  whole-chain claim, and not a claim about any reported ecological quantity.
  No ESS/sec number for this move exists at any scale.
- **The 0.82x cost figure is NumPy-vs-TensorFlow** and is not evidence about
  the ported cost. Treat the move's wall-clock as unmeasured.
- **Exactness is claimed only for `C is None`** (no phylogeny), `xDim == 0`,
  and the regimes tested. Under phylogeny the per-species evidence product is
  wrong, by inspection of `updateBetaLambda.py:131-132`; the move must be gated
  off there until re-derived.
- **`ncsel > 1`, overlapping `covGroup`s, and non-trivial `spGroup` are
  untested.** The derivation covers them; no code has exercised them.
- **Angle #24's exactness is not claimed to be falsified.** Its Gate 0b
  excursion is, on the judge's reading, a resolution artifact of the tester's
  own M=2,000 reduction. It is set aside for want of any efficiency
  measurement, not because its math was found wrong.
- **Angle #26 is not claimed to be falsified either.** One of six gates was
  run; it passed. The angle is incomplete, and its remaining gates are costed
  at 7-15h local or a LUMI allocation.
- The round-2 tests ran on a contended host (angle #23 reports ~8 concurrent
  sibling processes, load ~20). Per round-1 Lesson 5, **every wall-clock number
  in this round should be treated as provisional**, including the 0.82x.

---

## Scripts and raw data referenced

- `examples/run_dynamic_discovery_round2_judge_reverification.py` — the judge's
  independent re-verification (truth-anchored RMSE, arms A/B/C). Numbers in
  "Judge's independent numerical verification" are from this script.
- `examples/run_collapsed_variable_selection_indicator_rao_blackwellize_beta_s_selected_rows_out_of_updatebetasel_s_bernoulli_conditional_then_redraw_them_partially_collapsed_gibbs__cheap_test.py`
  — the tester's cheap test (T0-T7).
- `examples/collapsed_betasel_indicator_cheap_test_results.json` — its machine-written summary.
- `examples/run_collapsed_betasel_prescreen.py` — the proposer's prescreen
  (quadrature exactness; masked-is-conditional-prior; flip rate vs `|covGroup|`).
- `examples/run_mgp_ladder_shear_exact_gig_joint_move_on_adjacent_delta_h_delta_h_1_along_the_tau_preserving_direction_of_the_cumprod_shrinkage_ladder_cheap_test.py` and `mgp_ladder_shear_cheap_test_result.json` — angle #22.
- `examples/run_rrr_bilinear_orbit_exact_gl_ncrrr_metropolis_move_on_the_wrrr_x_betarrr_factorization_of_the_reduced_rank_design_block_cheap_test.py` — angle #23.
- `examples/run_anti_correlated_over_relaxation_of_the_exact_gaussian_conditionals_adler_reversible_ar_1_innovation_with_a_learned_per_block_relaxation_coefficient_cheap_test.py` and `examples/anti_correlated_overrelaxation_cheap_test_results.json` — angle #24.
- `examples/run_exact_reversible_jump_birth_death_for_the_factor_count_replacing_updatenf_s_burn_in_only_adaptation_heuristic_cheap_test.py` — angle #26.
