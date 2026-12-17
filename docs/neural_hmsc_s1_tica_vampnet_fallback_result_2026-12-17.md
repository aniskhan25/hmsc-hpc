# S1 Slow-Mode Diagnostic + VAMPnet Fallback: Result — NOT IDENTIFIABLE / DO NOT ADVANCE

Supersedes the "top recommendation, not yet run" status of S1 in
`docs/neural_hmsc_gap_innovation_synthesis_2026-12-07.md` section 4. That
document's own pre-registered Section 4 specified this test, including its
step-7 VAMPnet fallback condition, before any routing to a candidate move or
a neural stage. Both have now been run exactly as specified.

Scripts: `examples/run_slow_mode_tica_diagnostic.py`,
`examples/run_vampnet_fallback_check.py`
Raw data: `examples/slow_mode_tica_diagnostic_results.json`,
`examples/vampnet_fallback_check_results.json`, raw per-(seed,arm)
trajectories persisted at
`/scratch/project_462000131/anisrahm/hmsc-hpc-runs/slow_mode_tica_diagnostic_long/raw/`
on LUMI scratch (6 files, ~30MB each, 3 seeds x 2 arms).

## Scope

Per the synthesis's Section 4 spec: same simulated context as
`run_block_profile_a3.py` scale2 (150 sites / 30 species / 4 factors,
spatial Full), 3 seeds (`99970001/2/3`). Two arms, matched seeds, real
unmodified updaters, thin=1:

- (a) classical Gibbs (no `--liejump`, no `--interceptsweep`)
- (b) classical + `--liejump` + `--interceptsweep` ("production configuration")

Per-sweep feature vector (~33 dims): per-factor `log||Eta_h||`,
`log||Lambda_h||`, `mean log Psi_h`, `log tau_h`, `AlphaInd_h`, `S_h`, `A_h`;
global `trace(Omega)`, `log lambda_max(Omega)`; plus the 3 `Omega` entries
with the largest integrated autocorrelation time in the classical arm.

Run in two stages, per the test's own pre-registered contingency:

1. **1000 burn-in + 4000 retained sweeps, local.** Came back NOT
   IDENTIFIABLE (leave-one-seed-out top-eigenvector cosine 0.61 classical /
   0.66 production, both below the 0.8 stability bar) — implied timescales
   up to ~3950 sweeps rivaled the series length itself.
2. **1000 burn-in + 8000 retained sweeps, LUMI** (job `24567267`, isolated
   checkout, `small` partition, 8 CPU / 220GB, 1h51m, MaxRSS 59.8GB; raw
   trajectories persisted via `--raw-dir` for this report's reuse).
   Doubling the series revealed the top-2 eigenvalues are **near-degenerate**
   in both arms (gap 0.0116 classical, 0.0007 production) — individual
   top-1-eigenvector ranking is noise-dominated by construction in that
   regime, which is why more data made the naive top-1 check *worse*, not
   better. A **subspace-robust re-analysis** (compare the top-2 eigenvector
   SUBSPACE across leave-one-seed-out folds via `scipy.linalg.subspace_angles`,
   not a single top-1 direction) was added and re-run on the same data.

The VAMPnet fallback (synthesis spec step 7: "R^2(s ~ top-3 TICs) < 0.3 ...
is the one outcome that justifies the neural stage. Fit a VAMPnet ... 2-layer
MLP, 32 units, VAMP-2 score at tau=20, trained on 2 seeds, validated on the
held-out seed. Advance only if the held-out VAMP-2 score beats linear TICA's
by a margin larger than its seed-to-seed spread") was triggered by the
8000-sweep run's weak R^2 (below) and run against the persisted raw
trajectories. **This is the first test in this entire neural-HMSC line that
needs neither `hmsc-hpc` nor TensorFlow** — pure NumPy/SciPy/PyTorch,
reusing already-sampled data, ran entirely locally in ~7 minutes.

## Result

### S1 (linear TICA, 8000-sweep run, subspace-robust re-analysis)

| metric (lag=20) | classical | production |
|---|---|---|
| top-1/top-2 eigenvalue gap | 0.0116 (near-degenerate) | 0.0007 (near-degenerate) |
| leave-one-seed-out top-1 eigenvector \|cos\|, min | 0.549 | 0.257 |
| leave-one-seed-out top-2 SUBSPACE \|cos\|, min | **0.590** | **0.613** |
| R^2(Omega_top1 ~ top-3 TICs), mean | 0.300 | 0.206 |
| best tangent alignment vs. top-2 subspace | lie_jump_scaling: 0.257 | lie_jump_scaling: 0.149 |
| all other tangent alignments | <= 0.146 | <= 0.068 |

Subspace stability bar is 0.8; both arms fall well short even after
doubling the series and switching to the subspace-robust metric. The F4
premise check (does Omega's slowness resolve under production moves) came
back **AMBIGUOUS**: `ratio_production` (3.00) exceeded `ratio_classical`
(2.36) — Omega is a relatively *bigger* laggard under `--liejump
--interceptsweep`, not a smaller one.

**Routing verdict (as printed by the script): "NOT IDENTIFIABLE at this run
length (min leave-one-seed-out top-2 subspace cosine < 0.8). Longer run or a
different analysis needed before trusting any routing below."**

### VAMPnet fallback (pre-registered spec, 3 leave-one-seed-out splits per arm)

| | classical | production |
|---|---|---|
| mean TICA held-out VAMP-2 (k=2, tau=20) | 1.3503 | 1.4891 |
| mean VAMPnet held-out VAMP-2 | 1.1656 | 0.9185 |
| TICA seed-to-seed spread (std) | 0.1701 | 0.1305 |
| **margin (VAMPnet − TICA)** | **−0.1848** | **−0.5707** |
| VAMPnet train VAMP-2 (ceiling for k=2 is 2.0) | ~1.989 | ~1.983 |
| secondary: VAMPnet held-out R^2(Omega_top1), mean | 0.125 | 0.192 |

Decision rule: advance iff `margin > spread`. In both arms the margin is
negative and far outside the spread in the wrong direction. **Verdict: DO
NOT ADVANCE** in both arms.

A dose-response check across training length (50 vs. 2000 epochs) confirms
the mechanism is overfitting, not an unlucky single run: at 50 epochs the
network had not yet saturated (train score ~1.84) and the held-out margin
was close to neutral (+0.08 classical, −0.10 production); at 2000 epochs
train score saturates near the k=2 theoretical ceiling (~1.99) while
held-out performance degrades further (−0.18, −0.57) — more training makes
generalization *worse*, the textbook signature the synthesis document itself
predicted as VAMPnet's main risk ("VAMPnets on short trajectories overfit").

## Interpretation

Three independent findings here point the same direction:

1. **The slow subspace itself is not stably identified at this run length**,
   even after doubling the series (4000 -> 8000 retained sweeps) and
   replacing the naive top-1-eigenvector check with a subspace-robust one
   designed specifically to survive near-degeneracy. Going further (another
   doubling) is not obviously the fix: the near-degeneracy *worsened*
   between the two eigenvalue-gap measurements (it did not narrow toward a
   clear separation as more data arrived), suggesting this may be a
   structural property of the dynamics near this regime, not a sample-size
   artifact that a longer run resolves.
2. **No named candidate move is implicated even where a subspace exists.**
   The best tangent alignment found across both arms is Lie-Jump's own
   already-production scaling arm (0.257 classical, 0.149 production) — weak,
   and already deployed. The Shrinkage-Absorbed Scale Move (the abandoned
   exact move this whole diagnostic was partly designed to re-adjudicate)
   scores even lower (0.146 / 0.068). There is no positive case here to
   re-run its voided efficiency test.
3. **VAMPnet — the deliberately most-favorable neural candidate in the
   whole catalog** (trained on the real realized chain rather than a
   one-step proxy, sidestepping H6's failure mode; non-amortized, sidestepping
   every amortized generator's failure, H7 included; output low-dimensional
   enough to avoid the independence-MH dimension wall) — still underperforms
   a simple linear baseline out of sample, and gets worse with more capacity
   spent training it. This is not a close call or a marginal miss; the
   margin is roughly 1x-4x the baseline's own measurement noise, in the
   wrong direction, in both arms.

Taken together: this is not "we ran out of compute to find the slow mode,"
it is "the slow mode, if it exists as a clean low-dimensional linear or
mildly-nonlinear direction, is not being found by either of the two
standard tools for finding one, run at a scale (8000 sweeps, 3 seeds) larger
than any prior cheap test in this project's history."

## Decision

**S1 closed as NOT IDENTIFIABLE. VAMPnet fallback closed as DO NOT ADVANCE.**
No candidate move is routed to re-adjudication or construction on the basis
of this diagnostic. This was the last untested idea in the gap-innovation
synthesis and the broader 69-idea ideation catalog it drew from — closing it
leaves no open, untested proposal in either document that argues for a
neural component playing any role beyond "selection among already-exact
moves" (the one pattern, Lie-Jump's CMA-ES policy, that has ever worked in
this project).

**Project-wide standing, as of this result**: 0 positives across every
learned/amortized/neural component ever tried in the neural-HMSC line
(S1/VAMPnet plus the 4 tested earlier this session — H7, H6, K1, J1 — plus
29+ before that), against 3 validated positives, all exact/closed-form
MCMC moves with no learned density or network standing in for any part of
the sampler (Lie-Jump, its CMA-ES scheduling upgrade, Intercept-Sweep).

## Explicit non-claims

- Not claiming Omega has no slow direction at all, or that the model
  mixes poorly for no reason — only that two standard tools for *finding*
  that direction (linear TICA, a capacity-matched nonlinear VAMPnet) could
  not identify it stably or usefully at 8000 retained sweeps / 3 seeds.
- Not claiming a longer run or more seeds would definitely fail the same
  way — only that the trend between the 4000- and 8000-sweep runs (gap
  narrowing less than hoped, subspace cosine rising only from ~0.6 to ~0.6)
  does not support a confident prediction that it would succeed, and that
  doubling again (~4h on LUMI) was judged not worth it given that even a
  stable subspace would still need to clear the separate, already-weak
  tangent-alignment bar to be actionable.
- Not re-litigating F1 (Omega is only O(nf)-invariant) or F3 (the
  Shrinkage-Absorbed Scale Move's voided test) themselves — both remain as
  verified in `docs/neural_hmsc_gap_innovation_synthesis_2026-12-07.md`;
  this result only closes the question of whether a *measured* slow
  direction points at #19 specifically, and finds that it does not, weakly.
- Not claiming anything about VAMPnet architectures with more data,
  different lag choices, attention/recurrent structure, or trained on a
  longer trajectory than 8000 sweeps — explicitly out of scope and not
  attempted, since the pre-registered spec's fixed architecture and
  decision rule were followed as written, not iterated on after seeing a
  negative result.
- Not a claim about H7/H6/K1/J1 (unrelated candidates, already separately
  closed earlier this session) or about S2/A1/B1/C1 (the gap-innovation
  synthesis's other ranked candidates, not touched by this diagnostic;
  S2 in particular remains an open, non-neural, not-yet-exactness-checked
  idea if this research line is revisited).

## Scripts and raw data referenced

- `examples/run_slow_mode_tica_diagnostic.py` (S1, both the 4000- and
  8000-sweep runs, including the subspace-robust re-analysis added for the
  second run)
- `examples/slow_mode_tica_diagnostic_results.json` (8000-sweep run output)
- `examples/run_vampnet_fallback_check.py` (VAMPnet fallback, pure
  PyTorch/NumPy/SciPy, no hmsc-hpc/TF dependency)
- `examples/vampnet_fallback_check_results.json`
- `docs/lumi_slow_mode_tica_diagnostic_sbatch.sh` (LUMI job 24567267)
- `docs/neural_hmsc_gap_innovation_synthesis_2026-12-07.md` (pre-registration
  source, Section 4)
