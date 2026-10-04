# Sizing a CMA-ES Training Run for Compatibility-Gated Lie-Jump

Date: 2026-10-03

Step: 3 of the sequence in `docs/neural_hmsc_consensus_method_and_fix_2026-10-02.md`
Section 4, gated on step 2
(`docs/lie_jump_oracle_ceiling_pretest_result_2026-10-02.md`) having
cleared a "decisive enough" bar. Step 2's actual result was a **modest,
metric-dependent** ceiling (~1.7x-2.1x extra headroom above the existing
fixed schedule on 3 of 6 tracked metrics, not a large multiple, and not
clear for 2 of 6). This sizing exercise answers the consensus document's
own explicit requirement before writing any policy code: "run a power
analysis... to establish how many replicates a real between-policy
effect would need to be distinguishable at the stated 4000-sweep
budget."

**This document sizes the run; it does not launch it.** The headline
result below is that a naively-sized run is too expensive for the
measured payoff on this machine, and three concrete ways to shrink it
are proposed, each with an explicit cost/tradeoff.

## 1. Reward design

Per Section 1 of the consensus document, the reward/evaluation target is
`tau_h`, `Delta_h`, and `AlphaInd` switch rate -- never `trace(Lambda^T
Lambda)` or any function of it (proven exactly rotation-invariant,
confirmed again in the oracle-ceiling test's own sanity check).

**Simplification over the oracle-ceiling test's 3-branch design**: CMA-ES
only needs to *rank* candidate policies against each other, not report a
human-readable ratio to plain Gibbs. A fixed plain-Gibbs baseline
distribution can be measured once, up front, for reporting purposes
only -- every candidate-policy evaluation during training needs just
ONE branch (classical Gibbs + that candidate's policy), not a paired
comparison. This roughly halves the per-evaluation cost relative to the
oracle-ceiling test's design.

**Proposed scalar fitness**: `log-geometric-mean(ESS/sec)` over
`{tau[0], tau[1], tau[2], Delta[1], Delta[2]}` (5 independent quantities
-- `Delta[0]==tau[0]`, not counted twice), computed via the same
`tfp.mcmc.effective_sample_size` estimator used throughout this project.
Maximized directly (no ratio-to-baseline needed inside the CMA-ES loop).

## 2. Noise analysis, using data already in hand

The oracle-ceiling test's own `N=10` replicates give a direct, real
measurement of this exact fitness signal's per-replicate noise at this
model scale -- no new data collection needed for this estimate.

| Metric | CV (raw ratio) | log-SD |
|---|---|---|
| `tau[0]` | `0.600` | `0.898` |
| `tau[1]` | `0.554` | `0.517` |
| `tau[2]` | `1.160` | `1.038` |
| `Delta[1]` | `0.833` | `0.962` |
| `Delta[2]` | `1.012` | `1.113` |
| **composite (geometric mean of the 5)** | `0.709` | `0.717` |

The 5 metrics are **positively correlated** (pairwise correlation of
their logs ranges `0.17`-`0.78`, driven by shared per-replicate chain
randomness), so averaging them reduces noise much less than a naive
independence assumption would suggest (naive-independence estimate:
log-SD `~0.42`; actual: `0.72`).

**Standard error of the mean composite log-fitness vs. number of
replicates averaged per candidate evaluation (`N_eval`)**:

| `N_eval` | SE(log) | relative SE |
|---|---|---|
| `5` | `0.32` | `38%` |
| `10` | `0.23` | `26%` |
| `15` | `0.19` | `20%` |
| `20` | `0.16` | `17%` |
| `30` | `0.13` | `14%` |
| `40` | `0.11` | `12%` |
| `50` | `0.10` | `11%` |

The step-2 ceiling found real headroom of roughly `log(1.7)` to
`log(2.1)` (`0.53`-`0.74` in log units) above the fixed schedule on the
clearer metrics. For CMA-ES's rank-based selection to make reliable
progress generation-to-generation, the measurement noise should be
meaningfully smaller than the signal it is trying to detect -- as a
practical (not formally rigorous) target, getting relative SE to
roughly `15`-`20%` (a `~3`-`4`x signal-to-noise ratio against the
known ceiling-size effect, and likely still usable even against smaller
within-training improvements) suggests **`N_eval` in the `20`-`30`
range** per candidate-policy evaluation, at the full `1000`-burn-in +
`4000`-sweep scale.

## 3. Policy size and population

Per Section 1: a tiny MLP reading `~5`-`8` dimensionless per-pair
features (`log(tau_h)`, `mean(log Psi_h,:)`, `AlphaInd_h` one-hot,
column-norm of `Lambda_h,:`, `var(Eta_:,h)`) for all `nf(nf-1)/2 = 3`
factor pairs (`nf=3`), outputting a softmax over which pair to attempt
plus a continuous angle/amplitude head. A single small hidden layer
(`8`-`16` units) gives a parameter count on the order of `100`-`150` --
comfortably in CMA-ES's well-behaved regime.

**Population size**: CMA-ES's own standard heuristic,
`lambda = 4 + floor(3*ln(D))`, gives `lambda ~= 16`-`19` for `D` in
`100`-`150`. Given the modest measured payoff, there is no reason to
inflate this -- `lambda = 16` is a reasonable, standard choice.

## 4. Total cost estimate

Per-replicate wall-clock at this `60`/`15`/`3` scale, single branch,
`1000`+`4000` sweeps: `~65`-`75s` on AC power (confirmed this session),
up to `~130`-`185s` on battery (also confirmed this session, before CPU
throttling was identified as the likely cause of the difference) --
using `~100s` as a representative planning figure.

**Naive sizing** (`N_eval=25`, `lambda=16`, staged generations):

| Stage | Generations | Evaluations (`lambda x N_eval x G`) | Serial compute | Wall-clock @ 6x local parallelism |
|---|---|---|---|---|
| Pilot (go/no-go) | `10` | `4,000` | `~111` hours | `~18.5` hours |
| Full (if pilot shows a trend) | `50` (additional) | `20,000` | `~556` hours | `~93` hours |
| **Full run total** | `60` | `24,000` | `~667` hours (`~28` days serial) | `~111` hours (`~4.6` days) |

**This is a large, multi-day background commitment even with local
parallelism**, for a measured ceiling of only `~1.7x`-`2.1x` on `3` of
`6` tracked metrics -- a real but modest payoff. This is the honest
conclusion of the sizing exercise: naive sizing is disproportionate to
the measured opportunity.

## 4b. Re-sized for LUMI (correction, 2026-10-04)

Section 4's "too expensive" conclusion assumed local-laptop compute
only. This project's own established production resource is LUMI (the
`hmsc-hpc` repo's existing `docs/lumi_*_sbatch.sh` scripts, built on
project allocation `project_462000131`) -- the initial sizing should
have checked this before concluding the run was disproportionate.

Confirmed directly against the live cluster (2026-10-04):

- `small` partition: `305` nodes, **`256` CPUs/node**, `3`-day time
  limit -- no GPU needed for this workload (the classical Gibbs sweep
  and composite move are CPU/scipy-sparse-bound, matching every local
  test run this whole session).
- `project_462000131`'s core-hour allocation: `1,000,000` total,
  `93.6%` used, but **`~64,000` core-hours remaining** -- the full
  naive run (`~667` core-hours, Section 4) is about `1%` of the
  remaining budget, not a binding constraint at all.
- **No sleep/battery risk** -- HPC compute nodes do not sleep; this
  removes the entire operational failure mode that took four attempts
  to work around for the oracle-ceiling test (Update 13,
  [[project_generative_iid_v3_closed]]).

**Re-sized wall-clock, same `N_eval=25`, `lambda=16`, `60`-generation
total budget**: within one generation, `lambda x N_eval = 400`
replicate-evaluations are embarrassingly parallel (CMA-ES only needs
the previous generation's results to propose the next; replicates
within a generation are fully independent). On one `small`-partition
node (`256` cores), that is `ceil(400/256) = 2` waves of `~70`-`100s`
each per generation, i.e. `~140`-`200s`/generation. Over `60`
generations: **`~2.3`-`3.3` hours wall-clock total**, comfortably
inside a single SLURM job's time limit and the remaining core-hour
budget.

This removes the cost objection Section 6 (below, now superseded)
raised. The honest remaining open question is no longer "is this
affordable" but the Explicit Non-Claims already listed: whether CMA-ES
actually converges on this modest, noisy effect within a finite
generation budget, which only running it can answer.

## 5. Three concrete ways to shrink this, each an explicit tradeoff

(Written before the LUMI correction above; kept for the record. With
LUMI's cost no longer a binding constraint, these are optional
quality/speed levers, not prerequisites for affordability.)

1. **Reduce `N_eval` to `10`-`15`** (relative SE `~20`-`26%` instead of
   `~14`-`17%`). Cuts cost by `~2x`. Tradeoff: noisier per-generation
   ranking, likely needs proportionally more generations to converge to
   the same confidence -- not a clean win, but a reasonable lever if
   `lambda`/`G` stay fixed and the goal is just a faster pilot.
2. **Shorten the chain** (e.g. `1000` burn-in + `1000` sweeps instead of
   `4000`) for training evaluations only, reserving the full `4000`-sweep
   scale for a final confirmation run of the best candidate found.
   Roughly `4x` cheaper per evaluation. Tradeoff: deviates from the
   consensus document's own specified protocol ("short pilot runs (the
   SAME `~4000`-sweep... scale")); a shorter chain's ESS/sec estimate is
   a noisier and potentially biased proxy for the long-chain quantity
   actually of interest, and this has not been separately validated.
3. **Run Stage 1 only, then stop and re-evaluate** -- `lambda=16`,
   `N_eval=15`, `G=10`: `~2,400` evaluations, `~67` serial hours,
   `~11` hours wall-clock at `6x` parallelism. This answers a narrower,
   cheaper question first: is there ANY visible, above-noise improving
   trend across `10` generations at all, before committing to the full
   `50`+-generation budget. Consistent with this whole project's
   established cheap-test-first discipline. **This is the recommended
   starting point if this is pursued at all.**

## 6. Recommendation (superseded by Section 4b -- kept for the record)

Written before realizing LUMI was the right venue: given the measured
ceiling is modest and a *minimal* local-laptop pilot was an `~11`-hour
background commitment, this section originally argued for pausing
before building anything. On LUMI, the full `60`-generation run costs
`~2.3`-`3.3` hours wall-clock and `~1%` of the remaining project
core-hour budget -- the cost objection no longer applies.

**Current recommendation**: still smoke-test at a small scale first
(a handful of generations, small population) before committing a full
SLURM allocation -- standard practice in this project, for catching
engineering bugs cheaply, not because of a cost concern. Then run the
full `60`-generation budget directly on LUMI; there is no remaining
reason to stage a separate "pilot vs. full" decision purely for cost
reasons.

## Explicit Non-Claims

- Does not claim `N_eval=20`-`30` is a formally rigorous power-analysis
  result (e.g. a classical two-sample-test power calculation) -- it is a
  practical sizing based on the actual measured noise at this model
  scale, matched against a target signal-to-noise ratio chosen by
  engineering judgment, consistent with the consensus document's own
  request for "how many replicates... would need to be distinguishable"
  rather than a formal statistical guarantee.
- Does not claim CMA-ES would necessarily converge even with the full
  sizing above -- noisy black-box optimization can still fail to find a
  real but small effect within a finite generation budget; this
  sizing bounds the measurement-noise side only, not optimizer dynamics.
- Does not claim the three cost-reduction levers in Section 5 are free
  -- each is an explicit tradeoff against fidelity, convergence speed, or
  protocol fidelity to the original consensus-document specification.
- Does not launch anything -- no CMA-ES or policy code has been written.
