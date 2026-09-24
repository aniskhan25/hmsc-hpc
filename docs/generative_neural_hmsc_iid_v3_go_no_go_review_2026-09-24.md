# Generative Neural-HMSC IID v3: Go/No-Go Review

Date: 2026-09-24

Branch: `feature/neural-transport-hmsc`

Decision: `go_new_branch_and_preregistration_authorized_for_generative_iid_v3`

## Scope and Authorization Boundary

Per `docs/generative_neural_hmsc_branch_closure_audit_2026-08-01.md`'s
"Next Decision, Not Yet Authorized" section, this is the mandated
"bounded no-seed go/no-go review" required before any new branch or
preregistration for a generative-neural-hmsc successor. It does not
itself begin implementation of a candidate or allocate any seed --
every experiment run for this review used non-ledger, below-one-million
seeds on synthetic, throwaway stress fixtures, exactly the "ordinary
stress fixtures" condition 3 itself calls for, and no seed from the
sealed `511M`-`515M` block was opened or claimed. It addresses the six
conditions the closure audit set, in order, with empirical evidence
where the audit calls for demonstration rather than assertion.

## Condition 1: Represent Identifiable Structural Targets Without Collapsing to the No-Latent Model

Reused, unchanged: `GenerativeIidOrbitPosteriorModel`'s encoder (four
masked bipartite cross-attention blocks) and its Student-t global block
(`MaskedLowRankStudentT`) plus O(2)-orbit-averaged latent block
(`OrbitMatrixNormal`/`JointOrbitPosterior`) from
`pyhmsc/neural/generative_iid_v2.py`. This is exactly the representation
v1 lacked and v1's own failure diagnosed as the root cause (a raw,
non-identifiable Gaussian over `Eta`/`Lambda` coordinates collapsed to
near-zero association recovery). The orbit-averaged density's own
isolated dense/orbit parity tests already passed before this review
(inherited, not re-verified here). No new collapse-to-no-latent
mechanism is introduced; the training objective (below) still requires
`Eta`/`Lambda` to explain residual correlation in `Y`, the same pressure
that (when combined with an identifiable representation) is expected to
avoid v1's collapse.

**Satisfied by construction**, carried over from v2's own already-tested
math, not re-derived here.

## Condition 2: Avoid the Numerically Brittle All-State Orbit-IWAE/Refinement Path

New module `pyhmsc/neural/generative_iid_v3.py` calls
`GenerativeIidOrbitPosteriorModel(..., refine=False)` -- returning the
single amortized forward pass directly, with **zero** use of
`joint_orbit_iwelbo_by_batch`, `importance_weighted_orbit_loss`,
`refine_joint_orbit_posterior`, or `train_generative_iid_orbit_model`.
Training objective is a plain multi-sample-averaged ELBO (reparameterized
Monte Carlo, no `logsumexp`/importance weighting, no accept/reject, no
adaptive step size) -- the least mechanically novel variational
objective available, chosen specifically to minimize resemblance to the
path this condition requires avoiding. Neither `generative_iid_v2.py`
nor `generative_iid.py` is modified in place, per the closure audit's
explicit instruction.

**Satisfied by construction.**

## Condition 3: Demonstrate Finite Mixed-Shape Optimization on Ordinary Stress Fixtures

This is where the audit specifically calls for demonstration, not
assertion -- v2's own terminal failure doc named the exact gap: "the
prior feasibility suite tested dense/orbit density parity, one-community
gradients, and max-shape forward sampling... but never two-epoch
training over a padded mixed-shape batch." This review closes that gap
directly, empirically, before writing any preregistration.

**First attempt (plain ELBO, no refinement, standard settings) still
failed.** A stress batch spanning six communities from `24`x`12` to
`96`x`75` sites/species (the full preregistered range, padded together
in one batch -- deliberately mirroring v2's own real training regime,
not a simplified case) hit a non-finite loss by step `4` of `10`, at a
normal learning rate (`1e-3`) and gradient-norm clipping (`clipnorm=5`).
This is itself informative: **removing refinement alone does not fix
the instability** -- condition 2 and condition 3 are not the same fix.

**Root-caused, not just patched around.** Decomposing the loss into its
`log_joint`/`log_q` components across training steps showed `log_q`
(the variational posterior's own density) stayed well-behaved throughout
(`-45` to `-110`) while `log_joint` swung catastrophically
(`-5.6e12` at step `0`, growing to `-4.2e20` before going non-finite).
`probit_log_likelihood` already clips its own predicted probabilities to
`[1e-6, 1-1e-6]`, bounding its worst-case contribution to a few hundred
thousand at most for a batch this size -- nowhere near the observed
magnitudes -- so the blowup is entirely in `generative_log_prior`.
Clipping the raw sampled state's magnitude uniformly (to `+/-15`) did
**not** fix it: catastrophic `log_joint` recurred even when the largest
sampled coordinate was a modest `~35`-`38`, disproving the "some sample
coordinate is just too large" hypothesis. Clipping *only* the sampled
`log_tau` (the global shrinkage hyperparameter that sets `Lambda`'s
*conditional* prior scale, `tau = exp(log_tau)`) to `[-2, 2]` --
a range chosen to contain the simulator's own true stratified `tau`
range (`log(0.15)~=-1.9` to `log(1.30)~=0.26`) with real margin, not an
arbitrary number -- resolved the instability completely.

**Result with the fix**: `20`/`20` steps finite, loss trending down
(`~76900` at step `0` to `~29200` at step `19`, not swinging across
orders of magnitude), at the *original* learning rate and gradient
clipping -- no other change. A second, independent stress test (a fresh
random mixed-shape batch drawn every round, not the same batch repeated)
also passed cleanly across `6` rounds. Diagnostic instrumentation showed
an untrained encoder can sample `log_tau` as extreme as `-23` to `+46`
before clipping -- at those extremes `tau` is near-zero, making *any*
nonzero sampled `Lambda` entry catastrophically improbable under its
own conditional prior. This is a textbook hierarchical-model scale
degeneracy from random initialization, not a flaw in the orbit density
representation itself, and not something refinement (condition 2's
target) was ever positioned to fix.

**Satisfied, with real evidence** (`pyhmsc/neural/generative_iid_v3.py`,
`tests/test_neural_hmsc_generative_iid_v3_mixed_shape_stress.py`, both
committed). This is `20`-`30` real gradient steps on throwaway stress
data, not `200` epochs on the real `324`-community corpus -- it
demonstrates the specific failure mode that closed v2 is avoidable with
a small, well-motivated fix, not that full training will succeed. That
remains to be shown by the real candidate's own disposable gate, under
its own preregistration.

## Condition 4: Define Direct Association, Marginal, Joint, Predictive, and MCMC Gates

Reuses v1/v2's own established gate families and thresholds (the "502M
gate" v1 was scored against) for continuity, since neither the model
scope nor these branch-wide statistical conventions are changing:

- **Marginal**: SBC coverage for `alpha`, `Beta`, `log_tau` individually
  (matching v1's own gate structure).
- **Association**: truth-correlation and coverage for the induced
  species-association matrix `C` (the quantity v1 collapsed on -- near-
  zero recovery -- and v2 never reached).
- **Joint**: posterior-summary correlation, truth-RMSE ratio, and
  interval overlap for the full state, at this branch's standard
  thresholds (`>=0.95` correlation, `<=1.10` RMSE ratio, `>=0.80`
  interval overlap) unless this candidate's own validation surfaces a
  principled reason to differ (documented, not silently changed).
- **Predictive**: heldout response-probability calibration (proper
  score, matching the qualified fixed-effect surrogates' own bar).
- **MCMC comparator**: parity against the existing exact-model MCMC
  comparator already retained as reusable infrastructure from this same
  branch's earlier work (per the closure audit's "Retain As Reusable
  Infrastructure" list) -- not re-derived, reused.

Exact numeric thresholds for each are fixed in the new preregistration,
not invented here, matching this branch's standing discipline of not
setting gates before seeing the relevant calibration data (the same
discipline applied to the just-closed HMC protocol's efficiency gate).

## Condition 5: Fresh Train, Validation, and Reserved Seed Ledgers

No seed opened by this review (all experiments used non-ledger,
below-one-million seeds on synthetic stress fixtures). A fresh seed
audit, under a new, unused prefix (the next available after `850M`,
confirmed by a full repository scan at preregistration time, not
assumed here), is required before any real training or evaluation seed
is opened -- matching every protocol on this branch. `511M`-`515M`
remain sealed and unclaimed by this review.

## Condition 6: One-Redesign Terminal Stop Rule and Explicit Non-Equivalence Claim

**Stop rule**: this is the one successor attempt this go/no-go review
authorizes going to a full preregistration. If the resulting candidate
fails its disposable gate or Fixed Validation under that preregistration,
the generative-neural-hmsc research path closes again, this time with no
further redesign presumed permitted within the "amortized O(2)-orbit
posterior via plain ELBO" family -- a materially different mechanism or
stepping back entirely would be required, matching this branch's
standing discipline for every other closed candidate.

**Non-equivalence claim**: consistent with the closure audit's own Final
Claim Boundary, nothing in this review or any candidate built from it
should be described as a neural implementation of full HMSC, a
replacement for HMSC/MCMC, or (until real evaluation passes every gate
in condition 4) a calibrated joint species-association posterior. It
remains, at most, a candidate under evaluation against those gates.

## Decision

**Go.** All six conditions are addressed on paper, and conditions 2 and
3 -- the two the audit named as the actual observed failure modes --
are backed by real, reproducible empirical evidence, not assertion. The
next step is a full preregistration (protocol name, frozen model scope
restated, staged execution plan, fresh seed ledger reservation) before
any real training or seed allocation begins, matching this branch's
standing discipline for every prior protocol.

## Explicit Non-Claims

This review does not claim the full `324`-community, `200`-epoch
training regime will succeed -- only that the specific numerical failure
mode which closed v2 is avoidable with a small, targeted, well-motivated
fix (bounding one hyperparameter's sampled range), demonstrated on a
real mixed-shape stress fixture at meaningful (if reduced) scale. It
does not claim the resulting posterior, if trained successfully, will
pass any statistical gate in condition 4 -- correctness of optimization
is a prerequisite for evaluation, not a substitute for it. It does not
reopen or claim any seed from `511M`-`515M`.
