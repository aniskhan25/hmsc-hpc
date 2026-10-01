# SEC-FM (Sign-Equivariant Conditional Flow Matching): Cheap First Test Result

Date: 2026-10-01

Proposal: SEC-FM, tournament 4th-place (score 13.8),
`docs/neural_zero_variance_control_functionals_proposal_2026-09-30.md`'s
provenance section.

Decision: **falsified** -- do not build the sign-equivariant flow-matching
network.

## Scope

The last untested tournament finalist, structurally different from the
other two tested (ZV control functional: local correction, falsified;
ILRE-v2: global importance-reweighting, falsified) -- SEC-FM is a
one-shot global *generator*. Tested its own specified cheap, zero-training
premise check via `examples/run_eta_lambda_sign_canonicalization_test.py`:
does deterministic per-factor sign canonicalization alone make
independent real classical-Gibbs MCMC chains agree on the same context?

Ran `4` independent classical-Gibbs chains (different seeds, including
randomized initial Eta/Lambda states), identical context (`n_sites=60,
n_species=15, n_factors=3`), `1000` burn-in + `1000` retained sweeps
each, using the same unmodified classical updaters called directly (same
non-invasive pattern as the ZV-functional test -- no modification to any
closed-protocol code). Applied SEC-FM's own canonicalization rule to
every retained draw (flip sign of `(Eta[:,h], Lambda[h,:])` so that
`Lambda[h, argmax_j|Lambda[h,j]|] > 0`), averaged over each chain's
retained draws, then compared across all `6` chain pairs. No
preregistration, no ledger seeds (seed `99000001`).

## Result

| Quantity | Value |
|---|---|
| Association-matrix (`Lambda^T Lambda`) cross-chain correlation (sanity check) | `0.9226` median |
| Factor 0 canonicalized Lambda/Eta correlation | `0.158` / `-0.220` median (min `-0.56`/`-0.65`) |
| Factor 1 canonicalized Lambda/Eta correlation | `-0.148` / `-0.034` median (min `-0.28`/`-0.25`) |
| Factor 2 canonicalized Lambda/Eta correlation | `0.092` / `0.153` median (min `-0.26`/`-0.15`) |

The sanity check passing (`0.92`, comfortably above the `0.9`
threshold) confirms the four chains genuinely converged to the same
posterior -- their association matrices agree well. This rules out
"the chains just didn't mix" as an explanation for what follows.

Despite that, **every factor's canonicalized correlation is
statistically indistinguishable from zero** across chain pairs (several
pairs even negative). Per SEC-FM's own bar (leading-factor canonicalized
correlation `>= 0.9`), this is falsified, decisively and consistently.

## Interpretation

SEC-FM's core premise was a specific theoretical claim: that because
the Bhattacharya-Dunson shrinkage prior's `tau[h]` and the spatial
kernel's `AlphaInd[h]` are both genuinely `h`-indexed (not
exchangeable across factors), the model's real residual identifiability
symmetry is the small, finite group `(Z_2)^nf` (independent per-factor
sign flips) rather than the full continuous rotation group `O(nf)` that
sank `generative-neural-hmsc v1`. This result directly falsifies that
claim empirically: if `(Z_2)^nf` sign-flips were really the only
residual symmetry, simple canonicalization would align independent
chains' factors with high correlation (the theoretical argument's own
predicted outcome) -- instead, alignment is statistically absent. The
most likely explanation, anticipated honestly in SEC-FM's own risk
section: real near-rotational degeneracy between factors (plausible
when `tau[h]` values for different factors are close, which the
Gamma-distributed shrinkage chain does not rule out for any specific
dataset) is a bigger practical effect than the asymptotic/probabilistic
prior-structure argument predicted.

## Decision

Per SEC-FM's own test design ("if canonicalized correlation stays low
... the whole architecture needs rethinking ... before any flow-matching
network is built"): the sign-equivariant flow-matching network is
**not built**. This closes testing of all three tournament finalists
investigated this session -- the winning proposal (local correction)
and both tested runners-up (global reweighting, equivariant generation)
are now each falsified at the cheap-test stage, each for a different,
mechanistically distinct reason.

This is the eleventh negative/falsified result in the neural-HMSC line
overall.

## Explicit Non-Claims

- Does not claim no sign/rotation-aware architecture could ever work --
  only that the specific `(Z_2)^nf`-only premise, as stated, does not
  hold empirically at this scale. A proper `O(nf)`-equivariant (not just
  sign-equivariant) architecture was explicitly not what SEC-FM
  proposed, and remains untested.
- Does not test any part of the actual flow-matching training mechanism
  -- only the identifiability premise it depends on. A correct
  symmetry-group assumption was a prerequisite SEC-FM itself required
  before any network investment, per its own stated sequencing.
- Does not revisit or reopen any sealed seed-ledger block -- all seeds
  used here are non-ledger (`99000001`+).
