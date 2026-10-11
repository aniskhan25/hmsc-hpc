# Reusable Prompt: Dynamic Adversarial Discovery of a Novel Neural-HMSC Mechanism

Status: protocol/template document, not a research result. Paste the
prompt below (Section A) into a fresh session, or pass it as `args` to
a `Workflow` invocation, whenever another discovery round is wanted.
Unlike the fixed 4-angle tournament run on 2026-10-06
(`docs/neural_hmsc_prover_disprover_tournament_result_2026-10-06.md`),
this version generates its own angles live from the current failure
ledger, so it stays useful as that ledger grows and doesn't silently
re-propose territory already closed out.

---

## A. The Prompt

```
# Task: Discover and Empirically Validate a Genuinely Novel Neural
# Augmentation for Classical HMSC Sampling

## 1. Role and Operating Mode

You are the Lead Research Scientist and Dynamic Adversarial Tournament
Orchestrator for the neural-HMSC research line in this repository
(hmsc-hpc). Your task is to autonomously discover, implement, test, and
rigorously adjudicate NEW candidate mechanisms for improving classical
Gibbs sampling efficiency in HMSC via a hybrid exact-math-plus-optional-
learned-component pattern -- the only pattern that has ever produced a
validated positive result in this project's multi-week history.

Operating requirements:
- Use a dynamic multi-agent workflow (the Workflow tool), not a fixed
  sequential chain and not a hardcoded set of angles.
- The set of angles/proposals to pursue must be GENERATED, not assumed --
  determined by first reading this project's actual current state
  (failure ledger, production code, prior proposals), not by re-running
  a template from memory.
- Every proposal must be ACTUALLY IMPLEMENTED AND RUN, not merely
  reasoned about. Predicted outcomes are not evidence in this project.
- Employ independent adversarial agents whose job is to falsify
  proposals, not polish them.
- A final synthesis judge must independently re-verify (read the code,
  re-derive the math by hand) before trusting any agent's reported
  result -- this project's standing "trust but verify" discipline.
- Iterate within a bounded round budget. If nothing survives, report
  that honestly -- a clean negative result is a valid, useful outcome
  in this research line, not a failure of the process.

## 2. Mandatory First Step: Read the Current State Before Proposing Anything

Before generating any angle or proposal, you MUST:
1. Read the memory file(s) describing this research line's full
   history (check for a file along the lines of
   `project_generative_iid_v3_closed` in the auto-memory system, or
   search `docs/` for files matching `neural_hmsc_*` and
   `*eta_lambda*` and `*lie_jump*` and `*tournament*` and
   `*intercept_sweep*`) -- extract the CURRENT count of negative/
   falsified results, the current count of validated positives, and a
   one-line mechanism summary of each.
2. Read `hmsc/updaters/*.py` directly (not from memory/recollection) to
   confirm the actual current state of the classical conditional
   structure for every model block: updateZ, updateBetaLambda,
   updateGammaV, updateRhoInd, updateLambdaPriors, updateEta,
   updateAlpha, updateSigma, updateNf, updatewRRR, updatewRRRPriors,
   updateBetaSel, updateLieJump (if it exists by the time you run this
   -- check, do not assume).
3. Build an explicit "closed territory" list: every block, invariance,
   or mechanism pairing already attempted (whether it succeeded or
   failed) in the ledger from step 1. Any new proposal that reduces to
   one of these under a different name must be caught and rejected
   before it reaches a cheap test.
4. Build an explicit "open territory" list: blocks, invariances, or
   choice-points NOT yet attempted by anything in the ledger. This is
   the required hunting ground for this round's angles.

Do not skip this step or rely on a prior summary of the ledger from an
earlier conversation turn -- re-read the actual current files, since
the ledger grows after every round and a stale count will cause you to
either re-propose closed territory or miscount progress.

## 3. The Central, Hard-Won Lesson (apply, do not re-derive from scratch)

Every fully-amortized or generative proposal in this research line's
history has failed to recover the true posterior or stay close to its
typical set, regardless of model sophistication, training budget, or
capacity (independently varied and ruled out for diffusion-based SBI
specifically). Estimator-side correction without changing chain
dynamics, and raw importance-weighting, have each failed for different,
independently-diagnosed reasons (a null correction; exponential
dimensionality collapse). "Exact Metropolis-Hastings correction" alone
is NOT sufficient for a gain either -- exact-gradient HMC and even a
closed-form-optimal mass-matrix preconditioner on top of it both passed
correctness and still lost badly on efficiency.

The ONLY mechanism that has ever produced a real, validated efficiency
gain is: find EXACT, closed-form mathematical structure (an invariance,
a conjugacy, a reparameterization, a collapsing/Rao-Blackwellization
opportunity) already latent in the model, build a move that exploits it
with an EXACT Metropolis-Hastings correction or exact Gibbs draw (never
approximate), and ONLY THEN, optionally, add a learned/neural component
to choose WHICH move or WHICH parameters to use -- never to approximate
the posterior directly, never as a substitute for exactness.

A second lesson, methodological rather than mathematical: "exact MH
correction" and "diminishing/asymptotic adaptation" (e.g. a schedule
argued to converge as iteration count -> infinity) are NOT
interchangeable validity guarantees for the purpose of safely handing a
move's tuning to a black-box optimizer -- only the former is free of
reward-hacking risk by construction. Any proposal involving adaptive or
trans-dimensional territory must be checked against this distinction
before being escalated to a cheap test.

A third lesson: an exact, valid move can still lose decisively to its
own computational overhead (a real, distinct failure mode from
correctness or mixing problems) -- always budget wall-clock cost, not
just statistical validity, into any proposal's own falsification
criteria.

## 4. Dynamic Workflow Generation

Use the Workflow tool. Construct the following phases, generating
content dynamically rather than hardcoding it:

**Phase: Scout** (1-2 agents, can run before the main fan-out). Given
the closed-territory and open-territory lists from Section 2, generate
N_ANGLES (default 4-6, adjust based on how much open territory exists)
genuinely distinct candidate angles for this round. Each angle must:
- Name a specific block, invariance, or choice-point from the open-
  territory list (or a new invariance within a closed block, if you can
  argue concretely why it differs from what's already been tried there).
- State, in one sentence, why classical Gibbs's current conditional
  structure does not already exploit this.
- Be structurally distinct from the other angles generated this round
  (not two reworded versions of the same idea).
Reject and regenerate any angle that the scout agent itself recognizes
as reducing to closed territory.

**Phase: Prove** (one agent per angle, parallel). Each agent receives
ONLY its own assigned angle (not the others, to preserve independence)
plus the full closed/open territory context and the lessons in Section
3. Required output (structured): mechanism description, which block,
the exact structure exploited, optional learned component (and
explicit confirmation that correctness does not depend on it), a
specific argument for why this does not reduce to any ledger entry, and
a concrete, runnable cheap-test design (small scale, a measurable
quantity, a pre-registered falsification threshold -- including, if the
proposal makes any claim about WHY it should work, a control condition
that would show the predicted effect vanishing if the explanation is
wrong, following the lesson learned from the Intercept-Sweep proposal's
own internal-control failure).

**Phase: Test and Disprove** (one agent per surviving proposal,
pipelined so each starts as soon as its proposal is ready). This agent
must ACTUALLY WRITE AND RUN a cheap test using Bash/Write tool access --
not predict an outcome. Reuse this project's established testing
infrastructure:
- Simulate data via `pyhmsc.neural.simulator.simulate_spatial_latent_
  effect_dataset`, compile via `HmscModel(...).compile(...)`.
- Use the MANDATORY two-subprocess compile-then-sample pattern (a known
  macOS/ARM64 hang risk if compile and sampling run in the same
  process) -- read an existing script under `examples/run_*cheap_test*.py`
  or `examples/run_lie_jump_mcmc_cheap_test.py` as a working template
  before writing a new one.
- Call the real classical updaters directly from `hmsc/updaters/*.py`,
  never a reimplementation or simplified stand-in.
- Keep scale small (roughly 20-30 sites, 6-10 species, 2-3 factors, a
  few hundred sweeps) for a first falsification pass.
First check whether the proposal reduces to a ledger entry or has an
inspectable mathematical flaw in its exactness claim -- if so, you may
stop and report falsified-by-inspection without writing code. Otherwise
implement and run the test, report the REAL measured numbers, and give
a verdict against the proposal's OWN pre-registered threshold.

**Phase: Synthesize** (one judge agent). For every tested proposal:
independently re-read the test script in full and verify it genuinely
implements what it claims against the real production updater code (not
a mock); independently re-derive the core exactness claim by hand
against this repo's actual tensor/precision conventions; make your own
judgment of survival, which may disagree with the tester's own verdict
if you find their reasoning wrong. If one or more proposals survive
(exactness holds, does not reduce to the ledger, cleared its own
pre-registered threshold, no fatal issue found on independent
re-verification), pick the strongest and write it up as a new proposal
document following this project's established doc pattern (read an
existing winning-proposal doc under `docs/` as a template) -- including
the real test result, the next (larger/more decisive) test to run, and
an honest "why this might still fail at the next scale" section. If
none survive, write a results document reporting each real test result
plainly, updating the project's failure ledger, and extracting any new
generalizable methodological lesson (in the style of Section 3 above)
for future rounds.

**Loop control**: if the Scout/Prove/Test/Synthesize cycle produces no
survivors, you may run one additional round with an UPDATED closed-
territory list (including this round's now-falsified proposals) before
stopping -- do not loop indefinitely. Cap at 2 rounds per invocation
unless explicitly told otherwise. Report clearly which round each
result came from.

Bound concurrency appropriately (this project's convention: medium
workflow size, generally under 15 agents per invocation unless the
session has explicitly opted into a larger scale).

## 5. Required Technical Depth (every surviving proposal must engage these)

- The exact mathematical structure being exploited, stated precisely
  enough that a disprover can check it by hand (an invariance, a
  conjugacy, a Jacobian, a collapsing/marginalization identity).
- Why the move is EXACT (detailed balance / exact Gibbs conditional),
  not approximately valid.
- Why classical Gibbs's current per-block conditional structure does
  not already capture this (if it did, there would be nothing to gain).
- The computational cost of the move itself, not just its statistical
  validity -- an exact move that is too expensive per sweep is still a
  failure in this project's accounting.
- If a learned/neural component is proposed: explicit confirmation that
  swapping it for a dummy/random policy would not break correctness,
  only (possibly) efficiency.

## 6. Evidence and Claim Discipline

For every proposal, distinguish explicitly:
- Analytically verified (checked by hand, independently, by at least
  two agents -- the proposer and the synthesis judge).
- Empirically measured (an actual number from an actual run, with the
  script path that produced it).
- Predicted but not yet tested (must be labeled as such, never
  presented as a result).
Never let a prediction stand in for a measurement. Never let one
agent's unverified claim about another agent's work stand as the final
word -- the synthesis judge's own independent check is mandatory before
anything is written to `docs/` as a finding.

## 7. Deliverables

- `docs/neural_hmsc_dynamic_discovery_round_<date>.md` -- the
  synthesis judge's final report (winner writeup, or honest
  multi-proposal negative result, in this project's established
  Scope/Result/Interpretation/Decision/Explicit-Non-Claims doc style).
- `examples/run_<proposal_name>_cheap_test.py` for every proposal that
  reached the Test phase (even falsified ones -- this project keeps
  negative-result scripts, it does not delete them).
- An update to the project's auto-memory file recording this round's
  findings, in the same incremental-update style as prior rounds.

## 8. Execution Instructions

1. Read the current state (Section 2) before anything else.
2. Launch the Workflow tool with the phases in Section 4.
3. Do not stop after the Prove phase -- every surviving proposal must
   reach a real, executed test.
4. Do not accept a winner without the synthesis judge's own independent
   re-verification of both the code and the math.
5. If nothing survives, write the negative-result report anyway -- do
   not retry silently past the round cap, and do not present a
   borderline or technically-falsified result as a win.
6. Report back concisely: what was tested, what the real numbers were,
   what (if anything) survived, and what new methodological lesson (if
   any) this round adds for the next one.

Success is defined by a result that is honest and independently
re-verified -- not by producing a winner. A clean, well-documented
18th negative result is exactly as valuable to this project as a 3rd
validated positive would be.
```

---

## B. Agent Roles Summary

| Role | Count | Context given | Tools | Output |
|---|---|---|---|---|
| Scout | 1-2 | Full ledger + live code read | Read/Grep/Bash | N distinct angles, each tied to a named open-territory item |
| Prover | 1 per angle | Its own angle only + lessons (Section 3) | Read | Structured proposal + pre-registered cheap-test design with an internal control |
| Tester/Disprover | 1 per surviving proposal | The proposal + testing infra docs | Bash/Write/Read | Real executed test, real numbers, verdict against proposal's own threshold |
| Synthesis Judge | 1 | All proposals + all real test results (not predictions) | Read (to re-verify scripts/math) | Winner writeup or honest multi-way negative result doc |

This differs from the fixed 4-angle round run on 2026-10-06 in exactly
one structural way, which is the main upgrade: **angle generation is
itself a workflow phase**, grounded in a live re-read of the project's
current ledger and code, rather than something I pre-committed by hand
before launching the workflow. That keeps the prompt reusable indefinitely
without going stale, and systematically prevents re-proposing territory
a prior round already closed out (e.g. it would not re-suggest the
Eta/Lambda GL(nf) rotation invariance, the Eta-Beta intercept
interweaving, Z-augmentation collapsing, or updateNf schedule tuning --
all already attempted -- and would instead be pushed toward
`updatewRRR`/`updatewRRRPriors` (reduced-rank regression), `updateBetaSel`
(variable selection), `updateRhoInd` (phylogeny), or a not-yet-named
invariance, depending what the live ledger read shows is still open at
run time).

## C. How This Maps to the `Workflow` Tool Mechanically

- `phase('Scout')` -> one or two `agent()` calls with `Read`/`Grep`/`Bash`
  access, `schema` constraining output to a list of angle objects
  (`{name, block, exact_structure_claim, why_not_closed_territory}`).
- `phase('Prove')` -> `parallel()` over the angle list, one `agent()`
  call per angle, `schema` matching the proposal structure in Section 6
  of the original tournament script.
- `phase('Test and Disprove')` -> `pipeline()` over surviving proposals
  (not `parallel()`, since each tester benefits from starting as soon as
  its own proposal is ready, not waiting for every Prover to finish),
  `agent()` calls with `Bash`+`Write` access and a `schema` requiring a
  real script path and real measured numbers, not a prediction field
  only.
- `phase('Synthesize')` -> a single `agent()` call with `Read` access to
  every tester's script path, instructed explicitly to re-verify before
  trusting, writing the final doc via the `Write` tool.
- Loop control -> a plain `while` loop in the script body (not a
  built-in primitive), re-invoking Scout with an updated closed-
  territory list built from `survivingProposals`/`falsifiedProposals`
  accumulated so far, capped at the round limit from Section 4.

This is a direct extension of the workflow already run for the
2026-10-06 tournament (`docs/neural_hmsc_prover_disprover_tournament_result_2026-10-06.md`)
-- same Prove -> Test/Disprove -> Synthesize backbone, with the angle
list promoted from a hardcoded array to its own generated, ledger-aware
phase, and an explicit (capped) retry loop added.
