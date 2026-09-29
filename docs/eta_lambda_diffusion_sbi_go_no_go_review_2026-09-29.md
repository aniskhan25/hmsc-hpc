# Score-Based Diffusion Posterior Estimation for Eta/Lambda: Go/No-Go Review

Date: 2026-09-29

## Motivation

After six negative results in the neural-HMSC line (flow_transport_v0_1,
generative-neural-hmsc v1/v2, eta_lambda independence-M-H, eta_lambda
HMC, generative_iid_v3), the recurring pattern was: every *amortized*
method (one-shot proposal or ELBO-trained variational posterior) either
collapsed, crashed, or converged cleanly while recovering essentially
no real signal; the only mechanism that got the statistics right
(exact-gradient HMC) didn't try to learn the target at all, and instead
failed on pure computational efficiency.

Candidate idea: score-based diffusion posterior estimation, trained via
denoising score matching on samples (not ELBO), on the theory that (a)
diffusion models represent complex/multimodal distributions far better
than the simple parametric families tried so far, and (b) score
matching against real samples avoids reverse-KL/ELBO's mode-seeking
collapse. The original design additionally called for an explicit
SMC/importance-reweighting correction layer, treating the diffusion
model as a *proposal*, not the final answer -- not yet built or tested
in this review.

All work here: no preregistration, no seed-ledger contexts (non-ledger
seeds `90000001`-`92000001`), reusing `neural_hmsc_eta_lambda_hmc_v0_1`'s
unmodified `oracle_hmc_target_log_prob_fn`/`run_oracle_hmc` only for
gold-standard comparison samples, never for training. New code:
`pyhmsc/neural/eta_lambda_diffusion.py` (minimal DDPM building blocks),
`examples/run_eta_lambda_diffusion_go_no_go_step{1..5}.py`.

## Results

| Step | What changed | Association-truth correlation (median / p10) |
|---|---|---|
| Gold-standard HMC (all steps, for reference) | -- | ~0.90 / ~0.75-0.82 |
| 1 | Diffusion trained on real HMC samples from ONE fixed context (no amortization) | 0.996 (single context) |
| 2 | Amortized: SBI-trained on simulated data, evaluated on 1 held-out context | 0.41 (single context) |
| 3 | Same as step 2, evaluated across 20 held-out contexts | **0.353 / 0.318** |
| 4 | + proper permutation-invariant context encoder, 2.5x more training, bigger network | **0.355 / 0.318** |
| 5 | + 5x more diffusion sampling steps (1000 vs 200) | **0.354 / 0.333** |

(Established gate thresholds, reused throughout this research line:
median `>=0.65`, p10 `>=0.25`.)

## Interpretation

**Step 1 confirms the core premise**: diffusion models genuinely can
represent this shrinkage-prior-shaped posterior's structure -- the
first learned model in this whole line to match real MCMC's own
quality on a comparable task (0.996 vs HMC's own 0.995 sanity check on
that context). This rules out "diffusion just can't represent this
kind of target," the failure mode that plagued the simpler variational
families in v1-v3.

**Steps 2-3 show the real, harder bar** (generalizing to unseen data
without an MCMC run at train time) is only partially cleared: a real,
stable, non-trivial signal (clears the p10 gate) but well short of the
median gate. Critically, this is NOT the near-zero, high-variance
failure v3 showed (p10 ~0) -- it's consistently moderate.

**Steps 4 and 5 are the decisive part of this review.** Two
independent, substantial changes -- (a) replacing a naive flatten-MLP
context encoder with a proper site/species-permutation-invariant one,
2.5x more training, a bigger network; (b) 5x finer diffusion-sampling
discretization -- each individually a real, non-trivial engineering
investment, produced **no meaningful change** in either the median or
p10 correlation, and barely changed even the *per-context* values.
Three independently-varied prototype axes (training budget, model
capacity/context-encoding sophistication, sampling fidelity) all
converge on the same ~0.35 median ceiling. That convergence is itself
informative: this isn't an under-trained or under-parameterized
prototype straightforwardly waiting for more engineering -- something
more structural about this specific amortized setup caps it there.

## Decision

**"Close the gap with a better prototype" (the path chosen after step
3) is exhausted and did not work** -- tested on the two most obvious
axes (capacity/training, sampling fidelity), independently, with no
effect. The original design's own answer to a proposal that's
"good but not great" was never "make the proposal better" alone -- it
was to add the explicit SMC/importance-correction layer, treating the
diffusion output as a *starting point* a correction step can improve
on, not the final answer. That piece is untested. Per this project's
own established discipline (real empirical evidence before committing
further), this review does not conclude the whole idea here -- it
identifies the SMC/correction layer as the one remaining, real,
untested lever, and flags it as a genuinely bigger design effort (no
simple closed-form density for a reverse-diffusion sampler, unlike a
flow) rather than another quick prototype tweak.

## What this does and doesn't establish

- Does not establish that a bigger/different diffusion architecture
  (e.g. a proper score-based SDE formulation, classifier-free guidance,
  or a transformer-based score network) would fare differently --
  only that scaling *this* MLP-based prototype along three specific
  axes didn't help. Worth being honest that "try an even bigger model"
  is not obviously exhausted, even though the three tested axes suggest
  diminishing returns.
- Does not test the SMC/importance-correction layer at all -- the
  piece of the original design most likely to matter, and the natural
  next step if this line continues.
- Reconfirms, once again, that this whole research line's difficulty is
  concentrated in amortized generalization specifically (steps 1 vs.
  2-5's gap), not in representing the target's shape in isolation
  (step 1's clean pass) -- consistent with, and sharpening, the pattern
  already visible across all six prior negative results.
