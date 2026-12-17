"""Cheap test (STAGE 0a only -- see note below) for the proposal "Exact
Reversible-Jump Birth/Death for the factor count, replacing updateNf's
burn-in-only adaptation heuristic".

This proposal's own `cheap_test_design` specifies a pipelined set of gates
(0a, 0b, 2, 1, 1b, 3, 4) where 0a/0b are "minutes, blocking, no MCMC" and
1/2/3/4 are a full RJMCMC vs. classical-Gibbs efficiency comparison costed
by the proposal itself at "3 arms x 10 seeds x 6,000 sweeps ... 7-15 h
locally" (or LUMI). This script runs GATE 0a only: the exact algebraic
identity check for the birth move's closed-form acceptance ratio, which is
the first blocking gate and is cheap enough to actually execute in this
session. Stages 0b/2/1/1b/3/4 were NOT run here (see the final printed
verdict) -- this is reported honestly as an incomplete result, not papered
over as a pass.

Design of GATE 0a, per the proposal's own prescription: take real states
from a short classical-Gibbs burn-in (REAL updaters from hmsc/updaters/*,
never a reimplementation of the classical sampler), and for each state
simulate a candidate birth proposal (delta', psi'_j, alpha', e', lambda')
exactly as specified in the proposal's `exactness_argument`. Compute
log A_b two ways that share no helper function:

  (i)  CLOSED FORM:   sum_j [ 0.5*log(p_j/A_j) + 0.5*b_j^2/A_j ]
  (ii) BRUTE FORCE:   [log pi(theta') - log pi(theta)] - log q_b(u|theta),
       each term evaluated from scratch via scipy.stats densities (Gamma,
       Normal, multivariate Normal, categorical) over the FULL parameter
       vectors (not just the cancelling terms) plus the full Gaussian
       data likelihood -- i.e. route (ii) does not use any of the
       algebraic cancellations the proposal derives; it independently
       re-derives the same number by brute-force density evaluation.

A powered control is included: a deliberately-bugged variant of the
CLOSED FORM route that drops delta' from the new factor's prior precision
(tau' = tau_nf instead of tau_nf*delta'), compared against the CORRECT
brute-force route -- this must show the check has power to detect a real
algebra bug, per Section 4/6 practice in this project.

No preregistration bands/ledger seeds; test seeds start at 99900001.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SUBPROCESS_ENV = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}

N_SITES = 60
N_SPECIES = 10
N_FACTORS = 3
SHARED_BURNIN = 500
N_TEST_STATES = 200
SEED_SIMULATE = 99900001
SEED_TEST = 99900002

_COMPILE_SCRIPT = f"""
import sys
from pathlib import Path
import numpy as np
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])
dataset = simulate_spatial_latent_effect_dataset(
    n_sites={N_SITES}, n_species={N_SPECIES}, n_factors={N_FACTORS},
    distribution="probit", seed={SEED_SIMULATE},
)
model = HmscModel(
    Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
    study_design=dataset.study_design,
    random_levels={{
        "plot": {{
            "column": "plot", "type": "spatial_full",
            "coords": ["xcoord", "ycoord"], "nf": {N_FACTORS},
            "nfMin": {N_FACTORS}, "nfMax": {N_FACTORS},
        }}
    }},
)
compiled = model.compile(out_dir / "compiled", chains=1)
(out_dir / "init_json_path.txt").write_text(str(compiled.init_json))
"""

_RUN_SCRIPT = f"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import gamma as sgamma, norm as snorm, multivariate_normal as smvn

from hmsc.utils.export_native_utils import load_native_params
from hmsc.updaters.updateZ import updateZ
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateGammaV import updateGammaV
from hmsc.updaters.updateRhoInd import updateRhoInd
from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
from hmsc.updaters.updateEta import updateEta
from hmsc.updaters.updateAlpha import updateAlpha

out_dir = Path(sys.argv[1])
init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)
dtype = np.float64
nf = {N_FACTORS}

params = {{key: (list(value) if isinstance(value, list) else value) for key, value in initParList[0].items()}}

def classical_sweep(params):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(params, modelData, priorHyperparams, rLHyperparams, dtype)
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    return params

print("shared burn-in...", flush=True)
for n in range({SHARED_BURNIN}):
    params = classical_sweep(params)
print("shared burn-in done", flush=True)

rLPar = rLHyperparams[0]
nu = float(rLPar["nu"]); a2 = float(rLPar["a2"]); b2 = float(rLPar["b2"])
iWg = np.asarray(rLPar["iWg"])           # [n_alpha_grid, np, np] (precision)
Wg = np.linalg.inv(iWg)                  # covariance, inverted back for the brute-force route
alphapw = np.asarray(rLPar["alphapw"])  # [n_alpha_grid, 2]
n_alpha = Wg.shape[0]
Pi = np.asarray(modelData["Pi"])[:, 0]  # [ny] site index per observation
X = np.asarray(params["Xeff"])          # [ny, nc]
ny, nc = X.shape
npnt = Wg.shape[-1]
ns = {N_SPECIES}

rng = np.random.default_rng({SEED_TEST})

# Cholesky of each alpha-grid covariance, for drawing e' ~ N(0, Wg[alpha'])
cholWg = np.stack([np.linalg.cholesky(Wg[g] + 1e-10*np.eye(npnt)) for g in range(n_alpha)], axis=0)

def closed_form_logAb(p, a, b, bug_drop_delta=False):
    A = p + a
    return float(np.sum(0.5*np.log(p/A) + 0.5*b**2/A))

def brute_force_logAb(Lambda, Psi, Delta, Eta, AlphaInd, Beta, Z, iD, X,
                       delta_p, psi_p, alpha_p, e_p, lambda_p):
    tau = np.cumprod(Delta.reshape(-1))
    tau_nf = tau[-1]
    LFix = X @ Beta
    pred_old = LFix + Eta @ Lambda
    log_pi_old = 0.0
    log_pi_new = 0.0
    # prior terms for existing nf factors -- identical in both theta and theta',
    # included anyway (not pre-cancelled) so brute force is a true independent
    # recomputation, not a restatement of the closed-form cancellation.
    for h in range(nf):
        a_h, b_h = (float(rLPar["a1"]), float(rLPar["b1"])) if h == 0 else (a2, b2)
        dterm = sgamma.logpdf(Delta[h, 0], a_h, scale=1.0/b_h)
        aterm = np.log(alphapw[AlphaInd[h], 1])
        eterm = smvn.logpdf(Eta[:, h], mean=np.zeros(npnt), cov=Wg[AlphaInd[h]])
        log_pi_old += dterm + aterm + eterm
        log_pi_new += dterm + aterm + eterm
        for j in range(ns):
            pterm = sgamma.logpdf(Psi[h, j], nu/2, scale=2.0/nu)
            lterm = snorm.logpdf(Lambda[h, j], 0.0, scale=1.0/np.sqrt(Psi[h, j]*tau[h]))
            log_pi_old += pterm + lterm
            log_pi_new += pterm + lterm
    # new-factor prior terms (theta' only)
    log_pi_new += sgamma.logpdf(delta_p, a2, scale=1.0/b2)
    log_pi_new += np.log(alphapw[alpha_p, 1])
    log_pi_new += smvn.logpdf(e_p, mean=np.zeros(npnt), cov=Wg[alpha_p])
    tau_new = tau_nf * delta_p
    for j in range(ns):
        log_pi_new += sgamma.logpdf(psi_p[j], nu/2, scale=2.0/nu)
        log_pi_new += snorm.logpdf(lambda_p[j], 0.0, scale=1.0/np.sqrt(psi_p[j]*tau_new))
    # likelihood terms, full recompute (not just the O(ns) difference formula)
    pred_new = pred_old + np.outer(e_p[Pi], lambda_p)
    ll_old = np.sum(snorm.logpdf(Z, loc=pred_old, scale=iD**-0.5))
    ll_new = np.sum(snorm.logpdf(Z, loc=pred_new, scale=iD**-0.5))
    log_pi_old += ll_old
    log_pi_new += ll_new
    # proposal density q_b(u | theta): same prior draws for delta',psi',alpha',e'
    # (so they will cancel numerically against the log_pi_new terms above, exactly
    # as derived -- this is not assumed, it is let fall out of independent code)
    # plus the EXACT conditional for lambda'.
    log_q = sgamma.logpdf(delta_p, a2, scale=1.0/b2)
    log_q += np.log(alphapw[alpha_p, 1])
    log_q += smvn.logpdf(e_p, mean=np.zeros(npnt), cov=Wg[alpha_p])
    for j in range(ns):
        log_q += sgamma.logpdf(psi_p[j], nu/2, scale=2.0/nu)
        a_j = float(np.sum(iD[:, j] * e_p[Pi]**2))
        b_j = float(np.sum(iD[:, j] * e_p[Pi] * (Z[:, j] - pred_old[:, j])))
        p_j = psi_p[j] * tau_new
        A_j = p_j + a_j
        log_q += snorm.logpdf(lambda_p[j], loc=b_j/A_j, scale=1.0/np.sqrt(A_j))
    return float((log_pi_new - log_pi_old) - log_q)

rows = []
state = {{key: (list(value) if isinstance(value, list) else value) for key, value in params.items()}}
print(f"collecting {N_TEST_STATES} real states + birth proposals...", flush=True)
for t in range({N_TEST_STATES}):
    state = classical_sweep(state)
    Lambda = np.asarray(state["Lambda"][0])
    Psi = np.asarray(state["Psi"][0])
    Delta = np.asarray(state["Delta"][0])
    Eta = np.asarray(state["Eta"][0])
    AlphaInd = np.asarray(state["AlphaInd"][0]).astype(int)
    Beta = np.asarray(state["Beta"])
    Z = np.asarray(state["Z"])
    iD = np.asarray(state["iD"])

    tau_nf = float(np.prod(Delta.reshape(-1)))
    LFix = X @ Beta
    pred_old = LFix + Eta @ Lambda

    # --- draw the birth proposal exactly as specified ---
    delta_p = rng.gamma(a2, 1.0/b2)
    psi_p = rng.gamma(nu/2, 2.0/nu, size=ns)
    alpha_p = rng.choice(n_alpha, p=alphapw[:, 1]/alphapw[:, 1].sum())
    z_std = rng.standard_normal(npnt)
    e_p = cholWg[alpha_p] @ z_std
    tau_new = tau_nf * delta_p
    a_vec = np.array([np.sum(iD[:, j] * e_p[Pi]**2) for j in range(ns)])
    b_vec = np.array([np.sum(iD[:, j] * e_p[Pi] * (Z[:, j] - pred_old[:, j])) for j in range(ns)])
    p_vec = psi_p * tau_new
    A_vec = p_vec + a_vec
    lambda_p = rng.normal(b_vec/A_vec, 1.0/np.sqrt(A_vec))

    log_ab_closed = closed_form_logAb(p_vec, a_vec, b_vec)
    log_ab_brute = brute_force_logAb(Lambda, Psi, Delta, Eta, AlphaInd, Beta, Z, iD, X,
                                      delta_p, psi_p, alpha_p, e_p, lambda_p)

    # bugged closed form: drop delta' from the new factor's prior precision
    p_vec_bug = psi_p * tau_nf  # BUG: should be tau_nf * delta_p
    A_vec_bug = p_vec_bug + a_vec
    log_ab_closed_bug = closed_form_logAb(p_vec_bug, a_vec, b_vec)

    rows.append({{
        "diff": log_ab_closed - log_ab_brute,
        "diff_bugged": log_ab_closed_bug - log_ab_brute,
        "log_ab_closed": log_ab_closed,
    }})

diffs = np.array([r["diff"] for r in rows])
diffs_bugged = np.array([r["diff_bugged"] for r in rows])
log_abs = np.array([r["log_ab_closed"] for r in rows])

results = {{
    "n_states": {N_TEST_STATES},
    "max_abs_diff": float(np.max(np.abs(diffs))),
    "mean_abs_diff": float(np.mean(np.abs(diffs))),
    "max_abs_diff_bugged": float(np.max(np.abs(diffs_bugged))),
    "mean_abs_diff_bugged": float(np.mean(np.abs(diffs_bugged))),
    "log_Ab_mean": float(np.mean(log_abs)),
    "log_Ab_std": float(np.std(log_abs)),
    "frac_would_accept": float(np.mean(np.minimum(0.0, log_abs) > np.log(rng.uniform(size=len(log_abs))))),
}}
(out_dir / "results.json").write_text(json.dumps(results))
print(json.dumps(results, indent=2), flush=True)
print("done", flush=True)
"""


def main() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_script_path = out_dir / "compile.py"
        compile_script_path.write_text(_COMPILE_SCRIPT)

        print("compiling HmscModel (subprocess)...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True, env=_SUBPROCESS_ENV,
        )

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT)

        print(f"\nrunning GATE 0a exactness check ({SHARED_BURNIN} shared burn-in + "
              f"{N_TEST_STATES} birth-proposal states, subprocess)...", flush=True)
        subprocess.run(
            [sys.executable, str(run_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True, env=_SUBPROCESS_ENV,
        )

        results = json.loads((out_dir / "results.json").read_text())

    print("\n=== GATE 0a RESULT ===")
    print(json.dumps(results, indent=2))

    gate_0a_pass = results["max_abs_diff"] < 1e-9
    control_powered = results["max_abs_diff_bugged"] > 1e-3

    print("\n=== VERDICT (against the proposal's own pre-registered GATE 0a) ===")
    print(f"GATE 0a threshold: max|log A_b(closed) - log A_b(brute)| < 1e-9 over "
          f"{N_TEST_STATES} real states -> measured {results['max_abs_diff']:.3e} "
          f"({'PASS' if gate_0a_pass else 'FAIL'})")
    print(f"Powered control (tau'=tau_nf bug) must show max diff > 1e-3 -> measured "
          f"{results['max_abs_diff_bugged']:.3e} ({'PASS (check has power)' if control_powered else 'FAIL (check has NO power -- GATE 0a result is not trustworthy even if it passed)'})")

    if not gate_0a_pass:
        print("\nFALSIFIED on exactness (GATE 0a). The angle's closed-form acceptance-ratio "
              "derivation does not match an independent brute-force evaluation of the same "
              "birth move to the proposal's own tolerance. Stop -- no further stages run.")
    elif not control_powered:
        print("\nINCONCLUSIVE: GATE 0a numerically passed, but the powered control did not "
              "demonstrate the check can detect a real algebra bug, so the pass is not "
              "trustworthy evidence of exactness.")
    else:
        print("\nGATE 0a NOT falsified: the closed-form birth acceptance ratio matches an "
              "independent brute-force recomputation to high precision, and the check is "
              "shown to have power against a real injected bug (tau'=tau_nf). This clears "
              "only the FIRST of six pre-registered gates (0a); GATE 0b (Geweke), GATE 2 "
              "(headroom), GATE 1/1b (comparability), GATE 3 (headline efficiency) and GATE 4 "
              "(control condition) were NOT run in this session -- the proposal's own cost "
              "estimate for those stages is 7-15h locally (3 arms x 10 seeds x 6000 sweeps) "
              "or LUMI time, which this cheap-test session did not execute. The proposal is "
              "therefore NOT validated: GATE 0a passing is necessary but nowhere near "
              "sufficient per the proposal's own survival rule ('0a AND 0b AND 2 AND 1 AND 3 "
              "AND 4, all of them').")


if __name__ == "__main__":
    main()
