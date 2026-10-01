"""Cheap first test for 'Lie-Jump MCMC', the round-2 tournament winner
(see `docs/neural_hmsc_tournament_round2_winning_proposal_2026-10-01.md`):
does augmenting the unmodified classical Gibbs kernel with closed-form
GL(nf) moves (rotation + a new scaling move) on the Eta/Lambda block
produce non-trivial acceptance rates and jump sizes, and does the
scaling move's closed-form optimum meaningfully beat naive/uninformed
scale proposals?

No network anywhere. Every move is an exact Metropolis(-Hastings) step
against the SAME oracle prior terms the classical updaters already use
(the likelihood term `Z = Eta@Lambda` is exactly invariant under any
`M in GL(nf)`, so it cancels exactly from every acceptance ratio here --
only the two priors and, for the scaling move, an exact closed-form
Jacobian enter).

**Step 0 (blocking, run and verified separately before this script):**
the scaling move's Jacobian formula `|det M|^(n_sites-n_species)` was
checked against a brute-force finite-difference Jacobian on two small
synthetic cases (`ns>nsp` and `ns<nsp`) -- exact match in both -- and
checked for float64 overflow at realistic and large-scale (`300x30`)
shapes at the proposal widths used below -- no overflow as long as
everything stays in log-space, which this script does throughout.

**Rotation arm:** three categories -- (a) structurally-matched factor
pair (closest `tau`/`AlphaInd`), (b) uniform-random pair, (c) a full
Haar-random `O(nf)` rotation of all factors jointly -- each via a
small-angle Gaussian proposal (symmetric, so plain Metropolis, no
Hastings correction needed; the Jacobian is exactly `1` for any
orthogonal map).

**Scaling arm:** three categories -- (d) `t` near the closed-form
optimum `t* = 0.5*log(u*)` (derived from the exact quadratic root in
`u=exp(2t)`, matching the proposal's own formula) with small jitter,
(e) naive fixed-width proposal centered at `0` (ignores the per-state
optimum), (f) wide uninformed `Uniform(-2,2)`. (d) and the Hastings
correction it requires (since its proposal is centered at a
state-dependent, non-zero point) are implemented exactly; (e)/(f) are
symmetric around `0` so their Hastings terms cancel exactly and need
no correction.

A shared real classical-Gibbs burn-in (same unmodified updaters, same
non-invasive calling pattern as
`run_eta_lambda_zv_control_functional_test.py`/
`run_eta_lambda_sign_canonicalization_test.py`) establishes one
realistic starting state; each test category then runs its own short
chain (classical sweep + one proposed move, repeated) from that shared
state. No preregistration, no ledger seeds (seed `9910001`+).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

N_SITES = 60
N_SPECIES = 15
N_FACTORS = 3
SHARED_BURNIN = 1000
MOVE_SWEEPS = 500
SEED_SIMULATE = 99200001
SEED_TEST = 99300001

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
n_sites = {N_SITES}
n_species = {N_SPECIES}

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

shared_state = {{key: (list(value) if isinstance(value, list) else value) for key, value in params.items()}}

iWg_full = np.asarray(rLHyperparams[0]["iWg"])  # [n_alpha_grid, n_sites, n_sites]

def get_iwg(alpha_ind, h):
    return iWg_full[int(alpha_ind[h])]

def association_matrix(Lambda):
    return Lambda.T @ Lambda

def squared_jump(a, b):
    return float(np.sum((a - b) ** 2))

def raw_state_jump(Eta_a, Lambda_a, Eta_b, Lambda_b):
    # Supplementary metric for the rotation arm: Lambda^T@Lambda jump is
    # mathematically guaranteed to be exactly zero for ANY accepted
    # rotation move (Q@Q^T=I for any orthogonal Q), by the very
    # invariance property motivating the whole method -- not a useful
    # diagnostic for whether rotation moves anything at all. This tracks
    # the raw squared change in Eta/Lambda instead, which rotation DOES
    # change (even though the identified association matrix doesn't).
    return float(np.sum((Eta_a - Eta_b) ** 2) + np.sum((Lambda_a - Lambda_b) ** 2))

rng = np.random.default_rng({SEED_TEST})

# ---- Rotation arm ----
def run_rotation_test(category, angle_sigma, n_sweeps, seed):
    local_rng = np.random.default_rng(seed)
    p = {{key: (list(value) if isinstance(value, list) else value) for key, value in shared_state.items()}}
    n_accept = 0
    jumps = []
    raw_jumps = []
    for sweep in range(n_sweeps):
        p = classical_sweep(p)
        Eta = np.array(p["Eta"][0])
        Lambda = np.array(p["Lambda"][0])
        alpha_ind = p["AlphaInd"][0]
        tau = np.cumprod(np.asarray(p["Delta"][0]).reshape(-1))
        Psi = np.asarray(p["Psi"][0])

        if category == "matched":
            # pick the pair with closest tau (and matching AlphaInd if possible)
            best = None
            for h1 in range(nf):
                for h2 in range(h1 + 1, nf):
                    same_alpha = int(alpha_ind[h1]) == int(alpha_ind[h2])
                    tau_dist = abs(tau[h1] - tau[h2])
                    score = (0 if same_alpha else 1, tau_dist)
                    if best is None or score < best[0]:
                        best = (score, h1, h2)
            h1, h2 = best[1], best[2]
        elif category == "random_pair":
            h1, h2 = local_rng.choice(nf, size=2, replace=False)
        elif category == "haar":
            h1 = h2 = None
        else:
            raise ValueError(category)

        assoc_before = association_matrix(Lambda)

        if category == "haar":
            A = local_rng.normal(size=(nf, nf)) * angle_sigma
            A = A - A.T  # skew-symmetric generator
            from scipy.linalg import expm
            Q = expm(A)
            Eta_new = Eta @ Q
            Lambda_new = Q.T @ Lambda
            # exact prior log-ratio, summed over all factors (Q mixes all of them)
            log_ratio = 0.0
            for h in range(nf):
                iWg_h = get_iwg(alpha_ind, h)
                old_q = Eta[:, h] @ iWg_h @ Eta[:, h]
                new_q = Eta_new[:, h] @ iWg_h @ Eta_new[:, h]
                log_ratio += -0.5 * (new_q - old_q)
                old_l = np.sum(Psi[h, :] * tau[h] * Lambda[h, :] ** 2)
                new_l = np.sum(Psi[h, :] * tau[h] * Lambda_new[h, :] ** 2)
                log_ratio += -0.5 * (new_l - old_l)
        else:
            theta = local_rng.normal(0.0, angle_sigma)
            c, s = np.cos(theta), np.sin(theta)
            Eta_new = Eta.copy(); Lambda_new = Lambda.copy()
            e_h1, e_h2 = Eta[:, h1].copy(), Eta[:, h2].copy()
            Eta_new[:, h1] = c * e_h1 - s * e_h2
            Eta_new[:, h2] = s * e_h1 + c * e_h2
            l_h1, l_h2 = Lambda[h1, :].copy(), Lambda[h2, :].copy()
            Lambda_new[h1, :] = c * l_h1 - s * l_h2
            Lambda_new[h2, :] = s * l_h1 + c * l_h2

            iWg_h1, iWg_h2 = get_iwg(alpha_ind, h1), get_iwg(alpha_ind, h2)
            old_q = e_h1 @ iWg_h1 @ e_h1 + e_h2 @ iWg_h2 @ e_h2
            new_q = Eta_new[:, h1] @ iWg_h1 @ Eta_new[:, h1] + Eta_new[:, h2] @ iWg_h2 @ Eta_new[:, h2]
            old_l = np.sum(Psi[h1, :] * tau[h1] * l_h1 ** 2) + np.sum(Psi[h2, :] * tau[h2] * l_h2 ** 2)
            new_l = np.sum(Psi[h1, :] * tau[h1] * Lambda_new[h1, :] ** 2) + np.sum(Psi[h2, :] * tau[h2] * Lambda_new[h2, :] ** 2)
            log_ratio = -0.5 * (new_q - old_q) - 0.5 * (new_l - old_l)

        log_alpha = min(0.0, log_ratio)
        if np.log(local_rng.uniform()) < log_alpha:
            raw_jumps.append(raw_state_jump(Eta, Lambda, Eta_new, Lambda_new))
            p["Eta"][0] = Eta_new
            p["Lambda"][0] = Lambda_new
            n_accept += 1
            jumps.append(squared_jump(association_matrix(Lambda_new), assoc_before))
    return (n_accept / n_sweeps, (float(np.mean(jumps)) if jumps else 0.0),
            (float(np.mean(raw_jumps)) if raw_jumps else 0.0))

# ---- Scaling arm ----
def solve_c_star(A_h, B_h, ns, nsp):
    exponent = ns - nsp
    # A_h*u^2 - exponent*u - B_h = 0
    disc = exponent ** 2 + 4 * A_h * B_h
    u_star = (exponent + np.sqrt(disc)) / (2 * A_h)
    return 0.5 * np.log(u_star)

def run_scaling_test(category, n_sweeps, seed):
    local_rng = np.random.default_rng(seed)
    p = {{key: (list(value) if isinstance(value, list) else value) for key, value in shared_state.items()}}
    n_accept = 0
    jumps = []
    for sweep in range(n_sweeps):
        p = classical_sweep(p)
        Eta = np.array(p["Eta"][0])
        Lambda = np.array(p["Lambda"][0])
        alpha_ind = p["AlphaInd"][0]
        tau = np.cumprod(np.asarray(p["Delta"][0]).reshape(-1))
        Psi = np.asarray(p["Psi"][0])
        h = sweep % nf  # cycle through factors

        iWg_h = get_iwg(alpha_ind, h)
        A_h = float(Eta[:, h] @ iWg_h @ Eta[:, h])
        B_h = float(tau[h] * np.sum(Psi[h, :] * Lambda[h, :] ** 2))
        A_h = max(A_h, 1e-8); B_h = max(B_h, 1e-8)
        t_star_old = solve_c_star(A_h, B_h, n_sites, n_species)

        if category == "optimal":
            sigma = 0.1
            t_center = t_star_old
        elif category == "naive":
            sigma = 0.1
            t_center = 0.0
        elif category == "wide":
            t = local_rng.uniform(-2.0, 2.0)
        else:
            raise ValueError(category)

        if category in ("optimal", "naive"):
            t = local_rng.normal(t_center, sigma)

        exponent = n_sites - n_species
        log_target_ratio = (
            -0.5 * (np.exp(2 * t) - 1) * A_h
            - 0.5 * (np.exp(-2 * t) - 1) * B_h
            + exponent * t
        )

        if category == "optimal":
            A_h_new = np.exp(2 * t) * A_h
            B_h_new = np.exp(-2 * t) * B_h
            t_star_new = solve_c_star(A_h_new, B_h_new, n_sites, n_species)
            # Hastings correction: proposal centered at state-dependent t_star.
            from scipy.stats import norm
            log_q_reverse = norm.logpdf(-t, loc=t_star_new, scale=sigma)
            log_q_forward = norm.logpdf(t, loc=t_star_old, scale=sigma)
            hastings = log_q_reverse - log_q_forward
        else:
            hastings = 0.0  # symmetric proposals (naive Normal(0,.), wide Uniform(-2,2))

        log_alpha = min(0.0, log_target_ratio + hastings)
        assoc_before = association_matrix(Lambda)
        if np.log(local_rng.uniform()) < log_alpha:
            Eta_new = Eta.copy(); Lambda_new = Lambda.copy()
            Eta_new[:, h] *= np.exp(t)
            Lambda_new[h, :] *= np.exp(-t)
            p["Eta"][0] = Eta_new
            p["Lambda"][0] = Lambda_new
            n_accept += 1
            jumps.append(squared_jump(association_matrix(Lambda_new), assoc_before))
    return n_accept / n_sweeps, (float(np.mean(jumps)) if jumps else 0.0)


results = {{}}
print("rotation arm...", flush=True)
for cat_idx, category in enumerate(["matched", "random_pair", "haar"]):
    acc, jump, raw_jump = run_rotation_test(category, angle_sigma=0.3, n_sweeps={MOVE_SWEEPS}, seed={SEED_TEST} + 100 + cat_idx)
    results[f"rotation_{{category}}"] = {{"acceptance": acc, "mean_jump": jump, "raw_state_jump": raw_jump}}
    print(f"  rotation[{{category}}]: acceptance={{acc:.4f}} assoc_matrix_jump={{jump:.6f}} "
          f"(expected exactly 0 -- invariant by construction) raw_state_jump={{raw_jump:.6f}}", flush=True)

print("scaling arm...", flush=True)
for cat_idx, category in enumerate(["optimal", "naive", "wide"]):
    acc, jump = run_scaling_test(category, n_sweeps={MOVE_SWEEPS}, seed={SEED_TEST} + 200 + cat_idx)
    results[f"scaling_{{category}}"] = {{"acceptance": acc, "mean_jump": jump}}
    print(f"  scaling[{{category}}]: acceptance={{acc:.4f}} mean_jump={{jump:.6f}}", flush=True)

(out_dir / "results.json").write_text(json.dumps(results))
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
            cwd=REPO_ROOT, check=True,
        )

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT)

        print(f"\nrunning Lie-Jump cheap test ({SHARED_BURNIN} shared burn-in + "
              f"{MOVE_SWEEPS} sweeps x 6 categories, subprocess)...", flush=True)
        subprocess.run(
            [sys.executable, str(run_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True,
        )

        results = json.loads((out_dir / "results.json").read_text())

    print("\n=== SUMMARY ===")
    for key, val in results.items():
        print(f"  {key}: acceptance={val['acceptance']:.4f}  mean_jump={val['mean_jump']:.6f}")

    print("\n=== DECISION RULE (per the proposal's own bar, using expected squared jump "
          "distance = acceptance_rate * mean_jump, the standard MCMC efficiency proxy -- "
          "neither acceptance rate nor jump size alone is the right comparison, since a "
          "wider proposal trades lower acceptance for larger jumps when accepted) ===")
    opt = results["scaling_optimal"]
    naive = results["scaling_naive"]
    wide = results["scaling_wide"]
    esjd_opt = opt["acceptance"] * opt["mean_jump"]
    esjd_naive = naive["acceptance"] * naive["mean_jump"]
    esjd_wide = wide["acceptance"] * wide["mean_jump"]
    esjd_ratio_vs_naive = esjd_opt / max(esjd_naive, 1e-9)
    esjd_ratio_vs_wide = esjd_opt / max(esjd_wide, 1e-9)
    print(f"ESJD: optimal={esjd_opt:.4f}  naive={esjd_naive:.4f}  wide={esjd_wide:.4f}")
    print(f"ESJD ratio, optimal vs naive: {esjd_ratio_vs_naive:.2f}x  vs wide: {esjd_ratio_vs_wide:.2f}x")

    scaling_premise_passes = esjd_ratio_vs_naive >= 2.0 and esjd_ratio_vs_wide >= 2.0
    if not scaling_premise_passes:
        print("FALSIFIED (scaling move): closed-form optimum does not substantially beat BOTH naive and wide "
              "proposals on expected squared jump distance. Fall back to rotation-only design (v1).")
    else:
        print("NOT falsified (scaling move): closed-form optimum clears the bar on both comparisons. "
              "Justifies building the online-adaptive calibration loop next -- still no network required.")

    rotation_results = {k: v for k, v in results.items() if k.startswith("rotation_")}
    best_rotation = max(rotation_results.items(), key=lambda kv: kv[1]["acceptance"])
    print(f"\nbest rotation category: {best_rotation[0]} (acceptance={best_rotation[1]['acceptance']:.4f})")
    print("\nReminder: this test is necessary-not-sufficient. A follow-up ESS/sec-vs-plain-Gibbs "
          "comparison is required before any efficiency claim, per the proposal's own stated caveat.")


if __name__ == "__main__":
    main()
