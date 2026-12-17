"""Pre-registered Test N+1 (confirmatory escalation) for the "Collapsed
Variable-Selection Indicator" move -- see
docs/neural_hmsc_dynamic_discovery_round_2_winner.md, section "Decision",
which is the literal spec this script implements. Do not re-derive the test
design here; it is pre-registered there before any of this was run.

Claim under test (restated): Rao-Blackwellize Beta[covGroup,:] out of
updateBetaSel's per-indicator Bernoulli conditional (closed-form Gaussian
evidence ratio over the covGroup block), then redraw Beta[covGroup,:] exactly
from its post-indicator conditional. This is a blocked Gibbs step (acceptance
identically 1). Round 2's cheap test (NumPy harness, Gaussian identity link,
nr=0) and the judge's independent truth-anchored re-verification both found a
large gain (2.7x-10.5x RMSE-vs-exact-posterior) at |covGroup| in {1,6}. This
script is the pre-registered escalation: the SAME move, through the REAL
compiled production sweep (probit link, one spatial_full random level,
Albert-Chib Z augmentation), at |covGroup| in {1,3,6}, N=10 seeds.

What changes vs. the cheap test, and why (every item below is one of the
doc's own named "why this might still fail" risks, #2/#3 specifically):
  - iD is no longer assumed 1; it is whatever updateZ's probit branch
    actually returns each sweep (constant 1 here in fact, since Y is fully
    observed and sigma is pinned at 1 for probit -- see updateZ.py:161 and
    updateSigma.py's indVarSigma gate -- but it is read from params["iD"]
    live, never assumed, so the P_lik fast path is NOT taken).
  - Z is no longer fixed data; it is redrawn by the real updateZ every sweep
    (Albert-Chib truncated-normal augmentation), injecting its own noise into
    the collapsed move's residual term exactly as risk #3 predicts.
  - A real spatial_full random level (Eta, Lambda, Psi, Delta, AlphaInd) is
    present and updated every sweep (updateLambdaPriors, updateEta,
    updateAlpha); its contribution R = sum_r gather(Eta_r,Pi[:,r]) @ Lambda_r
    is subtracted from Z to form the residual the move conditions on, exactly
    as updateBetaSel.py:29-35 does it. This exercises risk #2 directly: with
    other blocks present, the reported-quantity ESS/sec might not move even
    if the indicator does.
  - The full classical sweep is run: updateZ -> updateBetaLambda ->
    updateBetaSel/collapsed -> updateGammaV -> updateRhoInd ->
    updateLambdaPriors -> updateEta -> updateAlpha -> updateSigma. (updateSigma
    is a no-op under probit -- sigma is pinned at 1 -- but is called every
    sweep anyway, exactly as the real sampler would, so no updater is skipped
    by assumption.)
  - Mandatory two-subprocess compile-then-sample pattern (macOS/ARM64 hang
    risk when compile and sampling run in the same process), following
    run_haar_px_da_probit_scale_expansion_..._cheap_test.py and
    run_gamma_beta_asis_..._cheap_test.py as working templates verbatim.

Known, documented gap this script works around (named in the doc's own
Decision section): `pyhmsc`'s Python-native compiled-artifact loader
(`hmsc/utils/export_native_utils.py:52,77`) hardcodes `ncsel=0` and
`XSel=[]` -- there is no exporter support for emitting a variable-selection
group from `HmscModel(...).compile(...)`. The RDS-import loader
(`hmsc/utils/import_utils.py:38-47`) DOES support `XSelect` fully, which is
the doc's own evidence that this is a gap in one exporter, not in the model
or in `updateBetaSel` itself (`modelDims["ncsel"]` and `modelData["XSel"]`
are plain dict/list fields consumed structurally by the real updaters, with
no compiled-graph dependency on how they were populated). The fix used here:
compile a real model with NO selection group (so the real simulator, the
real spatial random level, and the real probit Z-augmentation are all
genuine and untouched), then -- in the run subprocess, AFTER
`load_native_params` -- patch `modelDims["ncsel"] = 1` and
`modelData["XSel"] = [...]` by hand, and set the one new field
(`params["BetaSel"]`) and override `params["Xeff"]`'s initial shape to the
rank-3 ragged-aware form `updateBetaSel` itself produces
(`einsum("ik,kj->jik", X, mask)`). No updater is modified; only the
exporter's own omission is filled in with the data it would have written had
XSelect support existed. This is NOT a production-sampler change -- it edits
a plain Python dict assembled from the compiled artifact, in the same
"glue code between real updaters" sense as every other script in this
project's eager-mode cheap-test series.

A second, unavoidable gap: `simulate_spatial_latent_effect_dataset` hardcodes
exactly two fixed-effect covariates (x1, x2; see pyhmsc/neural/simulator.py's
`covariate_names = ["Intercept", "x1", "x2"]`). |covGroup| in {1,3,6} needs up
to 6 selectable covariates. Rather than inventing a hand-built dataset (which
would forgo the real simulator and the real spatial random level entirely),
this script reuses the simulator's own real spatial field
(`dataset.truth_random_effect`, a genuine draw from the compiled model's
spatial_full covariance structure) and its own real `x1` design column and
`Intercept`/`x1` truth coefficients, then EXTENDS the design with
`|covGroup|` additional iid N(0,1) covariates carrying an injected true
effect of `B_TRUE_SEL = 0.25` per species (the cheap test's own "intermediate
inclusion regime" scale), and regenerates Y via the identical mechanism the
simulator itself uses for probit (`Y ~ Bernoulli(Phi(linear))`,
`scipy.special.ndtr`). The simulator's own native `x2` column is therefore
NOT fed into the compiled model (to avoid a name collision with the
extended covariates, which are also named `x2, x3, ...`); only `Intercept`,
`x1`, and the injected covGroup columns are used. This keeps the spatial
random effect, the probit link, the Albert-Chib Z-augmentation, and the
compile/init pipeline 100% real; only the fixed-effect design width is
widened, exactly as the original cheap test widened its own hand-built
design from 2 to `2 + |covGroup|` columns for the same reason.

Never reimplements any updater: updateZ, updateBetaLambda, updateGammaV,
updateRhoInd, updateLambdaPriors, updateEta, updateAlpha, updateSigma are the
real, unmodified functions from hmsc/updaters/*.py. The only new code is
`collapsed_betasel_move`, which implements the proposal's own pre-registered
closed-form algebra (see the doc's "Stage 1 (marginalize)" / "Stage 2
(condition)"), generalized from the cheap test's `iD=1, nr=0, Z` fixed
special case to real `iD`, real `Z`, and a real random-effect residual
`R = sum_r gather(Eta_r, Pi[:,r]) @ Lambda_r` -- exactly the residual
`updateBetaSel.py:29-35` itself forms as `S = Z - sum(LRanLevelList)`.

Primary metric (pre-registered): ESS/sec on REPORTED quantities -- species-
mean of Beta[covGroup[0],:], species-mean of Beta[0,:] (intercept, NOT in the
collapsed block), Gamma[0,0], iV[0,0], and tau0 = cumprod(Delta[0])[0] (the
first-factor MGP shrinkage scale) -- not the indicator series itself.

Correctness gate (pre-registered): two-sample combined-MCSE check (both
branches' own MCSE, not baseline-only -- per project memory
[[project_generative_iid_v3_closed]] Update 19 and this repo's commit
00a8d1d) on the pooled mean of each reported scalar, at |C|=1, 3x combined
MCSE (same convention as run_haar_..._cheap_test.py's T1).

Truth-anchored RMSE correctness gate (also pre-registered, "wherever a
frozen-hyperparameter sub-run makes it computable"): NOT computable at this
scale without further new derivation. The judge's closed-form truth
(examples/run_dynamic_discovery_round2_judge_reverification.py) integrates
Beta[:,j] out of a GAUSSIAN-link marginal Z[:,j] ~ N(Xs mu_j, I + Xs Sigma
Xs'), which has a closed form only because the Z-likelihood is Gaussian. Under
probit, the observed data is binary Y with a Phi(.) link; marginalizing
Beta[:,j] out of P(Y[:,j] | s) requires a genuine multivariate-probit
orthant/CDF integral with no closed form (it is not simply the Gaussian
marginal-likelihood formula with the identity link swapped in), and building
a numerically reliable quadrature/MC estimator for it under a real spatial
random-effect contribution R is a separate research task, not something to
improvise inside this confirmatory test. This is reported honestly as a
genuine limitation below, not silently skipped: the combined-MCSE gate above
is therefore the ONLY correctness gate this script runs, exactly as the
pre-registered bar's own wording ("wherever ... computable") anticipates may
be the case.

One explicit interpretation call on ambiguous pre-registered wording: the
Decision section's pass bar requires "a bootstrap CI lower bound above the
inert arm's," but Test N+1's own design (unlike the original cheap test)
does not define a third "inert control" arm -- only baseline (A) and
collapsed (B) are specified. Read literally, there is no inert arm's value
to compare against. The most defensible reading carried forward here is "the
no-gain reference of ratio=1.0" (i.e., the bootstrap CI lower bound on the
ESS/sec ratio B/A must exclude 1.0 from below), which is the same substantive
requirement the cheap test's own T3 and the Haar test's own T2 impose via
different mechanics. This is flagged explicitly, not silently assumed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SUBPROCESS_ENV = dict(os.environ)
_SUBPROCESS_ENV["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + _SUBPROCESS_ENV.get("PYTHONPATH", "")

N_SITES = 25
N_SPECIES = 10
N_FACTORS = 2
GROUP_SIZES = (1, 3, 6)
B_TRUE_SEL = 0.25
SEED_SIMULATE = 99900001
SEED_BASE = 99950001

# Full-scale (pre-registered) constants. --smoke overrides these for a cheap
# mechanics-validation pass before committing to the full run.
BURNIN_FULL = 150
RECORDED_SWEEPS_FULL = 500
N_REPLICATES_FULL = 10

_COMPILE_SCRIPT = """
import sys
sys.path.insert(0, {repo_root!r})
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])
gs = {gs}

dataset = simulate_spatial_latent_effect_dataset(
    n_sites={n_sites}, n_species={n_species}, n_factors={n_factors},
    distribution="probit", seed={seed_simulate},
)
rng = np.random.default_rng({seed_simulate} + 777 + gs)

extra_names = [f"x{{2 + i}}" for i in range(gs)]
X_extra = pd.DataFrame(
    rng.normal(size=({n_sites}, gs)), index=dataset.X.index, columns=extra_names,
)
X_full = pd.concat([dataset.X[["x1"]], X_extra], axis=1)

design_base = np.column_stack([np.ones({n_sites}), dataset.X["x1"].to_numpy()])
beta_base = dataset.truth_beta.loc[["Intercept", "x1"]].to_numpy()
beta_extra = np.full((gs, {n_species}), {b_true_sel})
linear = (design_base @ beta_base + X_extra.to_numpy() @ beta_extra
          + dataset.truth_random_effect.to_numpy())
Y_values = rng.binomial(1, ndtr(linear))
Y_full = pd.DataFrame(Y_values, index=dataset.Y.index, columns=dataset.Y.columns)

covariates = " + ".join(["x1"] + extra_names)
model = HmscModel(
    Y=Y_full, X=X_full, x_formula=f"~ {{covariates}}", distr="probit",
    study_design=dataset.study_design,
    random_levels={{
        "plot": {{
            "column": "plot", "type": "spatial_full",
            "coords": ["xcoord", "ycoord"], "nf": {n_factors},
            "nfMin": {n_factors}, "nfMax": {n_factors},
        }}
    }},
)
compiled = model.compile(out_dir / "compiled", chains=1)
(out_dir / "init_json_path.txt").write_text(str(compiled.init_json))
(out_dir / "meta.json").write_text(json.dumps({{"gs": gs, "nc_expected": 2 + gs}}))
print(f"compiled gs={{gs}} nc={{2+gs}}", flush=True)
"""

_RUN_SCRIPT = """
import json
import sys
import time
from pathlib import Path
import numpy as np
import tensorflow as tf

from hmsc.utils.export_native_utils import load_native_params
from hmsc.updaters.updateZ import updateZ
from hmsc.updaters.updateBetaLambda import updateBetaLambda
from hmsc.updaters.updateBetaSel import updateBetaSel
from hmsc.updaters.updateGammaV import updateGammaV
from hmsc.updaters.updateRhoInd import updateRhoInd
from hmsc.updaters.updateLambdaPriors import updateLambdaPriors
from hmsc.updaters.updateEta import updateEta
from hmsc.updaters.updateAlpha import updateAlpha
from hmsc.updaters.updateSigma import updateSigma

out_dir = Path(sys.argv[1])
replicate_index = int(sys.argv[2])
dtype = np.float64
gs = {gs}
BURNIN = {burnin}
RECORDED_SWEEPS = {recorded_sweeps}

init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)

nc = modelDims["nc"]
ns = modelDims["ns"]
assert nc == 2 + gs, f"nc={{nc}} != expected {{2+gs}}"
assert modelData["C"] is None, "phylogeny present, move not eligible"
assert modelDims["ncRRR"] == 0, "ncRRR>0 not eligible for this test"

idx = np.arange(nc - gs, nc)                                # covGroup columns
notIdx = np.array([k for k in range(nc) if k not in idx])
q_vec = np.full(ns, 0.5)

# ---- Fill the exporter's known gap: inject the XSel group by hand ----
modelDims["ncsel"] = 1
modelData["XSel"] = [{{"covGroup": idx, "spGroup": np.arange(ns), "q": q_vec}}]

X = np.asarray(modelData["X"])


def init_params_for(sel_init_bool_vec):
    base = initParList[0]
    params = {{k: (list(v) if isinstance(v, list) else v) for k, v in base.items()}}
    mask0 = np.ones((nc, ns))
    mask0[idx, :] = sel_init_bool_vec.astype(float)
    params["Xeff"] = tf.constant(np.einsum("ik,kj->jik", X, mask0), dtype=dtype)
    params["BetaSel"] = [tf.constant(sel_init_bool_vec)]
    return params


def collapsed_betasel_move(params, rng):
    \"\"\"Real-sweep generalization of the pre-registered collapsed move:
    Rao-Blackwellize Beta[idx,:] out of the Bernoulli conditional (Stage 1),
    then redraw Beta[idx,:] from its exact post-indicator conditional
    (Stage 2). Generalizes the cheap test's iD=1, nr=0 special case to real
    iD (from updateZ) and a real random-effect residual R, exactly as
    updateBetaSel.py:29-35 forms S = Z - sum(LRanLevelList).\"\"\"
    Beta = np.asarray(params["Beta"])
    iV = np.asarray(params["iV"])
    Gamma = np.asarray(params["Gamma"])
    T = np.asarray(modelData["T"])
    Mu = Gamma @ T.T
    iD = np.asarray(params["iD"])
    Z = np.asarray(params["Z"])
    Pi = np.asarray(modelData["Pi"])
    nr = modelDims["nr"]
    EtaList = [np.asarray(e) for e in params["Eta"]]
    LambdaList = [np.asarray(l) for l in params["Lambda"]]

    R = np.zeros_like(Z)
    for r in range(nr):
        R = R + EtaList[r][Pi[:, r]] @ LambdaList[r]
    S = Z - R

    P0 = iV[np.ix_(idx, idx)]
    iV_idx_notIdx = iV[np.ix_(idx, notIdx)]
    invP0 = np.linalg.inv(P0)
    offset = Beta[notIdx, :] - Mu[notIdx, :]
    m0 = Mu[idx, :] - invP0 @ (iV_idx_notIdx @ offset)
    Xc = X[:, idx]
    resid = S - X[:, notIdx] @ Beta[notIdx, :]
    P_lik = np.einsum("ip,ij,iq->jpq", Xc, iD, Xc)
    b_lik = np.einsum("ip,ij->jp", Xc, iD * resid)
    P1 = P0[None, :, :] + P_lik
    h = b_lik + (P0 @ m0).T

    _, logdetP0 = np.linalg.slogdet(P0)
    _, logdetP1 = np.linalg.slogdet(P1)
    quad_h = np.einsum("jp,jp->j", h, np.linalg.solve(P1, h))
    quad_m0 = np.einsum("pj,pq,qj->j", m0, P0, m0)
    log_bf = 0.5 * logdetP0 - 0.5 * logdetP1 + 0.5 * quad_h - 0.5 * quad_m0
    logit = np.log(q_vec / (1.0 - q_vec)) + log_bf
    p_on = 1.0 / (1.0 + np.exp(-logit))
    new_sel = rng.uniform(size=ns) < p_on

    new_block = np.empty((len(idx), ns))
    L0 = np.linalg.cholesky(invP0)
    for j in range(ns):
        z = rng.normal(size=len(idx))
        if new_sel[j]:
            mean = np.linalg.solve(P1[j], h[j])
            Lj = np.linalg.cholesky(np.linalg.inv(P1[j]))
            new_block[:, j] = mean + Lj @ z
        else:
            new_block[:, j] = m0[:, j] + L0 @ z
    BetaNew = Beta.copy()
    BetaNew[idx, :] = new_block
    return new_sel, BetaNew


def classical_sweep_pre(params):
    params["Z"], params["iD"], params["poisson_omega"] = updateZ(
        params, modelData, rLHyperparams, dtype=dtype)
    params["Beta"], params["Lambda"] = updateBetaLambda(
        params, modelData, priorHyperparams, rLHyperparams, dtype)
    return params


def tail_sweep(params):
    params["Gamma"], params["iV"] = updateGammaV(params, modelData, priorHyperparams, dtype)
    params["rhoInd"] = updateRhoInd(params, modelData, priorHyperparams, dtype)
    params["Psi"], params["Delta"] = updateLambdaPriors(params, rLHyperparams, dtype)
    params["Eta"] = updateEta(params, modelDims, modelData, rLHyperparams, dtype)
    params["AlphaInd"] = updateAlpha(params, rLHyperparams, dtype)
    params["sigma"] = updateSigma(params, modelDims, modelData, priorHyperparams, rLHyperparams, dtype)
    return params


def tracked_scalars(params):
    Beta = np.asarray(params["Beta"])
    Gamma = np.asarray(params["Gamma"])
    iV = np.asarray(params["iV"])
    Delta0 = np.asarray(params["Delta"][0]).reshape(-1)
    tau0 = float(np.cumprod(Delta0)[0])
    return (
        float(Beta[idx[0], :].mean()),
        float(Beta[0, :].mean()),
        float(Gamma[0, 0]),
        float(iV[0, 0]),
        tau0,
    )


def run_branch(arm, seed):
    rng = np.random.default_rng(seed)
    tf.random.set_seed(seed)
    sel_init_bool_vec = rng.uniform(size=ns) < 0.5
    params = init_params_for(sel_init_bool_vec)

    q_series = []
    flips = 0
    prev_sel = sel_init_bool_vec.copy()
    t0 = time.perf_counter()
    for sweep in range(BURNIN + RECORDED_SWEEPS):
        params = classical_sweep_pre(params)
        if arm == "A":
            params["BetaSel"], params["Xeff"] = updateBetaSel(
                params, modelDims, modelData, rLHyperparams, dtype)
        elif arm == "B":
            new_sel, new_beta = collapsed_betasel_move(params, rng)
            params["BetaSel"] = [tf.constant(new_sel)]
            params["Beta"] = tf.constant(new_beta, dtype)
            mask = np.ones((nc, ns))
            mask[idx, :] = new_sel.astype(float)
            params["Xeff"] = tf.constant(np.einsum("ik,kj->jik", X, mask), dtype=dtype)
        else:
            raise ValueError(arm)
        params = tail_sweep(params)

        cur_sel = np.array(params["BetaSel"][0])
        flips += int((cur_sel != prev_sel).sum())
        prev_sel = cur_sel
        if sweep >= BURNIN:
            q_series.append(tracked_scalars(params))
    wall = time.perf_counter() - t0
    return {{
        "q": q_series,
        "flip_rate": flips / (BURNIN + RECORDED_SWEEPS) / ns,
        "sec_per_sweep": wall / (BURNIN + RECORDED_SWEEPS),
    }}


replicate_seed = {seed_base} + replicate_index
result = {{}}
result["A"] = run_branch("A", replicate_seed * 2)
result["B"] = run_branch("B", replicate_seed * 2 + 1)
(out_dir / f"replicate_{{replicate_index}}.json").write_text(json.dumps(result))
print(f"gs={{gs}} replicate {{replicate_index}} done", flush=True)
"""


def run_group_size(gs: int, burnin: int, recorded_sweeps: int, n_replicates: int) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_script_path = out_dir / "compile.py"
        compile_script_path.write_text(_COMPILE_SCRIPT.format(
            repo_root=str(REPO_ROOT), gs=gs, n_sites=N_SITES, n_species=N_SPECIES,
            n_factors=N_FACTORS, seed_simulate=SEED_SIMULATE, b_true_sel=B_TRUE_SEL,
        ))
        print(f"[gs={gs}] compiling HmscModel (subprocess, shared across replicates)...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True, env=_SUBPROCESS_ENV,
        )

        run_script_path = out_dir / "run.py"
        run_script_path.write_text(_RUN_SCRIPT.format(
            gs=gs, burnin=burnin, recorded_sweeps=recorded_sweeps, seed_base=SEED_BASE + gs * 100000,
        ))

        replicate_results = []
        for rep in range(n_replicates):
            print(f"[gs={gs}] replicate {rep + 1}/{n_replicates} "
                  f"({burnin} burn-in + {recorded_sweeps} sweeps x 2 arms, subprocess, seeded)...", flush=True)
            subprocess.run(
                [sys.executable, str(run_script_path), str(out_dir), str(rep)],
                cwd=REPO_ROOT, check=True, env=_SUBPROCESS_ENV,
            )
            replicate_results.append(json.loads((out_dir / f"replicate_{rep}.json").read_text()))
    return replicate_results


def analyze(all_results: dict[int, list[dict]]) -> dict:
    import numpy as np
    import tensorflow as tf
    import tensorflow_probability as tfp

    def ess(series_1d):
        return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d, tf.float64)).numpy())

    qnames = ["beta_covGroup0", "beta_intercept", "gamma00", "iV00", "tau0"]
    summary = {"group_sizes": {}}

    for gs, replicate_results in all_results.items():
        print("\n" + "=" * 78)
        print(f"|covGroup| = {gs}  (N={len(replicate_results)} replicates)")
        print("=" * 78)

        ess_per_sec = {"A": {q: [] for q in qnames}, "B": {q: [] for q in qnames}}
        means = {"A": {q: [] for q in qnames}, "B": {q: [] for q in qnames}}
        sec_per_sweep = {"A": [], "B": []}
        flip_rate = {"A": [], "B": []}

        for r in replicate_results:
            for arm in ("A", "B"):
                q_arr = np.array(r[arm]["q"])  # [n_sweeps, 5]
                spw = r[arm]["sec_per_sweep"]
                sec_per_sweep[arm].append(spw)
                flip_rate[arm].append(r[arm]["flip_rate"])
                for qi, qname in enumerate(qnames):
                    series = q_arr[:, qi]
                    e = ess(series)
                    ess_per_sec[arm][qname].append(e / spw)
                    means[arm][qname].append(float(series.mean()))

        gs_summary = {"qnames": qnames}

        # --- Correctness gate: two-sample combined-MCSE, both branches ---
        if gs == GROUP_SIZES[0]:
            print("\n-- CORRECTNESS GATE (combined-MCSE, both branches, |C|=1 only) --")
            correctness_ok = True
            correctness_detail = {}
            for qname in qnames:
                mA = np.array(means["A"][qname])
                mB = np.array(means["B"][qname])
                mcseA = mA.std(ddof=1) / np.sqrt(len(mA))
                mcseB = mB.std(ddof=1) / np.sqrt(len(mB))
                diff = abs(mA.mean() - mB.mean())
                tol = 3.0 * np.sqrt(mcseA ** 2 + mcseB ** 2)
                ok = diff <= tol
                correctness_ok = correctness_ok and ok
                correctness_detail[qname] = {
                    "mean_A": float(mA.mean()), "mean_B": float(mB.mean()),
                    "mcse_A": float(mcseA), "mcse_B": float(mcseB),
                    "diff": float(diff), "tol_3mcse": float(tol), "ok": bool(ok),
                }
                print(f"  [{qname}] A={mA.mean():+.5f}(mcse={mcseA:.5f}) B={mB.mean():+.5f}(mcse={mcseB:.5f}) "
                      f"|diff|={diff:.5f} vs 3*combined_mcse={tol:.5f} -> {'OK' if ok else 'VIOLATION'}")
            gs_summary["correctness_gate_ok"] = bool(correctness_ok)
            gs_summary["correctness_detail"] = correctness_detail
            summary["correctness_gate_ok_at_C1"] = bool(correctness_ok)

        # --- ESS/sec ratios + bootstrap CI ---
        print("\n-- ESS/sec RATIO (B/A), per reported scalar --")
        rng = np.random.default_rng(13 + gs)
        ratio_summary = {}
        n_scalars_ge_150 = 0
        for qname in qnames:
            a = np.array(ess_per_sec["A"][qname])
            b = np.array(ess_per_sec["B"][qname])
            ratios = b / a
            med = float(np.median(ratios))
            boot_meds = []
            n = len(ratios)
            for _ in range(4000):
                sample = ratios[rng.integers(0, n, size=n)]
                boot_meds.append(np.median(sample))
            ci_lo, ci_hi = np.percentile(boot_meds, [5, 95])
            excludes_1_from_below = ci_lo > 1.0
            if med >= 1.5:
                n_scalars_ge_150 += 1
            ratio_summary[qname] = {
                "per_replicate_ratios": ratios.tolist(), "median": med,
                "ci90_lo": float(ci_lo), "ci90_hi": float(ci_hi),
                "ci_excludes_1_from_below": bool(excludes_1_from_below),
            }
            print(f"  [{qname}] ratios={np.round(ratios, 3).tolist()} median={med:.3f} "
                  f"90% bootstrap CI=({ci_lo:.3f}, {ci_hi:.3f}) excludes 1.0: {excludes_1_from_below}")
        gs_summary["ess_per_sec_ratios"] = ratio_summary
        gs_summary["n_scalars_ge_1p5x_with_ci_excl_1"] = sum(
            1 for q in ratio_summary.values() if q["median"] >= 1.5 and q["ci_excludes_1_from_below"]
        )

        # --- Wall-clock ---
        wA = np.median(sec_per_sweep["A"])
        wB = np.median(sec_per_sweep["B"])
        wall_ratio = wB / wA
        print(f"\n-- WALL-CLOCK -- median s/sweep: A={wA * 1000:.4f}ms B={wB * 1000:.4f}ms  "
              f"ratio B/A={wall_ratio:.4f} (bar <= 1.10)")
        gs_summary["wall_clock_ratio_BA"] = float(wall_ratio)

        # --- Flip rate (secondary, non-gating diagnostic) ---
        fA = np.median(flip_rate["A"])
        fB = np.median(flip_rate["B"])
        print(f"-- FLIP RATE (secondary, non-gating) -- median A={fA:.5f} B={fB:.5f} "
              f"ratio B/A={fB / max(fA, 1e-12):.3f}")
        gs_summary["flip_rate_median"] = {"A": float(fA), "B": float(fB)}

        summary["group_sizes"][gs] = gs_summary

    # --- Pre-registered pass bar ---
    print("\n" + "=" * 78)
    print("PRE-REGISTERED PASS BAR (doc's Decision section)")
    print("=" * 78)
    any_gs_passes_efficiency = False
    for gs in GROUP_SIZES:
        gss = summary["group_sizes"][gs]
        n_pass = gss["n_scalars_ge_1p5x_with_ci_excl_1"]
        wall_ok = gss["wall_clock_ratio_BA"] <= 1.10
        ok = (n_pass >= 2) and wall_ok
        any_gs_passes_efficiency = any_gs_passes_efficiency or ok
        print(f"  |C|={gs}: scalars with median>=1.5x AND CI excludes 1.0 from below: {n_pass}/5  "
              f"wall-clock B/A={gss['wall_clock_ratio_BA']:.3f} (<=1.10: {wall_ok}) -> "
              f"{'CLEARS efficiency bar' if ok else 'does not clear efficiency bar'}")
    correctness_ok = summary.get("correctness_gate_ok_at_C1", False)
    overall_pass = any_gs_passes_efficiency and correctness_ok
    print(f"\n  Correctness gate at |C|=1: {'PASS' if correctness_ok else 'VIOLATION'}")
    print(f"\nOVERALL PRE-REGISTERED VERDICT: "
          f"{'PASS (bar cleared at >=1 of the 3 pre-registered |C| values)' if overall_pass else 'DOES NOT CLEAR THE PRE-REGISTERED BAR'}")
    summary["overall_pass"] = bool(overall_pass)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                         help="Tiny mechanics-validation pass (not the pre-registered run).")
    args = parser.parse_args()

    if args.smoke:
        burnin, recorded_sweeps, n_replicates = 5, 15, 2
        print("*** SMOKE TEST MODE: tiny sizes, NOT the pre-registered N=10 run ***")
    else:
        burnin, recorded_sweeps, n_replicates = BURNIN_FULL, RECORDED_SWEEPS_FULL, N_REPLICATES_FULL

    all_results = {}
    for gs in GROUP_SIZES:
        all_results[gs] = run_group_size(gs, burnin, recorded_sweeps, n_replicates)

    summary = analyze(all_results)
    summary["smoke"] = bool(args.smoke)
    summary["burnin"] = burnin
    summary["recorded_sweeps"] = recorded_sweeps
    summary["n_replicates"] = n_replicates

    out_name = ("collapsed_betasel_probit_spatial_confirmatory_SMOKE_results.json" if args.smoke
                else "collapsed_betasel_probit_spatial_confirmatory_results.json")
    out_path = REPO_ROOT / "examples" / out_name
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nFull summary written to {out_path}")


if __name__ == "__main__":
    main()
