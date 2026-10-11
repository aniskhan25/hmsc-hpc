"""Step 4 (final step) of the Intercept-Sweep production-port plan (see
/Users/anisr/.claude/plans/this-is-a-repo-soft-turtle.md, approved
2026-10-11): confirm the graph-mode port
(hmsc/updaters/updateInterceptSweep.py, --interceptsweep CLI flag in
hmsc/run_gibbs_sampler.py, committed 29459c1) reproduces the validated
2.57x-2.84x ESS/sec gain measured in eager mode
(docs/intercept_sweep_mcmc_efficiency_CONFIRMATION_2026-10-11.md), this
time through the REAL production `python -m hmsc.run_gibbs_sampler`
path -- not the hand-rolled eager updater loop used for every efficiency
measurement of this move so far. Mirrors
examples/run_lie_jump_production_path_efficiency_test.py's own
production-path confirmation exactly (same scale, same replication
discipline, same CLI-subprocess harness).

Run on LUMI from the start (not locally), per this session's own
clamshell-sleep corruption experience with a long local run of similar
shape, and per the approved plan's explicit instruction.

Same scale as the validated eager-mode confirmation: 60 sites, 15
species, 3 factors, "~ x1 + x2" formula (genuine all-ones intercept
column), 1000-sweep burn-in, 4000 retained sweeps, N=10 replicates.
Measures `Beta[0,:]` mean-over-species and `Eta[:,h]` mean-over-sites
per factor (h=0,1,2) -- the same four quantities tracked in the eager
confirmation, so results are directly comparable.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
_repo_root_str = str(REPO_ROOT)
sys.path = [p for p in sys.path if p != _repo_root_str]
sys.path.insert(0, _repo_root_str)

N_SITES = 60
N_SPECIES = 15
N_FACTORS = 3
SAMPLE_BURNIN = 1000
NUM_RETAINED = 4000
N_REPLICATES = 10
SEED_SIMULATE = 81800001

_COMPILE_SCRIPT = f"""
import sys
_repo_root = {str(REPO_ROOT)!r}
sys.path = [p for p in sys.path if p != _repo_root]
sys.path.insert(0, _repo_root)
from pathlib import Path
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

_WALL_TIME_RE = re.compile(r"1 chains completed in ([\d.]+) sec")


def _child_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _run_branch(init_json_path: str, out_json_path: str, intercept_sweep_thin: int) -> float:
    result = subprocess.run(
        [
            sys.executable, "-m", "hmsc.run_gibbs_sampler",
            "--input", init_json_path, "--output", out_json_path,
            "--samples", str(NUM_RETAINED), "--transient", str(SAMPLE_BURNIN),
            "--thin", "1", "--interceptsweep", str(intercept_sweep_thin), "--verbose", "100000",
        ],
        cwd=REPO_ROOT, check=True, env=_child_env(),
        capture_output=True, text=True,
    )
    match = _WALL_TIME_RE.search(result.stdout)
    if not match:
        raise RuntimeError(f"could not parse wall-clock time from stdout:\n{result.stdout}\n{result.stderr}")
    return float(match.group(1))


def _extract_series(post_json_path: str):
    with open(post_json_path, "r") as f:
        post = json.load(f)
    chain = post["0"]
    n_samples = len(chain)
    beta0_series = np.empty(n_samples)
    eta_mean_series = np.empty((n_samples, N_FACTORS))
    for i in range(n_samples):
        sample = chain[str(i)]
        Beta = np.asarray(sample["Beta"])
        Eta = np.asarray(sample["Eta"][0])
        beta0_series[i] = np.mean(Beta[0, :])
        eta_mean_series[i] = np.mean(Eta, axis=0)
    return beta0_series, eta_mean_series


def main() -> None:
    import tensorflow as tf
    import tensorflow_probability as tfp

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_script_path = out_dir / "compile.py"
        compile_script_path.write_text(_COMPILE_SCRIPT)
        print("compiling HmscModel once (subprocess, shared across all replicates)...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True, env=_child_env(),
        )
        init_json_path = (out_dir / "init_json_path.txt").read_text().strip()

        replicate_results = []
        for rep in range(N_REPLICATES):
            print(f"\nreplicate {rep+1}/{N_REPLICATES} ({SAMPLE_BURNIN} burn-in + "
                  f"{NUM_RETAINED} sweeps x 2 branches, production CLI path)...", flush=True)
            out_a = out_dir / f"post_a_{rep}.json"
            out_b = out_dir / f"post_b_{rep}.json"
            wall_a = _run_branch(init_json_path, str(out_a), intercept_sweep_thin=0)
            wall_b = _run_branch(init_json_path, str(out_b), intercept_sweep_thin=1)
            beta0_a, eta_a = _extract_series(str(out_a))
            beta0_b, eta_b = _extract_series(str(out_b))
            replicate_results.append({
                "wall_a": wall_a, "wall_b": wall_b,
                "beta0_a": beta0_a, "eta_a": eta_a,
                "beta0_b": beta0_b, "eta_b": eta_b,
            })
            out_a.unlink()
            out_b.unlink()
            print(f"replicate {rep} done: wall_a={wall_a:.1f}s wall_b={wall_b:.1f}s", flush=True)

    def ess(series_1d):
        return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d)).numpy())

    def ratio_for(name, extract_fn):
        ratios = []
        for r in replicate_results:
            series_a = extract_fn(r["beta0_a"], r["eta_a"])
            series_b = extract_fn(r["beta0_b"], r["eta_b"])
            ea, eb = ess(series_a), ess(series_b)
            ratios.append((eb / r["wall_b"]) / (ea / r["wall_a"]))
        ratios = np.array(ratios)
        mean = ratios.mean()
        se = ratios.std(ddof=1) / np.sqrt(len(ratios))
        ci_lo, ci_hi = mean - 1.96 * se, mean + 1.96 * se
        print(f"{name:20s} ratios across {len(ratios)} reps: {np.round(ratios, 3).tolist()}")
        print(f"{'':20s} mean={mean:.3f}  95% CI=[{ci_lo:.3f}, {ci_hi:.3f}]")
        return mean, ci_lo, ci_hi

    def correctness_check(name, extract_fn):
        """Two-sample combined-SE check (the formula fixed in the eager
        confirmation's own correctness-check bug, see
        docs/intercept_sweep_mcmc_efficiency_CONFIRMATION_2026-10-11.md's
        'generalizable lesson' section) -- must use BOTH branches' MCSE,
        not just one."""
        base_means, move_means = [], []
        for r in replicate_results:
            base = extract_fn(r["beta0_a"], r["eta_a"])
            move = extract_fn(r["beta0_b"], r["eta_b"])
            base_means.append(base.mean())
            move_means.append(move.mean())
        base_means = np.array(base_means)
        move_means = np.array(move_means)
        pooled_base_mean = base_means.mean()
        pooled_move_mean = move_means.mean()
        base_mcse = base_means.std(ddof=1) / np.sqrt(len(base_means))
        move_mcse = move_means.std(ddof=1) / np.sqrt(len(move_means))
        combined_se = np.sqrt(base_mcse ** 2 + move_mcse ** 2)
        diff = abs(pooled_move_mean - pooled_base_mean)
        tolerance = 1.96 * combined_se
        ok = bool(diff <= tolerance)
        print(f"{name:20s} base_mean={pooled_base_mean:.4f}(mcse={base_mcse:.4f}) "
              f"move_mean={pooled_move_mean:.4f}(mcse={move_mcse:.4f}) "
              f"|diff|={diff:.4f} tolerance={tolerance:.4f} -> {'OK' if ok else 'VIOLATION'}")
        return ok

    print("\n=== CORRECTNESS CHECKS (two-sample combined SE, 95%) ===")
    checks = {}
    checks["Beta[0,:]"] = correctness_check("Beta[0,:]", lambda b0, eta: b0)
    for h in range(N_FACTORS):
        checks[f"Eta[:,{h}]"] = correctness_check(f"Eta[:,{h}]", lambda b0, eta, h=h: eta[:, h])
    all_ok = all(checks.values())
    print(f"\nAll correctness checks OK: {all_ok}")

    print("\n=== PRODUCTION-PATH B/A RESULT (interceptsweep=1 vs interceptsweep=0) ===")
    summary = {}
    summary["Beta[0,:]"] = ratio_for("Beta[0,:]", lambda b0, eta: b0)
    for h in range(N_FACTORS):
        summary[f"Eta[:,{h}]"] = ratio_for(f"Eta[:,{h}]", lambda b0, eta, h=h: eta[:, h])

    print("\n=== COMPARISON TO THE EAGER-MODE VALIDATED RESULT ===")
    print("Eager-mode (examples/run_intercept_sweep_mcmc_efficiency_test_v1_seeded.py, "
          "docs/intercept_sweep_mcmc_efficiency_CONFIRMATION_2026-10-11.md): "
          "Beta[0,:] ratio mean=2.840x, 95% CI=[1.944, 3.737]")
    b0_mean, b0_lo, b0_hi = summary["Beta[0,:]"]
    print(f"Production-path result: Beta[0,:] ratio mean={b0_mean:.3f}, 95% CI=[{b0_lo:.3f}, {b0_hi:.3f}]")
    if b0_lo > 1.0:
        print("CI excludes 1.0x on the GAIN side -- production port reproduces the validated gain.")
    elif b0_hi < 1.0:
        print("CI excludes 1.0x on the REGRESSION side -- production port does NOT reproduce the gain, investigate.")
    else:
        print("CI includes 1.0x -- inconclusive at this replicate count.")

    with open("intercept_sweep_production_path_result.json", "w") as f:
        json.dump({
            "correctness": checks,
            "all_correctness_ok": all_ok,
            "ratios": {k: {"mean": v[0], "ci_lo": v[1], "ci_hi": v[2]} for k, v in summary.items()},
        }, f, indent=2)
    print("\nwrote intercept_sweep_production_path_result.json")


if __name__ == "__main__":
    main()
