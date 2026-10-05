"""Step 3 of the Lie-Jump production-port plan (see
/Users/anisr/.claude/plans/this-is-a-repo-soft-turtle.md, approved
2026-10-05): confirm the graph-mode port into `hmsc/gibbs_sampler.py`
(`hmsc/updaters/updateLieJump.py`, `--liejump` CLI flag in
`hmsc/run_gibbs_sampler.py`) reproduces the validated 2.5x-3.8x ESS/sec
gain, this time running through the REAL production
`python -m hmsc.run_gibbs_sampler` path -- not the hand-rolled eager
test-script loop used for every efficiency measurement earlier in this
session (e.g. `examples/run_lie_jump_mcmc_efficiency_test_v2_seeded.py`).

Same model scale as all of this research line's efficiency tests (60
sites, 15 species, 3 factors, 1000-sweep burn-in, 4000 retained sweeps),
N=10 replicates. Production's own RNG seeding path is currently commented
out (confirmed earlier this session), so no explicit seeding is used here
-- each of the 20 subprocess invocations (10 replicates x 2 branches) is
a genuinely independent process with its own unseeded TF global state,
which is sufficient for independent replicates (not for point-for-point
reproducibility, which isn't needed for this confirmation).

Timing uses the exact wall-clock the CLI itself reports ("X chains
completed in Y sec"), which already excludes the one-time TF graph
tracing/compile cost (reported separately as "TF graph initialized in
Y sec") -- matching how every other efficiency comparison in this
session excluded one-time setup cost from the ESS/sec ratio.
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
SEED_SIMULATE = 55500001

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


def _run_branch(init_json_path: str, out_json_path: str, lie_jump_thin: int) -> float:
    result = subprocess.run(
        [
            sys.executable, "-m", "hmsc.run_gibbs_sampler",
            "--input", init_json_path, "--output", out_json_path,
            "--samples", str(NUM_RETAINED), "--transient", str(SAMPLE_BURNIN),
            "--thin", "1", "--liejump", str(lie_jump_thin), "--verbose", "100000",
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
    trace_series = np.empty(n_samples)
    tau_series = np.empty((n_samples, N_FACTORS))
    delta_series = np.empty((n_samples, N_FACTORS))
    for i in range(n_samples):
        sample = chain[str(i)]
        Lambda = np.asarray(sample["Lambda"][0])
        Delta = np.asarray(sample["Delta"][0]).reshape(-1)
        trace_series[i] = np.sum(Lambda ** 2)
        tau_series[i] = np.cumprod(Delta)
        delta_series[i] = Delta
    return trace_series, tau_series, delta_series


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
            wall_a = _run_branch(init_json_path, str(out_a), lie_jump_thin=0)
            wall_b = _run_branch(init_json_path, str(out_b), lie_jump_thin=1)
            trace_a, tau_a, delta_a = _extract_series(str(out_a))
            trace_b, tau_b, delta_b = _extract_series(str(out_b))
            replicate_results.append({
                "wall_a": wall_a, "wall_b": wall_b,
                "trace_a": trace_a, "tau_a": tau_a, "delta_a": delta_a,
                "trace_b": trace_b, "tau_b": tau_b, "delta_b": delta_b,
            })
            out_a.unlink()
            out_b.unlink()
            print(f"replicate {rep} done: wall_a={wall_a:.1f}s wall_b={wall_b:.1f}s", flush=True)

    def ess(series_1d):
        return float(tfp.mcmc.effective_sample_size(tf.constant(series_1d)).numpy())

    def ratio_for(name, extract_fn):
        ratios = []
        for r in replicate_results:
            series_a = extract_fn(r["trace_a"], r["tau_a"], r["delta_a"])
            series_b = extract_fn(r["trace_b"], r["tau_b"], r["delta_b"])
            ea, eb = ess(series_a), ess(series_b)
            ratios.append((eb / r["wall_b"]) / (ea / r["wall_a"]))
        ratios = np.array(ratios)
        mean = ratios.mean()
        se = ratios.std(ddof=1) / np.sqrt(len(ratios))
        ci_lo, ci_hi = mean - 1.96 * se, mean + 1.96 * se
        print(f"{name:20s} ratios across {len(ratios)} reps: {np.round(ratios, 3).tolist()}")
        print(f"{'':20s} mean={mean:.3f}  95% CI=[{ci_lo:.3f}, {ci_hi:.3f}]")
        return mean, ci_lo, ci_hi

    print("\n=== PRODUCTION-PATH B/A RESULT (lie_jump_thin=1 vs lie_jump_thin=0) ===")
    summary = {}
    summary["trace(Lambda^T Lambda)"] = ratio_for("trace", lambda t, tau, d: t)
    for h in range(N_FACTORS):
        summary[f"tau[{h}]"] = ratio_for(f"tau[{h}]", lambda t, tau, d, h=h: tau[:, h])
        summary[f"Delta[{h}]"] = ratio_for(f"Delta[{h}]", lambda t, tau, d, h=h: d[:, h])

    print("\n=== COMPARISON TO THE EAGER-MODE VALIDATED RESULT ===")
    print("Eager-mode (examples/run_lie_jump_mcmc_efficiency_test_v2_seeded.py, "
          "docs/lie_jump_mcmc_efficiency_test_CORRECTION_2026-10-02.md): "
          "trace ratio mean=3.103x, 95% CI=[1.067, 5.139]")
    trace_mean, trace_lo, trace_hi = summary["trace(Lambda^T Lambda)"]
    print(f"Production-path result: trace ratio mean={trace_mean:.3f}, 95% CI=[{trace_lo:.3f}, {trace_hi:.3f}]")
    if trace_lo > 1.0:
        print("CI excludes 1.0x on the GAIN side -- production port reproduces the validated gain.")
    elif trace_hi < 1.0:
        print("CI excludes 1.0x on the REGRESSION side -- production port does NOT reproduce the gain, investigate.")
    else:
        print("CI includes 1.0x -- inconclusive at this replicate count.")


if __name__ == "__main__":
    main()
