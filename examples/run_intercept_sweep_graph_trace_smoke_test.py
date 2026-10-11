"""Graph-trace integration smoke test for the Intercept-Sweep production
port (hmsc/updaters/updateInterceptSweep.py, --interceptsweep CLI flag in
hmsc/run_gibbs_sampler.py), per step 2 of the approved plan
(/Users/anisr/.claude/plans/this-is-a-repo-soft-turtle.md). Mirrors
examples/run_lie_jump_production_path_efficiency_test.py's own small-scale
smoke-test precedent (docs/lie_jump_production_port_result_2026-10-05.md).

Not an efficiency claim -- that is step 4 (LUMI, N=10, full 60/15/3 scale).
This only checks the real `python -m hmsc.run_gibbs_sampler` CLI path runs
end-to-end without error and produces finite output, for:
  1. --interceptsweep 0 (baseline, must be unaffected)
  2. --interceptsweep 1 (the new move alone)
  3. --liejump 1 --interceptsweep 1 together (checking for any tracing
     conflict between the two moves sharing the same sweep -- a
     correctness/no-crash check only, not a combined-gain claim)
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

N_SITES = 20
N_SPECIES = 6
N_FACTORS = 3
SAMPLE_BURNIN = 20
NUM_RETAINED = 20
SEED_SIMULATE = 70700001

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


def _run_cli(init_json_path: str, out_json_path: str, lie_jump_thin: int, intercept_sweep_thin: int):
    result = subprocess.run(
        [
            sys.executable, "-m", "hmsc.run_gibbs_sampler",
            "--input", init_json_path, "--output", out_json_path,
            "--samples", str(NUM_RETAINED), "--transient", str(SAMPLE_BURNIN),
            "--thin", "1",
            "--liejump", str(lie_jump_thin),
            "--interceptsweep", str(intercept_sweep_thin),
            "--verbose", "100000",
        ],
        cwd=REPO_ROOT, check=True, env=_child_env(),
        capture_output=True, text=True,
    )
    if not _WALL_TIME_RE.search(result.stdout):
        raise RuntimeError(f"could not parse wall-clock time from stdout:\n{result.stdout}\n{result.stderr}")


def _check_all_finite(post_json_path: str) -> int:
    with open(post_json_path, "r") as f:
        post = json.load(f)
    chain = post["0"]
    n_checked = 0

    def walk(x):
        nonlocal n_checked
        if isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (int, float)):
            n_checked += 1
            assert np.isfinite(x), f"non-finite value found: {x}"

    for sample in chain.values():
        for key in ("Beta", "Eta", "Lambda", "Gamma", "sigma"):
            if key in sample:
                walk(sample[key])
    return n_checked


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        compile_script_path = out_dir / "compile.py"
        compile_script_path.write_text(_COMPILE_SCRIPT)
        print("compiling small HmscModel...", flush=True)
        subprocess.run(
            [sys.executable, str(compile_script_path), str(out_dir)],
            cwd=REPO_ROOT, check=True, env=_child_env(),
        )
        init_json_path = (out_dir / "init_json_path.txt").read_text().strip()

        scenarios = [
            ("baseline (liejump=0, interceptsweep=0)", 0, 0),
            ("interceptsweep=1 alone", 0, 1),
            ("liejump=1 AND interceptsweep=1 together", 1, 1),
        ]
        for name, lj, isw in scenarios:
            print(f"\nrunning scenario: {name}...", flush=True)
            out_path = out_dir / f"post_{lj}_{isw}.json"
            _run_cli(init_json_path, str(out_path), lie_jump_thin=lj, intercept_sweep_thin=isw)
            n_checked = _check_all_finite(str(out_path))
            print(f"  OK -- ran without error, {n_checked} scalar output values checked, all finite")
            out_path.unlink()

        print("\nALL SCENARIOS PASSED.")


if __name__ == "__main__":
    main()
