"""Ordinary-fixture validation for `neural_hmsc_eta_lambda_hmc_v0_1`'s
live-sweep integration (`pyhmsc/neural/eta_lambda_augmented_sampler.py`'s
``move_mode="hmc"``), per
`docs/neural_hmsc_eta_lambda_hmc_v0_1_preregistration_2026-09-19.md`
stage 2 (disposable gate) prerequisite: mechanical/shape/finiteness
checks on the warm-started HMC integration before any real disposable-
gate run.

Uses only non-ledger, below-one-million seeds. No seed from the 850M
ledger is opened.

Spawns two subprocesses (compile, then run) rather than calling
``HmscModel.compile()`` and the harness in the same process -- see
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_augmented_sampler_validation_2026-09-14.md`'s
"In-Process `.compile()` Poisons Later Wishart Sampling" finding
(macOS/ARM64-specific, but the fresh-process pattern is followed
unconditionally throughout this protocol).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

N_SITES = 12
N_SPECIES = 5
SIMULATOR_N_FACTORS = 2
N_FACTORS = 2

_COMPILE_SCRIPT = f"""
import sys
from pathlib import Path
import numpy as np
from pyhmsc import HmscModel
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

out_dir = Path(sys.argv[1])
dataset = simulate_spatial_latent_effect_dataset(
    n_sites={N_SITES}, n_species={N_SPECIES}, n_factors={SIMULATOR_N_FACTORS},
    distribution="probit", seed=778001,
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
from pyhmsc.neural.eta_lambda_augmented_sampler import run_augmented_gibbs_sampler

out_dir = Path(sys.argv[1])
init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)

samples = run_augmented_gibbs_sampler(
    initParList[0], modelDims, modelData, priorHyperparams, rLHyperparams,
    num_samples=4, sample_burnin=5, sample_thining=1,
    move_mode="hmc", expected_nf={N_FACTORS}, on_nf_mismatch="fallback_to_classical",
    num_leapfrog_steps=5, hmc_initial_step_size=0.01, hmc_adaptation_fraction=0.5,
    rng_seed=778002, dtype=np.float64, verbose=0,
)

result = {{
    "nf_mismatch": samples["nf_mismatch"],
    "eta_shape": list(samples["Eta"].shape),
    "lambda_shape": list(samples["Lambda"].shape),
    "hmc_log_len": len(samples["hmc_log"]["accepted"]),
    "in_adaptation_phase": samples["hmc_log"]["in_adaptation_phase"],
    "step_sizes": samples["hmc_log"]["step_size"],
    "log_ratios_finite": bool(np.all(np.isfinite(samples["hmc_log"]["log_accept_ratio"])))
        if samples["hmc_log"]["log_accept_ratio"] else True,
    "eta_finite": bool(np.all(np.isfinite(samples["Eta"]))),
    "lambda_finite": bool(np.all(np.isfinite(samples["Lambda"]))),
}}
(out_dir / "result.json").write_text(json.dumps(result))
"""


def test_hmc_move_end_to_end_shape_and_bookkeeping(tmp_path):
    compile_script = tmp_path / "compile_fixture.py"
    compile_script.write_text(_COMPILE_SCRIPT)
    run_script = tmp_path / "run_harness.py"
    run_script.write_text(_RUN_SCRIPT)

    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    subprocess.run(
        [sys.executable, str(compile_script), str(tmp_path)],
        check=True, cwd=REPO_ROOT, timeout=300, env=env,
    )
    subprocess.run(
        [sys.executable, str(run_script), str(tmp_path)],
        check=True, cwd=REPO_ROOT, timeout=300, env=env,
    )

    result = json.loads((tmp_path / "result.json").read_text())

    assert result["nf_mismatch"] is None, (
        "nf drifted away from the expected value during this tiny fixture's burn-in -- "
        "not itself a harness bug (see the module docstring), but it means this run "
        "cannot validate the HMC move's bookkeeping and should be re-seeded."
    )
    assert result["eta_shape"] == [4, N_SITES, N_FACTORS]
    assert result["lambda_shape"] == [4, N_FACTORS, N_SPECIES]

    # 4 post-burnin sweeps (sample_burnin=5, step_num=5+4*1=9 -> n=5..8),
    # one HMC move each.
    assert result["hmc_log_len"] == 4
    assert result["in_adaptation_phase"] == [True, True, False, False]  # 0.5 adaptation fraction of 4
    assert len(result["step_sizes"]) == 4
    assert all(s > 0.0 for s in result["step_sizes"])

    assert result["log_ratios_finite"]
    assert result["eta_finite"]
    assert result["lambda_finite"]
