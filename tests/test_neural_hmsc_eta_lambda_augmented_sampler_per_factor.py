"""Ordinary-fixture validation for the per-factor block redesign's harness
changes (`pyhmsc/neural/eta_lambda_augmented_sampler.py`'s
``move_mode="per_factor"``), per
``docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_block_redesign_preregistration_2026-09-17.md``
stage 1: "shape/smoke tests confirming the residual/slicing bookkeeping
is correct."

Uses only non-ledger, below-one-million seeds. No candidate is trained
here -- these are mechanical/shape/finiteness/internal-consistency
checks, matching this project's established "ordinary fixture" bar.

The end-to-end test spawns two subprocesses (compile, then run) rather
than calling ``HmscModel.compile()`` and the harness (which calls
``updateGammaV``'s ``tfd.WishartTriL.sample()`` every sweep) in the same
process -- see
``docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_augmented_sampler_validation_2026-09-14.md``'s
"In-Process `.compile()` Poisons Later Wishart Sampling" finding
(macOS/ARM64-specific, but the fresh-process pattern is followed
unconditionally throughout this protocol, matching how
``HmscModel.sample()``'s own production architecture already works).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from pyhmsc.neural.eta_lambda_augmented_sampler import _residualize_for_factor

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
    distribution="probit", seed=777001,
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
np.save(out_dir / "X.npy", dataset.X.to_numpy())
np.save(out_dir / "Y.npy", dataset.Y.to_numpy())
(out_dir / "init_json_path.txt").write_text(str(compiled.init_json))
"""

_RUN_SCRIPT = f"""
import json
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from hmsc.utils.export_native_utils import load_native_params
from pyhmsc.neural.eta_lambda_joint_proposal import EtaLambdaFlowProposal
from pyhmsc.neural.eta_lambda_augmented_sampler import run_augmented_gibbs_sampler

out_dir = Path(sys.argv[1])
init_json = (out_dir / "init_json_path.txt").read_text().strip()
modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
    load_native_params(init_json)
)

X = np.load(out_dir / "X.npy")
Y = np.load(out_dir / "Y.npy")
X_tensor = tf.constant(X[None, :, :], dtype=tf.float32)
Y_tensor = tf.constant(Y[None, :, :], dtype=tf.float32)

tf.random.set_seed(777002)
proposal = EtaLambdaFlowProposal(
    n_sites={N_SITES}, n_species={N_SPECIES}, nf=1, hidden_units=16,
    n_autoregressive_steps=2, made_hidden_units=(16, 16),
)
dummy_ctx = proposal.encode_context(X_tensor, Y_tensor, factor_scale=tf.zeros([1, 1], dtype=tf.float32))
_ = proposal.log_prob_from_context(
    tf.zeros([1, {N_SITES}, 1], dtype=tf.float32),
    tf.zeros([1, 1, {N_SPECIES}], dtype=tf.float32),
    dummy_ctx,
)

samples = run_augmented_gibbs_sampler(
    initParList[0], modelDims, modelData, priorHyperparams, rLHyperparams,
    num_samples=2, sample_burnin=3, sample_thining=1,
    proposal=proposal, move_mode="per_factor", X_tensor=X_tensor, Y_tensor=Y_tensor,
    expected_nf={N_FACTORS}, on_nf_mismatch="fallback_to_classical",
    rng_seed=777003, dtype=np.float64, verbose=0,
)

result = {{
    "nf_mismatch": samples["nf_mismatch"],
    "eta_shape": list(samples["Eta"].shape),
    "lambda_shape": list(samples["Lambda"].shape),
    "mh_log_len": len(samples["mh_log"]["accepted"]),
    "factor_values": samples["mh_log"]["factor"],
    "log_ratios_finite": bool(np.all(np.isfinite(samples["mh_log"]["log_accept_ratio"])))
        if samples["mh_log"]["log_accept_ratio"] else True,
    "eta_finite": bool(np.all(np.isfinite(samples["Eta"]))),
    "lambda_finite": bool(np.all(np.isfinite(samples["Lambda"]))),
}}
(out_dir / "result.json").write_text(json.dumps(result))
"""


def test_residualize_for_factor_matches_hand_computation():
    """Directly checks ``R_h = Z - sum_{{h' != h}} Eta[:, h'] (x)
    Lambda[h', :]`` against a hand-computed value for a small ``nf=3``
    example -- the exact bookkeeping formula the block-redesign
    preregistration derives, independent of the harness's own
    end-to-end wiring."""
    n_sites, n_species, nf = 4, 3, 3
    rng = np.random.default_rng(7)
    Eta = tf.constant(rng.normal(size=(n_sites, nf)), dtype=tf.float64)
    Lambda = tf.constant(rng.normal(size=(nf, n_species)), dtype=tf.float64)
    Z = tf.constant(rng.normal(size=(n_sites, n_species)), dtype=tf.float64)

    full = (Eta.numpy() @ Lambda.numpy())
    for h in range(nf):
        this_factor = np.outer(Eta.numpy()[:, h], Lambda.numpy()[h, :])
        expected = Z.numpy() - (full - this_factor)
        got = _residualize_for_factor(Z, Eta, Lambda, h).numpy()
        np.testing.assert_allclose(got, expected, atol=1e-10)

    # h=0 special case: removing factor 0 from a single-factor system
    # should residualize down to exactly Z (nothing left to subtract).
    Eta1 = tf.constant(rng.normal(size=(n_sites, 1)), dtype=tf.float64)
    Lambda1 = tf.constant(rng.normal(size=(1, n_species)), dtype=tf.float64)
    Z1 = tf.constant(rng.normal(size=(n_sites, n_species)), dtype=tf.float64)
    np.testing.assert_allclose(
        _residualize_for_factor(Z1, Eta1, Lambda1, 0).numpy(), Z1.numpy(), atol=1e-10
    )


def test_per_factor_harness_end_to_end_shape_and_bookkeeping(tmp_path):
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
        "cannot validate the per-factor move's bookkeeping and should be re-seeded."
    )
    assert result["eta_shape"] == [2, N_SITES, N_FACTORS]
    assert result["lambda_shape"] == [2, N_FACTORS, N_SPECIES]

    # 2 post-burnin sweeps (sample_burnin=3, step_num=3+2*1=5 -> n=3,4),
    # N_FACTORS sequential per-factor moves each.
    expected_moves = 2 * N_FACTORS
    assert result["mh_log_len"] == expected_moves
    assert result["factor_values"] == list(range(N_FACTORS)) * 2

    assert result["log_ratios_finite"]
    assert result["eta_finite"]
    assert result["lambda_finite"]
