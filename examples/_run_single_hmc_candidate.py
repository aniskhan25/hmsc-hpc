"""Run exactly one ``run_transport_hmc`` candidate (``identity`` or
``flow_transport``) in its own process, and save the result to an ``.npz``.

Extracted out of ``examples/run_flow_transport_v0_1_fixed_validation.py``
after that script hit a rare-but-recurring ``tf.errors.AlreadyExistsError``
("Resource ... TemporaryVariableOp ... ALREADY_EXISTS", a nested-while_loop-
gradient resource-naming clash) when calling ``run_transport_hmc`` more than
once in the same long-lived process. A plain retry-on-failure wrapper was
tried first, but the failure recurred on consecutive attempts specifically
for the *second* context processed in one run (after two clean calls for the
first context) -- consistent with the collision becoming more likely as more
prior HMC calls accumulate in the same process's TensorFlow runtime state,
not a uniformly-rare independent-per-call flake. Since the real Fixed
Validation run makes 54 such calls (27 contexts x 2 candidates) in one
process, retry-only was judged too fragile for an hours-long LUMI job.
Process isolation sidesteps the mechanism entirely: each call gets a fresh
TensorFlow runtime with no accumulated internal state to collide with,
mirroring how ``HmscModel.sample()`` already isolates the classical Gibbs
sampler in its own subprocess (``python -m hmsc.run_gibbs_sampler``).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Forces this repo's own `pyhmsc` package to resolve ahead of any other
# `pyhmsc` on the interpreter's default path. On LUMI, this script's
# PYTHONPATH is not reliable: `sys.executable` there is a Singularity-
# wrapped launcher, and a plain (non-`SINGULARITYENV_`-prefixed) PYTHONPATH
# set via `subprocess.run(..., env=...)` on a nested subprocess spawn did
# not propagate into the container -- confirmed directly (a diagnostic
# print of `pyhmsc.__file__` resolved to
# ``<venv>/lib64/python3.10/site-packages/pyhmsc/__init__.py``, an older,
# separately pip-installed copy of the package with no ``neural``
# subpackage at all, not this checkout's own ``pyhmsc/``). Manipulating
# `sys.path` directly, inside the already-running interpreter, sidesteps
# environment-variable propagation entirely.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf

from pyhmsc.neural.fixed_effect_probit_oracle import fixed_effect_exact_log_target
from pyhmsc.neural.flow_transport import (
    FlowTransport,
    make_transport_target_log_prob_fn,
    run_transport_hmc,
)

N_COVARIATES = 3


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=["identity", "flow_transport"], required=True)
    parser.add_argument("--input-npz", required=True, help="contains X, Y, beta_scale")
    parser.add_argument("--output-npz", required=True)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--hidden-units", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--n-blocks", type=int, default=2)
    parser.add_argument("--n-ode-steps", type=int, default=16)
    parser.add_argument("--network-seed", type=int, required=True)
    parser.add_argument("--num-results", type=int, required=True)
    parser.add_argument("--num-burnin-steps", type=int, required=True)
    parser.add_argument("--num-leapfrog-steps", type=int, required=True)
    parser.add_argument("--step-size", type=float, required=True)
    parser.add_argument("--target-accept-prob", type=float, required=True)
    parser.add_argument("--chains", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    payload = np.load(args.input_npz)
    X = payload["X"]  # [n_sites, n_covariates] (with intercept column already included)
    Y = payload["Y"]  # [n_sites, n_species]
    beta_scale = float(payload["beta_scale"])
    n_species = Y.shape[1]

    X64 = tf.constant(X, dtype=tf.float64)
    Y64 = tf.constant(Y, dtype=tf.float64)
    initial_state = tf.zeros([args.chains, N_COVARIATES, n_species], dtype=tf.float64)

    if args.candidate == "identity":
        target = make_transport_target_log_prob_fn(
            fixed_effect_exact_log_target, X64, Y64, beta_scale, transport=None
        )
    else:
        if not args.checkpoint_path:
            raise ValueError("--checkpoint-path is required for candidate=flow_transport")
        tf.random.set_seed(args.network_seed)
        transport = FlowTransport(
            n_covariates=N_COVARIATES,
            hidden_units=args.hidden_units,
            num_heads=args.num_heads,
            n_blocks=args.n_blocks,
            n_ode_steps=args.n_ode_steps,
        )
        X32 = tf.constant(X[None, :, :], dtype=tf.float32)
        Y32 = tf.constant(Y[None, :, :], dtype=tf.float32)
        context_vector = transport.encode_context(X32, Y32)
        transport.forward(tf.zeros([1, N_COVARIATES, n_species], dtype=tf.float64), context_vector)
        checkpoint = tf.train.Checkpoint(transport=transport)
        checkpoint.restore(args.checkpoint_path).expect_partial()
        context_vector = transport.encode_context(X32, Y32)
        target = make_transport_target_log_prob_fn(
            fixed_effect_exact_log_target,
            X64,
            Y64,
            beta_scale,
            transport=transport,
            context=context_vector,
        )

    t0 = time.time()
    samples, acceptance = run_transport_hmc(
        target,
        initial_state,
        num_results=args.num_results,
        num_burnin_steps=args.num_burnin_steps,
        num_leapfrog_steps=args.num_leapfrog_steps,
        step_size=args.step_size,
        target_accept_prob=args.target_accept_prob,
        seed=args.seed,
    )
    wall_clock_seconds = time.time() - t0

    if args.candidate == "flow_transport":
        # Transform every draw through the transport once, in this same
        # process, so the caller receives Beta-space draws directly for
        # both candidates (identity's state is already Beta).
        flat_z = tf.reshape(samples, [args.num_results * args.chains, N_COVARIATES, n_species])
        flat_beta = transport.forward(tf.cast(flat_z, tf.float64), context_vector)
        beta_samples = tf.reshape(
            flat_beta, [args.num_results, args.chains, N_COVARIATES, n_species]
        ).numpy()
    else:
        beta_samples = samples.numpy()

    np.savez(
        args.output_npz,
        beta_samples=beta_samples,
        acceptance=acceptance.numpy(),
        wall_clock_seconds=wall_clock_seconds,
    )
    print(
        f"candidate={args.candidate} finite={bool(np.isfinite(beta_samples).all())} "
        f"wall_clock_seconds={wall_clock_seconds:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
