"""Fixed Validation Gates for the flow-matching transport-HMC candidate
(``neural_hmsc_flow_transport_v0_1``).

Scores the Fixed Validation Gates section of
``docs/neural_hmsc_flow_transport_v0_1_preregistration_2026-08-04.md``
against the trained checkpoint from production training (see
``docs/neural_hmsc_flow_transport_v0_1_production_training_complete_2026-09-05.md``).
Opens the sealed ``822M`` fixed-validation seed block reserved in
``docs/neural_hmsc_flow_transport_v0_1_seed_audit_2026-08-04.json.md``.

Three of the four frozen candidates are run here (``native_gibbs``,
``identity_hmc``, ``flow_transport_hmc``). ``warm_start_only`` is a frozen
control per the preregistration's "Frozen Candidate and Controls" table, but
no Fixed Validation gate is scored against it -- it exists for a later
retrospective (separating warm-start benefit from transport benefit), not
for this pass/fail decision -- so it is not run by this script.

Unlike NIS-HMSC's fixed validation (``examples/run_nis_hmsc_v0_1_fixed_validation.py``),
``identity_hmc`` and ``flow_transport_hmc`` draws need no self-normalized-
importance-weighting machinery: every retained HMC sample is already a
properly-weighted posterior draw (Metropolis correction against the exact
oracle target), so posterior means/quantiles/predictive probabilities here
use plain ``np.mean``/``np.quantile``, not ``snis_weighted_mean``/
``weighted_quantile``.

Each ``identity_hmc``/``flow_transport_hmc`` HMC run executes in its own
subprocess (``examples/_run_single_hmc_candidate.py``), not in-process.
Local smoke testing hit a recurring ``tf.errors.AlreadyExistsError``
("Resource ... TemporaryVariableOp ... ALREADY_EXISTS", a nested-while_loop-
gradient resource-naming clash) when calling ``run_transport_hmc`` more than
once in the same process: two calls for the first context succeeded
cleanly, then both calls for the second context failed on this error twice
in a row, exhausting a 3-attempt retry wrapper. This pattern -- clean early,
then failing repeatedly once more prior HMC calls have accumulated in the
same process -- reads as a genuine TensorFlow internal resource-collision
issue that gets more likely with process lifetime, not a uniformly-rare
independent flake, so a real Fixed Validation run (54 such calls in one
process without isolation) could not be trusted to finish reliably.
Subprocess isolation sidesteps the mechanism entirely: each call gets a
fresh TensorFlow runtime with no accumulated state to collide with,
mirroring how ``HmscModel.sample()`` already isolates the classical Gibbs
sampler in its own subprocess.

Gaps in the preregistration filled here for the first time, same pattern as
every prior script in this protocol:

1. **HMC sample count** (``num_results``/``num_burnin_steps``, frozen
   nowhere). Real cost was benchmarked directly on LUMI (not extrapolated
   from local timing, which was confounded by memory pressure on a 16GB
   laptop -- see the commit history for the full diagnostic): wall-clock
   grows roughly linearly at ~2.25s per (result, burn-in) pair beyond a
   ~180s per-call retrace overhead (``run_transport_hmc`` builds a fresh
   ``@tf.function`` every call), and peak memory grows at ~0.955GB per
   (result, burn-in) pair. Measured directly: N=50 -> 313.7s/60.7GB; N=100 ->
   403.1s/108.1GB. N=100 (100 results, 100 burn-in, 4 chains -> 400 pooled
   draws per candidate per context) was chosen as a real, affordable sample
   size: ~403s x 2 candidates x 27 contexts =~ 6.0h of HMC generation, well
   within a single LUMI job.
2. **Post-warmup acceptance aggregation.** The preregistration names the
   ``[0.50, 0.95]`` acceptance gate without specifying how per-context
   acceptance aggregates across the 27 contexts. This script uses the mean
   across contexts, matching NIS-HMSC's own precedent for its
   otherwise-unspecified-aggregation ESS-ratio gate (only gates the
   preregistration explicitly calls "median" -- interval overlap, efficiency
   ratio -- use median here too).
3. **Efficiency gate operationalization.** "Time-to-target-ESS" and
   "ESS/second" are estimated from one fixed-length run per candidate (not a
   literal run-until-target-ESS loop), the same approximation NIS-HMSC's
   "evals_per_ess" metric already used: a candidate's wall-clock divided by
   its achieved minimum bulk ESS estimates the time it would take to reach
   any fixed target ESS under stationary mixing behavior.
4. **HMC momentum seed derivation.** The seed audit reserves only 2 values
   total for "HMC momentum/warmup" (``820900003``/``820900004``, shared
   across every stage of this protocol, mirroring the flow-network/shuffle
   seed pair's identical reuse in disposable/production). Per the seed
   audit's own role rule, this seed governs "HMC momentum resampling and
   dual-averaging step-size adaptation only; not a target-distribution
   parameter" -- varying it cannot change what the correct target is, only
   which valid samples get drawn, so a per-context integer offset from the
   single reserved value (``HMC_MOMENTUM_SEED + context_index``) is used
   without opening any new top-level seed.

This is real compute (27 contexts x native-Gibbs teacher generation, plus 27
x 2 real HMC runs at N=100) and belongs on LUMI (see
``docs/lumi_flow_transport_v0_1_fixed_validation_sbatch.sh``), not a laptop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from pyhmsc import HmscModel
from pyhmsc.neural.generative_iid_mcmc import bulk_ess_values, split_rhat_values
from pyhmsc.neural.importance_sampling import interval_overlap, snis_predictive_probability
from pyhmsc.neural.simulator import simulate_fixed_effect_dataset

HMC_HELPER_SCRIPT = Path(__file__).resolve().parent / "_run_single_hmc_candidate.py"
REPO_ROOT = Path(__file__).resolve().parent.parent

N_SITES = 40
N_SPECIES = 75
N_COVARIATES = 3
BETA_SCALE = 0.75

# Identical to every prior script in this protocol -- must match exactly,
# since fixed-validation contexts must be drawn from the same frozen
# factorial the flow was trained on.
COVARIATE_SHIFT_LEVELS = {
    "none": {"covariate_mean": 0.0, "covariate_scale": 1.0},
    "moderate": {"covariate_mean": 1.0, "covariate_scale": 1.25},
    "strong": {"covariate_mean": 2.0, "covariate_scale": 1.5},
}
PREVALENCE_LEVELS = {
    "rare": -1.5,
    "moderate": 0.0,
    "common": 1.5,
}
CELLS = [
    (shift, prevalence)
    for shift in COVARIATE_SHIFT_LEVELS
    for prevalence in PREVALENCE_LEVELS
]
assert len(CELLS) == 9

FULL_N_CONTEXTS = 27  # 3 per cell
FIXED_VALIDATION_CONTEXT_SEEDS = list(range(822000001, 822000001 + FULL_N_CONTEXTS))
# 4 distinct teacher seeds per context (matching the disposable-gate's/
# production-training's one-sample()-call-per-chain convention).
FIXED_VALIDATION_TEACHER_SEED_BLOCKS = [
    list(range(822100001 + 4 * i, 822100001 + 4 * i + 4)) for i in range(FULL_N_CONTEXTS)
]

# Reused unchanged from production training's already-confirmed settings.
NATIVE_GIBBS_SAMPLES = 500
NATIVE_GIBBS_TRANSIENT = 40000
NATIVE_GIBBS_THIN = 80
NATIVE_GIBBS_CHAINS = 4
NATIVE_GIBBS_TOTAL_SWEEPS_PER_CHAIN = NATIVE_GIBBS_TRANSIENT + NATIVE_GIBBS_SAMPLES * NATIVE_GIBBS_THIN
RHAT_MAX = 1.05
ESS_MIN = 200.0

# HMC settings: leapfrog/target-accept frozen by the preregistration;
# num_results/num_burnin_steps/step_size are gaps filled here (see module
# docstring point 1).
HMC_NUM_RESULTS = 100
HMC_NUM_BURNIN_STEPS = 100
HMC_NUM_LEAPFROG_STEPS = 10
HMC_STEP_SIZE = 0.05
HMC_TARGET_ACCEPT_PROB = 0.80
HMC_CHAINS = 4

# Protocol-wide seeds, reused identically from disposable gate/production
# training (not new values for this stage).
NETWORK_SEED = 820900001
SHUFFLE_SEED = 820900002
HMC_MOMENTUM_SEED = 820900003

HIDDEN_UNITS = 64
NUM_HEADS = 4
N_BLOCKS = 2
N_ODE_STEPS = 16

# Frozen Fixed Validation Gates.
NATIVE_RHAT_MAX = 1.05
NATIVE_ESS_MIN = 200.0
ACCEPTANCE_RANGE = (0.50, 0.95)
MEAN_CORRELATION_MIN = 0.95
TRUTH_RMSE_RATIO_MAX = 1.10
SBC_COVERAGE_RANGE = (0.925, 0.975)
INTERVAL_OVERLAP_MIN = 0.80
PROPER_SCORE_RATIO_MAX = 1.05
TIME_TO_TARGET_ESS_RATIO_MAX = 0.75  # flow_transport_hmc vs native_gibbs
ESS_PER_SECOND_RATIO_MIN = 1.10  # flow_transport_hmc vs identity_hmc


def _array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _design_matrix(dataset) -> np.ndarray:
    raw = dataset.X.to_numpy()
    return np.column_stack([np.ones(raw.shape[0]), raw])


def _generate_fixed_validation_corpus(n_contexts: int) -> list[dict]:
    if n_contexts <= 0 or n_contexts > FULL_N_CONTEXTS:
        raise ValueError(f"n_contexts must be in (0, {FULL_N_CONTEXTS}]")
    contexts_per_cell = FULL_N_CONTEXTS // len(CELLS)
    cell_order = [cell for cell in CELLS for _ in range(contexts_per_cell)]
    contexts = []
    for index in range(n_contexts):
        shift, prevalence = cell_order[index]
        shift_params = COVARIATE_SHIFT_LEVELS[shift]
        context_seed = FIXED_VALIDATION_CONTEXT_SEEDS[index]
        teacher_seeds = FIXED_VALIDATION_TEACHER_SEED_BLOCKS[index]
        dataset = simulate_fixed_effect_dataset(
            n_sites=N_SITES,
            n_species=N_SPECIES,
            distribution="probit",
            seed=context_seed,
            beta_scale=BETA_SCALE,
            covariate_mean=shift_params["covariate_mean"],
            covariate_scale=shift_params["covariate_scale"],
            intercept_mean=PREVALENCE_LEVELS[prevalence],
        )
        contexts.append(
            {
                "cell": {"covariate_shift": shift, "prevalence": prevalence},
                "context_seed": context_seed,
                "teacher_seeds": teacher_seeds,
                "dataset": dataset,
                "design": _design_matrix(dataset),
                "fingerprint": _array_sha256(
                    dataset.X.to_numpy(), dataset.Y.to_numpy(), dataset.truth_beta.to_numpy()
                ),
            }
        )
    return contexts


def _run_native_gibbs(dataset, teacher_seeds: list[int], workdir: Path) -> np.ndarray:
    chain_draws = []
    for chain_index, teacher_seed in enumerate(teacher_seeds):
        model = HmscModel(Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit")
        fit = model.sample(
            samples=NATIVE_GIBBS_SAMPLES,
            transient=NATIVE_GIBBS_TRANSIENT,
            thin=NATIVE_GIBBS_THIN,
            chains=1,
            init="python-native",
            verbose=NATIVE_GIBBS_SAMPLES * NATIVE_GIBBS_THIN + NATIVE_GIBBS_TRANSIENT,
            workdir=workdir / f"chain_{chain_index}",
            rng_seed=teacher_seed,
        )
        chain_draws.append(fit.beta_samples())
    return np.concatenate(chain_draws, axis=0)  # [chains, draws, n_covariates, n_species]


def _control_validity(draws: np.ndarray) -> dict:
    flat = draws.reshape(draws.shape[0], draws.shape[1], -1)
    rhat = split_rhat_values(flat)
    ess = bulk_ess_values(flat)
    max_rhat = float(np.max(rhat))
    min_ess = float(np.min(ess))
    valid = bool(max_rhat <= RHAT_MAX and min_ess >= ESS_MIN)
    return {"max_split_rhat": max_rhat, "min_bulk_ess": min_ess, "valid": valid}


def _min_bulk_ess(beta_draws_by_chain: np.ndarray) -> float:
    """``beta_draws_by_chain``: ``[chains, draws, n_covariates, n_species]``."""
    flat = beta_draws_by_chain.reshape(
        beta_draws_by_chain.shape[0], beta_draws_by_chain.shape[1], -1
    )
    return float(np.min(bulk_ess_values(flat)))


def _run_hmc_candidate(
    candidate: str,
    design: np.ndarray,
    Y: np.ndarray,
    *,
    checkpoint_path: str | None,
    hidden_units: int,
    num_results: int,
    num_burnin_steps: int,
    seed: int,
    workdir: Path,
    max_attempts: int = 3,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Runs one HMC candidate (``identity`` or ``flow_transport``) in its own
    subprocess via ``examples/_run_single_hmc_candidate.py`` (see that
    script's and this module's docstrings for why process isolation is
    needed rather than an in-process retry).

    Returns ``(beta_samples, acceptance, wall_clock_seconds)``, with
    ``beta_samples`` shaped ``[num_results, chains, n_covariates,
    n_species]`` -- already in Beta-space for both candidates (the
    subprocess applies the transport internally for ``flow_transport``).
    """
    workdir.mkdir(parents=True, exist_ok=True)
    input_npz = workdir / f"{candidate}_input.npz"
    output_npz = workdir / f"{candidate}_output.npz"
    np.savez(input_npz, X=design, Y=Y, beta_scale=BETA_SCALE)

    command = [
        sys.executable,
        str(HMC_HELPER_SCRIPT),
        "--candidate",
        candidate,
        "--input-npz",
        str(input_npz),
        "--output-npz",
        str(output_npz),
        "--hidden-units",
        str(hidden_units),
        "--network-seed",
        str(NETWORK_SEED),
        "--num-results",
        str(num_results),
        "--num-burnin-steps",
        str(num_burnin_steps),
        "--num-leapfrog-steps",
        str(HMC_NUM_LEAPFROG_STEPS),
        "--step-size",
        str(HMC_STEP_SIZE),
        "--target-accept-prob",
        str(HMC_TARGET_ACCEPT_PROB),
        "--chains",
        str(HMC_CHAINS),
        "--seed",
        str(seed),
    ]
    if candidate == "flow_transport":
        command += ["--checkpoint-path", checkpoint_path]

    # Explicitly construct PYTHONPATH as a secondary defense (harmless
    # elsewhere; on LUMI the real fix is in the subprocess script itself).
    # A first attempt assumed subprocess.run's default env inheritance
    # simply wasn't forwarding PYTHONPATH under LUMI's Singularity-wrapped
    # `python3`, but that was wrong: a direct diagnostic (printing
    # `pyhmsc.__file__` from inside the subprocess) showed the interpreter
    # resolving `pyhmsc` to an unrelated, separately pip-installed copy in
    # the venv's own site-packages (no `neural` subpackage at all) ahead of
    # any PYTHONPATH-injected path, regardless of this env var. See
    # examples/_run_single_hmc_candidate.py's own top-of-file comment for
    # the actual fix (`sys.path.insert(0, ...)` inside the child process).
    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = f"{REPO_ROOT}:{child_env.get('PYTHONPATH', '')}"

    last_error: subprocess.CalledProcessError | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            subprocess.run(command, check=True, capture_output=True, text=True, env=child_env)
            break
        except subprocess.CalledProcessError as error:
            last_error = error
            print(
                f"[{candidate}] subprocess attempt {attempt}/{max_attempts} failed:\n"
                f"--- stdout ---\n{error.stdout[-4000:]}\n"
                f"--- stderr ---\n{error.stderr[-4000:]}",
                flush=True,
            )
    else:
        raise RuntimeError(
            f"{candidate} HMC subprocess failed after {max_attempts} attempts"
        ) from last_error

    payload = np.load(output_npz)
    return payload["beta_samples"], payload["acceptance"], float(payload["wall_clock_seconds"])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument("--hidden-units", type=int, default=HIDDEN_UNITS)
    parser.add_argument("--n-contexts", type=int, default=FULL_N_CONTEXTS)
    parser.add_argument("--num-results", type=int, default=HMC_NUM_RESULTS)
    parser.add_argument("--num-burnin-steps", type=int, default=HMC_NUM_BURNIN_STEPS)
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("/private/tmp/flow_transport_v0_1_fixed_validation"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "docs/neural_hmsc_flow_transport_v0_1_fixed_validation_report.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)

    contexts = _generate_fixed_validation_corpus(args.n_contexts)

    per_context_records = []
    truth_flat, flow_mean_flat, native_mean_flat = [], [], []
    sbc_hits = []
    overlaps = []
    proper_score_ratios = {"brier": [], "log_loss": []}
    acceptances = []
    time_to_target_ess_ratios = []
    ess_per_second_ratios = []
    finite_ok = True

    t_start = time.time()
    for index, context in enumerate(contexts):
        dataset = context["dataset"]
        design = context["design"]
        Y = dataset.Y.to_numpy()
        truth_beta = dataset.truth_beta.to_numpy()  # [N_COVARIATES, N_SPECIES]
        context_seed = context["context_seed"]

        # native_gibbs.
        t0 = time.time()
        native_draws = _run_native_gibbs(
            dataset, context["teacher_seeds"], args.workdir / f"context_{context_seed}" / "native"
        )
        native_wall_clock = time.time() - t0
        control = _control_validity(native_draws)
        native_pooled = native_draws.reshape(-1, N_COVARIATES, N_SPECIES)
        native_mean = native_pooled.mean(axis=0)

        hmc_seed = HMC_MOMENTUM_SEED + index
        hmc_workdir = args.workdir / f"context_{context_seed}" / "hmc"

        # identity_hmc control: raw Beta-space HMC, no transport. Runs in
        # its own subprocess -- see _run_hmc_candidate's docstring for why.
        identity_beta_samples, identity_acceptance, identity_wall_clock = _run_hmc_candidate(
            "identity",
            design,
            Y,
            checkpoint_path=None,
            hidden_units=args.hidden_units,
            num_results=args.num_results,
            num_burnin_steps=args.num_burnin_steps,
            seed=hmc_seed,
            workdir=hmc_workdir,
        )
        # [draws, chains, n_covariates, n_species] -> [chains, draws, ...] for ESS.
        identity_beta_by_chain = np.transpose(identity_beta_samples, [1, 0, 2, 3])
        identity_min_ess = _min_bulk_ess(identity_beta_by_chain)

        # flow_transport_hmc candidate: z-space HMC through the trained
        # transport (also run in its own subprocess, which applies the
        # transport internally and returns Beta-space draws directly).
        # Initial state z=0 corresponds to the flow's base-distribution mean
        # (the "flow-pushforward mean" initializer per the preregistration's
        # Frozen Candidate table).
        flow_beta_samples, flow_acceptance, flow_wall_clock = _run_hmc_candidate(
            "flow_transport",
            design,
            Y,
            checkpoint_path=args.checkpoint_path,
            hidden_units=args.hidden_units,
            num_results=args.num_results,
            num_burnin_steps=args.num_burnin_steps,
            seed=hmc_seed,
            workdir=hmc_workdir,
        )
        flow_beta_by_chain = np.transpose(flow_beta_samples, [1, 0, 2, 3])
        flow_min_ess = _min_bulk_ess(flow_beta_by_chain)
        flow_pooled = flow_beta_samples.reshape(-1, N_COVARIATES, N_SPECIES)
        flow_mean = flow_pooled.mean(axis=0)

        finite_here = bool(
            np.isfinite(identity_beta_by_chain).all()
            and np.isfinite(flow_beta_by_chain).all()
            and np.isfinite(identity_acceptance).all()
            and np.isfinite(flow_acceptance).all()
        )
        finite_ok = finite_ok and finite_here

        mean_acceptance = float(np.mean(flow_acceptance))
        acceptances.append(mean_acceptance)

        truth_flat.append(truth_beta.ravel())
        flow_mean_flat.append(flow_mean.ravel())
        native_mean_flat.append(native_mean.ravel())

        for covariate in range(N_COVARIATES):
            for species in range(N_SPECIES):
                flow_values = flow_pooled[:, covariate, species]
                flow_lo, flow_hi = np.quantile(flow_values, [0.025, 0.975])
                sbc_hits.append(bool(flow_lo <= truth_beta[covariate, species] <= flow_hi))
                native_values = native_pooled[:, covariate, species]
                native_lo, native_hi = np.quantile(native_values, [0.025, 0.975])
                overlaps.append(interval_overlap(flow_lo, flow_hi, native_lo, native_hi))

        flow_predictive = snis_predictive_probability(
            flow_pooled, np.ones(flow_pooled.shape[0]), design
        )
        native_predictive = snis_predictive_probability(
            native_pooled, np.ones(native_pooled.shape[0]), design
        )
        eps = 1e-6
        flow_p = np.clip(flow_predictive, eps, 1.0 - eps)
        native_p = np.clip(native_predictive, eps, 1.0 - eps)
        flow_brier = float(np.mean((flow_p - Y) ** 2))
        native_brier = float(np.mean((native_p - Y) ** 2))
        flow_log_loss = float(-np.mean(Y * np.log(flow_p) + (1 - Y) * np.log(1 - flow_p)))
        native_log_loss = float(-np.mean(Y * np.log(native_p) + (1 - Y) * np.log(1 - native_p)))
        proper_score_ratios["brier"].append(flow_brier / native_brier)
        proper_score_ratios["log_loss"].append(flow_log_loss / native_log_loss)

        native_evals = NATIVE_GIBBS_CHAINS * NATIVE_GIBBS_TOTAL_SWEEPS_PER_CHAIN
        native_time_per_ess = native_wall_clock / max(control["min_bulk_ess"], 1e-6)
        flow_time_per_ess = flow_wall_clock / max(flow_min_ess, 1e-6)
        time_to_target_ess_ratios.append(flow_time_per_ess / native_time_per_ess)
        identity_ess_per_second = identity_min_ess / max(identity_wall_clock, 1e-6)
        flow_ess_per_second = flow_min_ess / max(flow_wall_clock, 1e-6)
        ess_per_second_ratios.append(flow_ess_per_second / max(identity_ess_per_second, 1e-6))

        per_context_records.append(
            {
                "cell": context["cell"],
                "context_seed": context_seed,
                "teacher_seeds": context["teacher_seeds"],
                "corpus_fingerprint_sha256": context["fingerprint"],
                "native_gibbs_control_validity": control,
                "native_wall_clock_seconds": native_wall_clock,
                "identity_hmc": {
                    "wall_clock_seconds": identity_wall_clock,
                    "min_bulk_ess": identity_min_ess,
                    "mean_acceptance": float(np.mean(identity_acceptance)),
                },
                "flow_transport_hmc": {
                    "wall_clock_seconds": flow_wall_clock,
                    "min_bulk_ess": flow_min_ess,
                    "mean_acceptance": mean_acceptance,
                },
                "finite": finite_here,
                "flow_brier": flow_brier,
                "native_brier": native_brier,
                "flow_log_loss": flow_log_loss,
                "native_log_loss": native_log_loss,
                "time_to_target_ess_ratio": time_to_target_ess_ratios[-1],
                "ess_per_second_ratio_vs_identity": ess_per_second_ratios[-1],
            }
        )
        print(
            f"[{index + 1}/{args.n_contexts}] context {context_seed} ({context['cell']}): "
            f"finite={finite_here} native_valid={control['valid']} "
            f"flow_acceptance={mean_acceptance:.3f} "
            f"identity_ess={identity_min_ess:.1f} flow_ess={flow_min_ess:.1f}",
            flush=True,
        )

    truth_flat = np.concatenate(truth_flat)
    flow_mean_flat = np.concatenate(flow_mean_flat)
    native_mean_flat = np.concatenate(native_mean_flat)

    mean_correlation = float(np.corrcoef(flow_mean_flat, native_mean_flat)[0, 1])
    flow_truth_rmse = float(np.sqrt(np.mean((flow_mean_flat - truth_flat) ** 2)))
    native_truth_rmse = float(np.sqrt(np.mean((native_mean_flat - truth_flat) ** 2)))
    truth_rmse_ratio = flow_truth_rmse / native_truth_rmse

    sbc_coverage = float(np.mean(sbc_hits))
    median_interval_overlap = float(np.median(overlaps))
    mean_acceptance_across_contexts = float(np.mean(acceptances))
    brier_ratio = float(np.mean(proper_score_ratios["brier"]))
    log_loss_ratio = float(np.mean(proper_score_ratios["log_loss"]))
    median_time_to_target_ess_ratio = float(np.median(time_to_target_ess_ratios))
    median_ess_per_second_ratio = float(np.median(ess_per_second_ratios))
    native_control_valid = all(r["native_gibbs_control_validity"]["valid"] for r in per_context_records)

    gates = {
        "finite": finite_ok,
        "native_gibbs_control_valid": native_control_valid,
        "acceptance_in_range": ACCEPTANCE_RANGE[0] <= mean_acceptance_across_contexts <= ACCEPTANCE_RANGE[1],
        "mean_correlation_min": mean_correlation >= MEAN_CORRELATION_MIN,
        "truth_rmse_ratio_max": truth_rmse_ratio <= TRUTH_RMSE_RATIO_MAX,
        "sbc_coverage_in_range": SBC_COVERAGE_RANGE[0] <= sbc_coverage <= SBC_COVERAGE_RANGE[1],
        "interval_overlap_min": median_interval_overlap >= INTERVAL_OVERLAP_MIN,
        "proper_score_ratio_max": (
            brier_ratio <= PROPER_SCORE_RATIO_MAX and log_loss_ratio <= PROPER_SCORE_RATIO_MAX
        ),
    }
    parity_pass = all(gates.values())
    efficiency_gate = (
        median_time_to_target_ess_ratio <= TIME_TO_TARGET_ESS_RATIO_MAX
        and median_ess_per_second_ratio >= ESS_PER_SECOND_RATIO_MIN
    )
    gates["efficiency_gate"] = efficiency_gate if parity_pass else None

    if parity_pass and efficiency_gate:
        decision = "fixed_validation_pass"
    elif parity_pass:
        decision = "fixed_validation_parity_pass_efficiency_fail"
    else:
        decision = "fixed_validation_fail"

    report = {
        "protocol": "neural_hmsc_flow_transport_v0_1",
        "stage": "fixed_validation",
        "checkpoint_path": args.checkpoint_path,
        "n_contexts": args.n_contexts,
        "is_full_scale": args.n_contexts == FULL_N_CONTEXTS,
        "hmc_settings": {
            "num_results": args.num_results,
            "num_burnin_steps": args.num_burnin_steps,
            "num_leapfrog_steps": HMC_NUM_LEAPFROG_STEPS,
            "step_size": HMC_STEP_SIZE,
            "target_accept_prob": HMC_TARGET_ACCEPT_PROB,
            "chains": HMC_CHAINS,
        },
        "native_gibbs_settings": {
            "samples": NATIVE_GIBBS_SAMPLES,
            "transient": NATIVE_GIBBS_TRANSIENT,
            "thin": NATIVE_GIBBS_THIN,
            "chains": NATIVE_GIBBS_CHAINS,
        },
        "wall_clock_seconds": time.time() - t_start,
        "contexts": per_context_records,
        "aggregate": {
            "mean_acceptance_across_contexts": mean_acceptance_across_contexts,
            "beta_mean_correlation": mean_correlation,
            "flow_truth_rmse": flow_truth_rmse,
            "native_truth_rmse": native_truth_rmse,
            "truth_rmse_ratio": truth_rmse_ratio,
            "sbc_coverage": sbc_coverage,
            "median_interval_overlap": median_interval_overlap,
            "brier_ratio": brier_ratio,
            "log_loss_ratio": log_loss_ratio,
            "median_time_to_target_ess_ratio": median_time_to_target_ess_ratio,
            "median_ess_per_second_ratio_vs_identity": median_ess_per_second_ratio,
        },
        "gates": gates,
        "decision": decision,
        "explicit_non_claims": (
            "This scores the frozen Fixed Validation Gates only. warm_start_only "
            "is not run or scored (no gate names it). A pass here qualifies "
            "neither Reserved Evaluation nor Real-Data Confirmation, which "
            "repeat these checks unchanged on fresh, still-sealed seed blocks "
            "per the preregistration."
        ),
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"\nwrote {args.report}", flush=True)


if __name__ == "__main__":
    main()
