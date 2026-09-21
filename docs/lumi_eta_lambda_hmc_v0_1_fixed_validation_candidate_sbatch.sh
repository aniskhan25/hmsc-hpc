#!/bin/bash -l
#SBATCH --job-name=eta-lambda-hmc-fv-candidate
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# HMC candidate chains for neural_hmsc_eta_lambda_hmc_v0_1 Fixed
# Validation, stage 3
# (docs/neural_hmsc_eta_lambda_hmc_v0_1_fixed_validation_plan_2026-09-20.md).
# Opens fixed_validation_contexts (850200M, shared with gold-standard
# generation) and fixed_validation_teacher_chain_seeds (850300M).
#
# Uses the CPU partition (small), confirmed by real measurement (Task
# 20, docs/lumi_eta_lambda_hmc_v0_1_partition_timing_probe_sbatch.sh):
# at this 100-site/30-species/nf=4 scale, classical+HMC measured
# 0.2296s/sweep on small vs 0.3391s/sweep on small-g -- GPU is ~1.5x
# SLOWER in absolute terms here, not faster. classical_gibbs alone
# measured even more lopsided (0.111s CPU vs 0.833s GPU, though that
# GPU number likely includes first-call kernel-compilation warm-up
# cost, since it ran before the HMC measurement in the same probe).
# Either way, GPU does not help this specific workload -- small,
# highly sequential per-sweep operations without enough batched
# parallelism to amortize GPU dispatch overhead -- confirmed by
# measurement, not assumed.
#
# Time budget: real local timing (100 sites/30 species/nf=4) measured
# ~0.2196s/sweep classical+HMC -- ~55min/chain at 15000 sweeps, and
# this job runs 8 chains sequentially per context (~7.3h worst case
# on this exact local measurement). 10h gives real margin over that
# estimate rather than assuming LUMI's own per-sweep cost matches the
# local Mac measurement exactly -- this branch's repeated experience
# is that LUMI timing needs its own real measurement (Task 20, run
# before this job is submitted for real).

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
CONTEXT_SEEDS="${CONTEXT_SEEDS:-}"
RUN_NAME="${RUN_NAME:-eta_lambda_hmc_v0_1_fixed_validation_candidate_${SLURM_JOB_ID:-manual}}"
RUN_ROOT="${RUN_ROOT:-${USER_WORK}/hmsc-hpc-runs/${RUN_NAME}}"

mkdir -p output
module use /appl/local/csc/modulefiles
module load tensorflow/2.16
source "${VENV}/bin/activate"
cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export SINGULARITYENV_PYTHONPATH="${PYTHONPATH}"
export APPTAINERENV_PYTHONPATH="${PYTHONPATH}"
export MPLCONFIGDIR="${RUN_ROOT}.mpl"
export XDG_CACHE_HOME="${RUN_ROOT}.cache"

echo "Repository: ${REPO_DIR}"
echo "Context seeds override: ${CONTEXT_SEEDS:-<none, using script default (all 27)>}"
echo "Opening fixed_validation_contexts (850200M) / fixed_validation_teacher_chain_seeds (850300M)."
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"
"${PYTHON}" -c "import tensorflow_probability as tfp; print('TFP:', tfp.__version__)"

SECONDS=0
if [[ -n "${CONTEXT_SEEDS}" ]]; then
  "${PYTHON}" examples/run_eta_lambda_hmc_v0_1_fixed_validation_candidate.py \
    --context-seeds "${CONTEXT_SEEDS}" \
    --workdir "${RUN_ROOT}" \
    --report "${RUN_ROOT}.report.json"
else
  "${PYTHON}" examples/run_eta_lambda_hmc_v0_1_fixed_validation_candidate.py \
    --workdir "${RUN_ROOT}" \
    --report "${RUN_ROOT}.report.json"
fi

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "HMC Fixed Validation candidate run completed"
