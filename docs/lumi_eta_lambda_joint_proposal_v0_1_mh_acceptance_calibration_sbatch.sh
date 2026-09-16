#!/bin/bash -l
#SBATCH --job-name=eta-lambda-joint-proposal-v0-1-mh-accept-cal
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# M-H healthy-acceptance-range calibration, Fixed Validation stage 3
# (docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_fixed_validation_plan_2026-09-14.md).
# Non-ledger seeds only -- no seed from the sealed 840M block is opened.
# Uses the actual trained nf=4 checkpoint from job 22081149.
#
# Time budget, corrected from a real measurement, not an estimate: a
# first attempt at the real nf=4/100-site/30-species scope (job
# 22087333) measured ~7.2s/sweep -- only 3000/5000 sweeps of a single
# dataset completed in a full 6h budget before timing out, ~150x slower
# than an earlier local estimate (~48ms/sweep) taken at a smaller
# 20-site/10-species scope with nf=2. Two changes in response: the
# per-dataset sweep budget was cut to 1500 (500 transient + 1000
# recorded -- still enough for a ~1.6% binomial standard error on the
# acceptance rate), and DATASET_SEEDS is now overridable so each dataset
# runs as its own job submitted in parallel (see the loop this script is
# normally launched from), instead of one job running all 4 datasets
# sequentially. Even so, a first parallel attempt at all 4 (jobs
# 22096814-22096817) still timed out at 5h, each stuck at exactly
# "1000/1500" -- since progress only printed every 500 sweeps at the
# time, the true position at kill time could have been anywhere up to
# just short of 1500 (verbose tightened to 100 since, for a clearer read
# if this needs adjusting again). 8h gives real margin either way
# without cutting the sweep budget further on a possibly-misleading
# signal.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${USER_WORK}/hmsc-hpc-runs/eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus_22081149/checkpoint/eta_lambda_joint_proposal_v0_1_production-1}"
DATASET_SEEDS="${DATASET_SEEDS:-}"
RUN_NAME="${RUN_NAME:-eta_lambda_joint_proposal_v0_1_mh_acceptance_calibration_${SLURM_JOB_ID:-manual}}"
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
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "Dataset seeds override: ${DATASET_SEEDS:-<none, using script default>}"
echo "Non-ledger seeds only -- no 840M seed opened."
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"

SECONDS=0
if [[ -n "${DATASET_SEEDS}" ]]; then
  "${PYTHON}" examples/run_eta_lambda_joint_proposal_v0_1_mh_acceptance_calibration.py \
    --checkpoint-path "${CHECKPOINT_PATH}" \
    --dataset-seeds "${DATASET_SEEDS}" \
    --report "${RUN_ROOT}.report.json"
else
  "${PYTHON}" examples/run_eta_lambda_joint_proposal_v0_1_mh_acceptance_calibration.py \
    --checkpoint-path "${CHECKPOINT_PATH}" \
    --report "${RUN_ROOT}.report.json"
fi

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "M-H acceptance calibration completed"
