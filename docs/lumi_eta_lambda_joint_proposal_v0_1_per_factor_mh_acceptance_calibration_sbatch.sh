#!/bin/bash -l
#SBATCH --job-name=eta-lambda-per-factor-mh-cal
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# Per-factor block redesign, stage 3
# (docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_block_redesign_preregistration_2026-09-17.md):
# "Recalibrate M-H acceptance at the new, 130-dimensional block size."
# Non-ledger seeds only -- no seed from the sealed 840M block is opened.
# Uses the per-factor production checkpoint from job 22156964.
#
# Time budget: the joint design's own calibration (one 520-dim move per
# sweep, same 100-site/30-species/nf=4 scope) needed up to 5-5.7h within
# an 8h budget for 1500 sweeps (500 transient + 1000 recorded), after
# two earlier real-measurement-driven corrections (see that script's own
# sbatch comment). This design does N_FACTORS=4 smaller (130-dim, not
# 520-dim) sequential moves per sweep instead of 1, over half as many
# recorded sweeps (500, not 1000 -- still 2000 total per-factor moves
# per dataset, tighter than the joint design's own binomial-SE bar). Net
# per-sweep cost relative to the joint design is not assumed equal in
# either direction; 12h gives real margin rather than re-guessing after
# a timeout, consistent with this protocol's repeated experience of
# needing real measurement over estimation at this exact scope.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${USER_WORK}/hmsc-hpc-runs/eta_lambda_joint_proposal_v0_1_per_factor_production_training_22156964/checkpoint/eta_lambda_joint_proposal_v0_1_per_factor_production-1}"
DATASET_SEEDS="${DATASET_SEEDS:-}"
RUN_NAME="${RUN_NAME:-eta_lambda_joint_proposal_v0_1_per_factor_mh_acceptance_calibration_${SLURM_JOB_ID:-manual}}"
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
  "${PYTHON}" examples/run_eta_lambda_joint_proposal_v0_1_per_factor_mh_acceptance_calibration.py \
    --checkpoint-path "${CHECKPOINT_PATH}" \
    --dataset-seeds "${DATASET_SEEDS}" \
    --report "${RUN_ROOT}.report.json"
else
  "${PYTHON}" examples/run_eta_lambda_joint_proposal_v0_1_per_factor_mh_acceptance_calibration.py \
    --checkpoint-path "${CHECKPOINT_PATH}" \
    --report "${RUN_ROOT}.report.json"
fi

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "per-factor M-H acceptance calibration completed"
