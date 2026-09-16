#!/bin/bash -l
#SBATCH --job-name=eta-lambda-joint-proposal-v0-1-mh-accept-cal
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# M-H healthy-acceptance-range calibration, Fixed Validation stage 3
# (docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_fixed_validation_plan_2026-09-14.md).
# Non-ledger seeds only -- no seed from the sealed 840M block is opened.
# Uses the actual trained checkpoint from job 22037449.
#
# Time budget: the augmented-sampler harness runs eagerly (no
# @tf.function compilation), meaningfully slower per sweep than the
# compiled classical sampler (measured ~48ms/sweep on a smaller 20-site/
# 10-species local test). At full scope (100 sites/30 species) each of
# the 4 calibration datasets runs 5000 sweeps (2000 transient + 3000
# recorded), 20000 total; 6h gives large margin even at several times
# that per-sweep rate. Back to 4 datasets (from 8) now that
# nfMin=nfMax=4 is pinned in model construction, so the nf-mismatch
# fallback that motivated widening to 8 should no longer trigger.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${USER_WORK}/hmsc-hpc-runs/eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus_22081149/checkpoint/eta_lambda_joint_proposal_v0_1_production-1}"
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
echo "Non-ledger seeds only: datasets 601-604 -- no 840M seed opened."
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"

SECONDS=0
"${PYTHON}" examples/run_eta_lambda_joint_proposal_v0_1_mh_acceptance_calibration.py \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --report "${RUN_ROOT}.report.json"

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "M-H acceptance calibration completed"
