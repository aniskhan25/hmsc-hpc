#!/bin/bash -l
#SBATCH --job-name=eta-lambda-joint-proposal-v0-1-gold-standard
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# Gold-standard-reference sweep-budget escalation, Fixed Validation stage
# 2 (docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_fixed_validation_plan_2026-09-14.md).
# Purely classical_gibbs, non-ledger seeds only -- no seed from the
# sealed 840M block is opened by this job.
#
# Time budget: LUMI's observed per-chain rate at 180000 sweeps (job
# 21910928, production training) was a steady ~763s/chain. This job
# starts at that same budget with 8 chains (~6104s, ~1.7h) and may
# escalate up to 2 more levels (270000, then 360000 sweeps/chain) if
# between-chain agreement does not stabilize -- worst case (all 3
# levels) is an estimated ~7.6h. 12h gives real margin over that
# worst case within a single job.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
RUN_NAME="${RUN_NAME:-eta_lambda_joint_proposal_v0_1_gold_standard_escalation_${SLURM_JOB_ID:-manual}}"
RUN_ROOT="${RUN_ROOT:-${USER_WORK}/hmsc-hpc-runs/${RUN_NAME}}"

if [[ -e "${RUN_ROOT}" ]]; then
  echo "Refusing to reuse an existing run root: ${RUN_ROOT}" >&2
  exit 2
fi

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
echo "Run root: ${RUN_ROOT}"
echo "Non-ledger seeds only: dataset 501, chains 511-518 -- no 840M seed opened."
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"

SECONDS=0
"${PYTHON}" examples/run_eta_lambda_joint_proposal_v0_1_gold_standard_escalation.py \
  --workdir "${RUN_ROOT}" \
  --report "${RUN_ROOT}.report.json"

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "gold-standard escalation completed"
