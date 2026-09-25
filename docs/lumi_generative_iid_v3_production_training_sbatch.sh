#!/bin/bash -l
#SBATCH --job-name=generative-iid-v3-production
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# Production training for generative_neural_hmsc_iid_probit_v3_plain_elbo,
# stage 2 (docs/generative_neural_hmsc_iid_v3_preregistration_2026-09-25.md).
# Opens production_training_contexts (851200001-851200324).
#
# Partition: CPU (small), confirmed by real measurement (Task: partition
# timing probe, jobs 22353012/22353013) -- GPU measured only ~3.5%
# faster (1.058s/step vs 1.097s/step), well within noise, with much
# higher warmup/compilation overhead (17.5s vs 2.8s). Not worth the
# scheduling overhead for negligible benefit.
#
# Time budget: real measurement found ~1.0965s/step, 162 steps/epoch
# (648 training units = 324 contexts x 2 response realizations, batch
# size 4), 200 epochs -> ~9.87h estimated. 16h gives real margin over
# that measured (not estimated-from-scratch) figure.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
RUN_NAME="${RUN_NAME:-generative_iid_v3_production_training_${SLURM_JOB_ID:-manual}}"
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
echo "Run root: ${RUN_ROOT}"
echo "Opening production_training_contexts (851200001-851200324)."
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"

SECONDS=0
"${PYTHON}" examples/run_generative_iid_v3_production_training.py \
  --workdir "${RUN_ROOT}" \
  --report "${RUN_ROOT}.report.json"

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "generative_iid_v3 production training completed"
