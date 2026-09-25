#!/bin/bash -l
#SBATCH --job-name=generative-iid-v3-timing-probe
#SBATCH --account=project_462000131
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# One-off timing probe (not a protocol stage) for
# generative_neural_hmsc_iid_probit_v3_plain_elbo's production training.
# Submit twice, once per partition, to compare:
#   sbatch --partition=small docs/lumi_generative_iid_v3_partition_timing_probe_sbatch.sh
#   sbatch --partition=small-g --gpus-per-node=1 docs/lumi_generative_iid_v3_partition_timing_probe_sbatch.sh

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"

mkdir -p output
module use /appl/local/csc/modulefiles
module load tensorflow/2.16
source "${VENV}/bin/activate"
cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export SINGULARITYENV_PYTHONPATH="${PYTHONPATH}"
export APPTAINERENV_PYTHONPATH="${PYTHONPATH}"

echo "Partition: ${SLURM_JOB_PARTITION:-unknown}"
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"

"${PYTHON}" examples/run_generative_iid_v3_partition_timing_probe.py
