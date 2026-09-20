#!/bin/bash -l
#SBATCH --job-name=eta-lambda-hmc-disposable-gate
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# Disposable gate for neural_hmsc_eta_lambda_hmc_v0_1, stage 2
# (docs/neural_hmsc_eta_lambda_hmc_v0_1_preregistration_2026-09-19.md).
# Opens hmc_disposable_gate_contexts (850000M) and
# hmc_disposable_gate_reference_chain_seeds (850100M) -- the first real
# ledger seeds this protocol opens. No neural network, no training
# corpus -- this is a small-scale correctness check (stationarity/
# no-drift, step-size/acceptance behavior), not plumbing for a proposal
# fit.
#
# Runs on the CPU partition (small), not small-g: a real local timing
# measurement (20 sites/10 species/nf=4, this stage's scale) found
# ~0.09s/sweep classical-only and ~0.18s/sweep classical+HMC -- already
# cheap (~72 real minutes per context at the full 4000-sweep/chain,
# 4-chain, 2-condition budget below), so GPU is not needed here. GPU is
# reserved for consideration at the larger, efficiency-focused Fixed
# Validation stage. 3h budget gives real margin over that ~72min
# estimate without assuming LUMI's own per-sweep cost matches the local
# Mac measurement exactly.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
CONTEXT_SEEDS="${CONTEXT_SEEDS:-}"
RUN_NAME="${RUN_NAME:-eta_lambda_hmc_v0_1_disposable_gate_${SLURM_JOB_ID:-manual}}"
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
echo "Context seeds override: ${CONTEXT_SEEDS:-<none, using script default (all 8)>}"
echo "Opening hmc_disposable_gate_contexts (850000M) / hmc_disposable_gate_reference_chain_seeds (850100M) -- first ledger seeds this protocol opens."
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"
"${PYTHON}" -c "import tensorflow_probability as tfp; print('TFP:', tfp.__version__)"

SECONDS=0
if [[ -n "${CONTEXT_SEEDS}" ]]; then
  "${PYTHON}" examples/run_eta_lambda_hmc_v0_1_disposable_gate.py \
    --context-seeds "${CONTEXT_SEEDS}" \
    --report "${RUN_ROOT}.report.json"
else
  "${PYTHON}" examples/run_eta_lambda_hmc_v0_1_disposable_gate.py \
    --report "${RUN_ROOT}.report.json"
fi

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "HMC disposable gate completed"
