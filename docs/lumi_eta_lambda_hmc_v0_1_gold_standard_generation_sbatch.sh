#!/bin/bash -l
#SBATCH --job-name=eta-lambda-hmc-gold-standard
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# Gold-standard reference generation for neural_hmsc_eta_lambda_hmc_v0_1
# Fixed Validation, stage 3
# (docs/neural_hmsc_eta_lambda_hmc_v0_1_fixed_validation_plan_2026-09-20.md).
# Opens fixed_validation_contexts (850200M) and
# fixed_validation_gold_standard_chain_seeds (850700M).
#
# Classical-Gibbs-only, native HmscModel.sample() path -- no HMC, no
# candidate involvement. Pre-calibrated budget (360000 sweeps/chain,
# 8 chains), reused as methodology from the predecessor protocol's own
# escalation study (see the seed-audit amendment for why this is
# methodology reuse, not data reuse -- fresh chains are generated here).
#
# Time budget: the predecessor's own escalation measured ~8h40m total
# for 8 chains x 360000 sweeps at ONE context (dataset seed 501, job
# 22087332, all three escalation levels combined -- the 360k level
# alone was a fraction of that). Run as one context per job (via
# CONTEXT_SEEDS) for real parallelism across the 27 contexts. 16h
# budget gives real margin over that single-context precedent rather
# than assuming this context behaves identically.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
CONTEXT_SEEDS="${CONTEXT_SEEDS:-}"
RUN_NAME="${RUN_NAME:-eta_lambda_hmc_v0_1_gold_standard_generation_${SLURM_JOB_ID:-manual}}"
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
echo "Opening fixed_validation_contexts (850200M) / fixed_validation_gold_standard_chain_seeds (850700M)."
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"

SECONDS=0
if [[ -n "${CONTEXT_SEEDS}" ]]; then
  "${PYTHON}" examples/run_eta_lambda_hmc_v0_1_gold_standard_generation.py \
    --context-seeds "${CONTEXT_SEEDS}" \
    --workdir "${RUN_ROOT}" \
    --report "${RUN_ROOT}.report.json"
else
  "${PYTHON}" examples/run_eta_lambda_hmc_v0_1_gold_standard_generation.py \
    --workdir "${RUN_ROOT}" \
    --report "${RUN_ROOT}.report.json"
fi

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "HMC Fixed Validation gold-standard generation completed"
