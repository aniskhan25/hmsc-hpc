#!/bin/bash -l
#SBATCH --job-name=h6-diff-policy-check
#SBATCH --account=project_462000131
#SBATCH --partition=largemem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=1000G
#SBATCH --time=02:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

set -euo pipefail

# Catalog entry H6 (docs/neural_hmsc_alternatives_exploration_2026-12-06.md):
# does gradient-based training of the Lie-Jump move-selection policy beat
# the existing CMA-ES-trained policy? Run from an ISOLATED, freshly-synced
# checkout at /scratch/project_462000131/anisrahm/hmsc-hpc-h6check --
# deliberately NOT the main working checkout at
# /scratch/project_462000131/anisrahm/hmsc-hpc, which has unrelated
# uncommitted local modifications to core files (someone else's/another
# session's in-progress work) that should not be touched or depended on.
#
# Reuses the existing CMA-ES run's final policy
# (/scratch/project_462000131/anisrahm/hmsc-hpc-runs/lie_jump_cmaes_training/
# final_best_policy_params.npy, produced 2026-10-04) as one of the three
# comparison arms, via OLD_RUN_DIR.
#
# Workload is tiny relative to the original CMA-ES training run (100
# rollout-equivalent tasks here: N_EVAL=25 burn-ins + 3 candidates x
# N_EVAL=25 evaluation replicates, vs. 24000 for the full 60-generation
# CMA-ES search) -- expect well under the 2h time budget; sized generously
# since this is a one-off diagnostic, not a recurring job.
#
# Uses `largemem` (not `small`), same reason as the CMA-ES job: each
# worker is a full independent TensorFlow runtime (loaded after fork
# inside _worker_init), and 128 of those easily exceeds a `small`-partition
# node's 200GB.
#
# Submit from this isolated checkout's root:
#   sbatch docs/lumi_h6_differentiable_policy_check_sbatch.sh

PROJECT_ID="project_462000131"
USER_WORK="/scratch/${PROJECT_ID}/anisrahm"
VENV="${USER_WORK}/venvs/hmsc_tf_env"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
RUN_NAME="${RUN_NAME:-h6_differentiable_policy_check}"
RUN_DIR="${USER_WORK}/hmsc-hpc-runs/${RUN_NAME}"
OLD_RUN_DIR="${USER_WORK}/hmsc-hpc-runs/lie_jump_cmaes_training"

mkdir -p output "${RUN_DIR}"

module use /appl/local/csc/modulefiles
module load tensorflow/2.16
source "${VENV}/bin/activate"
cd "${REPO_DIR}"

echo "Repository (isolated checkout): ${REPO_DIR}"
echo "Run dir: ${RUN_DIR}"
echo "Old (CMA-ES) run dir: ${OLD_RUN_DIR}"
echo "SLURM_CPUS_PER_TASK: ${SLURM_CPUS_PER_TASK:-unset}"
echo "nproc: $(nproc)"
python3 -c "import hmsc, pyhmsc; print('hmsc-hpc import: ok')"
test -f "${OLD_RUN_DIR}/final_best_policy_params.npy" && echo "found existing CMA-ES policy: ok"

export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export RUN_DIR="${RUN_DIR}"
export OLD_RUN_DIR="${OLD_RUN_DIR}"
# --cpus-per-task=128 on this partition's "cpu" unit gets allocated 256
# logical/SMT processors -- use nproc, not SLURM_CPUS_PER_TASK.
export N_WORKERS="$(nproc)"

python3 examples/run_h6_differentiable_policy_check.py
