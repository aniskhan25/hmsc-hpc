#!/bin/bash -l
#SBATCH --job-name=lie-jump-cmaes
#SBATCH --account=project_462000131
#SBATCH --partition=largemem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=1000G
#SBATCH --time=23:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

set -euo pipefail

# CMA-ES training run for the "Compatibility-Gated Lie-Jump" policy.
# Sized in docs/compat_gated_lie_jump_cmaes_training_run_sizing_2026-10-03.md.
# A live smoke test on LUMI (40/10/3 scale, 400 train sweeps, pop=12,
# N_eval=8, 32 workers) measured ~62-63s/generation -- scaling to full
# production scale (60/15/3, 4000 train sweeps, pop=16, N_eval=25, 256
# workers: ~2.25x per-sweep cost from problem size, 10x more sweeps,
# 2 waves instead of 1) gives a revised estimate of roughly 15-16 hours
# for the full 60-generation budget, not the original ~2.3-3.3h guess
# (LUMI's per-core clock is slower than a modern laptop's, only
# partially offset by far greater parallelism). Still a tiny fraction
# of the project's remaining core-hour budget. Checkpointed every
# generation and resumable (RESUME=1) if the time limit is hit anyway.
# CPU-only workload (classical Gibbs updaters + scipy sparse solves, no
# GPU benefit).
#
# Uses the `largemem` partition (4-8TB/node), not `small`. A first
# attempt on `small` (--mem=200G) was OOM-killed ~11 minutes in, right
# after burn-in precompute finished and the first generation's 256
# worker processes started: each is a FULL, independent TensorFlow
# runtime (workers call load_native_params/import TF themselves inside
# _worker_init, which runs AFTER fork, so none of that gets shared via
# copy-on-write) -- 256 separate TF process baselines easily exceeds
# what a 200GB/224GB `small`-partition node can hold. `largemem` nodes
# have 4-8TB, comfortably covering this regardless of TF's per-process
# overhead.
#
# Submit from the hmsc-hpc repository root:
#
#   sbatch docs/lumi_lie_jump_cmaes_training_sbatch.sh
#
# To resume an interrupted run (same RUN_DIR):
#
#   RESUME=1 sbatch docs/lumi_lie_jump_cmaes_training_sbatch.sh
#
# Optional overrides: N_EVAL, POP_SIZE, N_GENERATIONS, N_SITES,
# N_SPECIES, N_FACTORS, SHARED_BURNIN, TRAIN_SWEEPS

PROJECT_ID="project_462000131"
USER_WORK="/scratch/${PROJECT_ID}/anisrahm"
VENV="${USER_WORK}/venvs/hmsc_tf_env"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
RUN_NAME="${RUN_NAME:-lie_jump_cmaes_training}"
RUN_DIR="${USER_WORK}/hmsc-hpc-runs/${RUN_NAME}"

mkdir -p output "${RUN_DIR}"

module use /appl/local/csc/modulefiles
module load tensorflow/2.16
source "${VENV}/bin/activate"
cd "${REPO_DIR}"

echo "Repository: ${REPO_DIR}"
echo "Run dir: ${RUN_DIR}"
echo "SLURM_CPUS_PER_TASK: ${SLURM_CPUS_PER_TASK:-unset}"
echo "nproc: $(nproc)"
python3 -c "import cma; print('cma:', cma.__version__)"
python3 -c "import hmsc, pyhmsc; print('hmsc-hpc import: ok')"

export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export RUN_DIR="${RUN_DIR}"
# --cpus-per-task=128 (requested, this partition's "cpu" unit is
# apparently physical cores) gets allocated 256 logical/SMT processors
# (confirmed via `sbatch --test-only`) -- use nproc, not
# SLURM_CPUS_PER_TASK, to reflect what's actually available.
export N_WORKERS="$(nproc)"
export RESUME="${RESUME:-0}"

python3 examples/run_lie_jump_cmaes_training.py
