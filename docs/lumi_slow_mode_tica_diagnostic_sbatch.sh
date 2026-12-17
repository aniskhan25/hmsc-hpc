#!/bin/bash -l
#SBATCH --job-name=tica-slow-mode
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=220G
#SBATCH --time=08:00:00
#SBATCH --exclude=nid002477
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

set -euo pipefail

# Gap-innovation synthesis S1 (docs/neural_hmsc_gap_innovation_synthesis_2026-12-07.md):
# linear-TICA slow-mode diagnostic, longer-run follow-up.
#
# The local 4000-retained-sweep run (3 seeds x 2 arms, scale2 150/30/4) came
# back NOT IDENTIFIABLE: leave-one-seed-out cosine of the top TICA eigenvector
# was only 0.61 (classical) / 0.66 (production), both below the 0.8 bar,
# because the implied slow timescales (up to ~3950 sweeps at lag=50) rival
# the 4000-sweep series length itself. This run doubles retained sweeps to
# 8000 per the test's own pre-registered contingency.
#
# Uses `small`, not `largemem`: this script has no multiprocessing worker
# pool (unlike the CMA-ES/H6 jobs) -- it runs one TF process at a time,
# sequentially, for each (seed, arm) compile-then-sample subprocess pair.
# Memory footprint is a single scale2 (150/30/4) model; `small`'s per-job
# memory is plenty, and it has far more nodes available (306) than
# `largemem` (8), so it should queue faster too.
#
# Re-run (same 8000-sweep config) after the first 8000-sweep attempt showed
# WORSE top-1-eigenvector LOO stability than the 4000-sweep run (0.26 vs 0.66
# for the production arm), traced to a near-degenerate top-2 eigenvalue pair
# (lag=20: 0.9660 vs 0.9652). This version persists raw per-(seed,arm)
# trajectories to RAW_DIR and reports top-2 SUBSPACE stability/tangent
# alignment alongside the original top-1 metrics, since individual
# eigenvector identity is expected to be noise-dominated when near-degenerate.
#
# Run from this isolated, freshly-synced checkout at
# /scratch/project_462000131/anisrahm/hmsc-hpc-ticacheck -- deliberately NOT
# the main working checkout at /scratch/project_462000131/anisrahm/hmsc-hpc,
# which has unrelated uncommitted local modifications to core files.
#
# Submit from this isolated checkout's root:
#   sbatch docs/lumi_slow_mode_tica_diagnostic_sbatch.sh

PROJECT_ID="project_462000131"
USER_WORK="/scratch/${PROJECT_ID}/anisrahm"
VENV="${USER_WORK}/venvs/hmsc_tf_env"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
RUN_NAME="${RUN_NAME:-slow_mode_tica_diagnostic_long}"
OUT_JSON="${USER_WORK}/hmsc-hpc-runs/${RUN_NAME}/results.json"
RAW_DIR="${USER_WORK}/hmsc-hpc-runs/${RUN_NAME}/raw"

mkdir -p output "$(dirname "${OUT_JSON}")" "${RAW_DIR}"

module use /appl/local/csc/modulefiles
module load tensorflow/2.16
source "${VENV}/bin/activate"
cd "${REPO_DIR}"

echo "Repository (isolated checkout): ${REPO_DIR}"
echo "Output JSON: ${OUT_JSON}"
echo "SLURM_CPUS_PER_TASK: ${SLURM_CPUS_PER_TASK:-unset}"
echo "nproc: $(nproc)"
python3 -c "import hmsc, pyhmsc; print('hmsc-hpc import: ok')"

export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
# Previous attempt (32G, cpus-per-task=16) was OOM-killed ~50min in, still
# inside seed 1's classical arm (9000 sweeps is ~8x more than any eager-mode
# loop this project has run in one process before). Conservative thread
# count to cut per-thread memory overhead; the sample script itself now
# periodically gc.collect()s to bound eager-tensor buildup.
export OMP_NUM_THREADS=8
export TF_NUM_INTEROP_THREADS=2
export TF_NUM_INTRAOP_THREADS=8

python3 examples/run_slow_mode_tica_diagnostic.py --n-burnin 1000 --n-retained 8000 --out "${OUT_JSON}" --raw-dir "${RAW_DIR}"
