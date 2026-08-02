#!/bin/bash -l
#SBATCH --job-name=nis-hmsc-v0-1-prod-train
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# Production training for Neural Importance Sampling HMSC (NIS-HMSC) v0.1
# Milestone 1. Opens the sealed 811M production-training seed block. Local
# smoke testing (examples/run_nis_hmsc_v0_1_production_training.py with
# --n-contexts/--epochs overridden small) already confirmed the training
# loop is mechanically correct and memory-safe; this script runs it at the
# full frozen scale (72 contexts, 200 epochs), which belongs on LUMI, not a
# laptop -- an earlier local attempt at this scale was killed by the OOM
# killer before the encoder-reuse/draw-subsampling fix landed.
#
# CPU partition, not GPU: the classical Gibbs teacher sampler is a
# sequential loop of many small (40-site x 75-species) TensorFlow ops. A
# first attempt on dev-g (1x MI250X) took ~500s/context -- ~8.5x slower than
# the ~59s/context measured on a laptop CPU for the identical settings,
# consistent with GPU kernel-launch/dispatch overhead dominating for a
# workload this small and this sequential. It hit the 3-hour wall-clock
# limit after only ~21/72 contexts. The flow-training phase (a small
# DeepSets + 4-step MAF) is not large enough to need a GPU either.
#
# Time budget: the first full CPU-partition run (job 20593465) got all
# 72/72 contexts eligible -- the recalibrated MCMC settings work -- but
# MCMC alone took ~102 minutes (node-to-node variance; ~59-73s/context
# rather than the ~57s first measured) and training only reached 120/200
# epochs (loss still healthily decreasing, 415->193) before the 2-hour
# limit. 3h30m gives real margin over the observed ~102min MCMC + ~30min
# full training.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
RUN_NAME="${RUN_NAME:-nis_hmsc_v0_1_production_training_${SLURM_JOB_ID:-manual}}"
RUN_ROOT="${RUN_ROOT:-${USER_WORK}/hmsc-hpc-runs/${RUN_NAME}}"
CONFIRMATION="${CONFIRMATION:-}"
EXPECTED_CONFIRMATION="GENERATE_NIS_HMSC_811M_PRODUCTION_TRAINING"
EXPECTED_PREREGISTRATION_SHA256="fc324403dbd493b0f60e3617eaeec45b660569633f5a3bc2e5163385caedd875"
EXPECTED_SEED_AUDIT_SHA256="2b3e34ecdc5a1c5f00aecf306457662b3d0a11a13b15ae33e7addf39e8b42b6a"

if [[ "${CONFIRMATION}" != "${EXPECTED_CONFIRMATION}" ]]; then
  echo "Refusing to open the 811M production-training block." >&2
  echo "Set CONFIRMATION=${EXPECTED_CONFIRMATION}." >&2
  exit 2
fi
if [[ -e "${RUN_ROOT}" ]]; then
  echo "Refusing to reuse an existing NIS-HMSC production-training run root: ${RUN_ROOT}" >&2
  exit 2
fi

mkdir -p output
module use /appl/local/csc/modulefiles
module load tensorflow/2.16
source "${VENV}/bin/activate"
cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
# A previous run's own stdout (the eligibility breakdown, epoch losses, and
# final report) was lost entirely when a timeout killed the process before
# Python's default block-buffered stdout ever flushed to the log file.
export PYTHONUNBUFFERED=1
export SINGULARITYENV_PYTHONPATH="${PYTHONPATH}"
export APPTAINERENV_PYTHONPATH="${PYTHONPATH}"
export MPLCONFIGDIR="${RUN_ROOT}.mpl"
export XDG_CACHE_HOME="${RUN_ROOT}.cache"

OBSERVED_PREREGISTRATION_SHA256="$(
  sha256sum docs/neural_hmsc_importance_sampling_v0_1_preregistration_2026-08-01.md |
    awk '{print $1}'
)"
OBSERVED_SEED_AUDIT_SHA256="$(
  sha256sum docs/neural_hmsc_importance_sampling_v0_1_seed_audit_2026-08-01.json.md |
    awk '{print $1}'
)"
if [[ "${OBSERVED_PREREGISTRATION_SHA256}" != "${EXPECTED_PREREGISTRATION_SHA256}" ]]; then
  echo "NIS-HMSC v0.1 preregistration hash differs." >&2
  exit 2
fi
if [[ "${OBSERVED_SEED_AUDIT_SHA256}" != "${EXPECTED_SEED_AUDIT_SHA256}" ]]; then
  echo "NIS-HMSC v0.1 seed-audit hash differs." >&2
  exit 2
fi

echo "Repository: ${REPO_DIR}"
echo "Run root: ${RUN_ROOT}"
echo "Authorized production-training contexts: 811000001-811000072"
echo "Authorized production-training teacher seeds (stride 4 of the reserved 288): 811100001-811100285"
echo "Reserved and sealed: 812000001-813000108 (fixed validation, reserved evaluation)"
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__); print('GPUs:', tf.config.list_physical_devices('GPU'))"

SECONDS=0
"${PYTHON}" examples/run_nis_hmsc_v0_1_production_training.py \
  --workdir "${RUN_ROOT}" \
  --report "${RUN_ROOT}.report.json"

"${PYTHON}" - "${RUN_ROOT}.report.json" <<'PY'
import json
import sys

report = json.loads(open(sys.argv[1]).read())
checks = {
    "protocol": report["protocol"] == "neural_hmsc_importance_sampling_v0_1",
    "stage": report["stage"] == "production_training",
    "full_scale": report["is_full_scale"] is True,
    "n_contexts": report["n_contexts"] == 72,
    "teacher_mcmc_thin": report["teacher_mcmc"]["thin"] == 80,
    "teacher_mcmc_chains": report["teacher_mcmc"]["chains"] == 4,
    "eligibility_bar_rhat": report["eligibility_bar"]["max_split_rhat"] == 1.05,
    "eligibility_bar_ess": report["eligibility_bar"]["min_bulk_ess"] == 200.0,
    "decision_recorded": report["decision"] in (
        "production_training_complete_final_epoch_selected",
        "production_training_failed_nonfinite_loss",
        "production_training_closed_insufficient_eligible_contexts",
    ),
}
if not all(checks.values()):
    raise SystemExit(f"NIS-HMSC v0.1 production-training post-run validation failed: {checks}")
print(json.dumps({"validated": True, "checks": checks, "decision": report["decision"]}, indent=2))
PY

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "NIS-HMSC v0.1 production training completed: ${RUN_ROOT}"
echo "812M-813M (fixed validation, reserved evaluation) remain sealed."
