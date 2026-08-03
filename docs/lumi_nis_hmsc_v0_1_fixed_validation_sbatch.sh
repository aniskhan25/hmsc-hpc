#!/bin/bash -l
#SBATCH --job-name=nis-hmsc-v0-1-fixed-val
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# Fixed Validation Gates for Neural Importance Sampling HMSC (NIS-HMSC) v0.1
# Milestone 1. Opens the sealed 812M fixed-validation seed block, scoring the
# trained checkpoint from production training (LUMI job 20596865) against
# native_gibbs on 27 fresh contexts. CPU partition (see
# docs/lumi_nis_hmsc_v0_1_production_training_sbatch.sh for why: GPU is ~8.5x
# slower than CPU for this small sequential sampler). Time budget: 27/72 of
# production's ~102-minute MCMC phase is ~38 minutes; neural inference adds
# no training loop, only sampling + log-density evaluation, which is fast.
# 1h30m gives real margin.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
RUN_NAME="${RUN_NAME:-nis_hmsc_v0_1_fixed_validation_${SLURM_JOB_ID:-manual}}"
RUN_ROOT="${RUN_ROOT:-${USER_WORK}/hmsc-hpc-runs/${RUN_NAME}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:?CHECKPOINT_PATH is required (the production-training checkpoint to validate)}"
CONFIRMATION="${CONFIRMATION:-}"
EXPECTED_CONFIRMATION="GENERATE_NIS_HMSC_812M_FIXED_VALIDATION"
EXPECTED_PREREGISTRATION_SHA256="fc324403dbd493b0f60e3617eaeec45b660569633f5a3bc2e5163385caedd875"
EXPECTED_SEED_AUDIT_SHA256="2b3e34ecdc5a1c5f00aecf306457662b3d0a11a13b15ae33e7addf39e8b42b6a"

if [[ "${CONFIRMATION}" != "${EXPECTED_CONFIRMATION}" ]]; then
  echo "Refusing to open the 812M fixed-validation block." >&2
  echo "Set CONFIRMATION=${EXPECTED_CONFIRMATION}." >&2
  exit 2
fi
if [[ -e "${RUN_ROOT}" ]]; then
  echo "Refusing to reuse an existing NIS-HMSC fixed-validation run root: ${RUN_ROOT}" >&2
  exit 2
fi
if [[ ! -f "${CHECKPOINT_PATH}.index" ]]; then
  echo "Checkpoint not found: ${CHECKPOINT_PATH}(.index/.data-...)" >&2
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
echo "Checkpoint under validation: ${CHECKPOINT_PATH}"
echo "Authorized fixed-validation contexts: 812000001-812000027"
echo "Authorized fixed-validation teacher seeds (stride 4 of the reserved 108): 812100001-812100105"
echo "Reserved and sealed: 813000001-813000108 (reserved evaluation)"
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__); print('GPUs:', tf.config.list_physical_devices('GPU'))"

SECONDS=0
"${PYTHON}" examples/run_nis_hmsc_v0_1_fixed_validation.py \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --workdir "${RUN_ROOT}" \
  --report "${RUN_ROOT}.report.json"

"${PYTHON}" - "${RUN_ROOT}.report.json" <<'PY'
import json
import sys

report = json.loads(open(sys.argv[1]).read())
checks = {
    "protocol": report["protocol"] == "neural_hmsc_importance_sampling_v0_1",
    "stage": report["stage"] == "fixed_validation",
    "n_contexts": report["n_contexts"] == 27,
    "native_gibbs_thin": report["native_gibbs_settings"]["thin"] == 80,
    "native_gibbs_chains": report["native_gibbs_settings"]["chains"] == 4,
    "decision_recorded": report["decision"] in (
        "fixed_validation_pass",
        "fixed_validation_parity_pass_efficiency_fail",
        "fixed_validation_fail",
    ),
}
if not all(checks.values()):
    raise SystemExit(f"NIS-HMSC v0.1 fixed-validation post-run validation failed: {checks}")
print(json.dumps({"validated": True, "checks": checks, "decision": report["decision"], "gates": report["gates"]}, indent=2))
PY

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "NIS-HMSC v0.1 fixed validation completed: ${RUN_ROOT}"
echo "813M (reserved evaluation) remains sealed."
