#!/bin/bash -l
#SBATCH --job-name=eta-lambda-per-factor-train
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# Stage 2 of the per-factor block redesign
# (docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_block_redesign_preregistration_2026-09-17.md):
# "Retrain: re-slice the existing 58-context real corpus per factor and
# retrain the shared proposal (no new MCMC)."
#
# Reads the same job-21910928 posterior.h5 shards the earlier nf=4 joint
# retraining (job 22081149) used, via
# examples/run_eta_lambda_joint_proposal_v0_1_per_factor_production_training.py
# -- no re-sampling, no new seed from the sealed 840200M/840300M block.
#
# Time budget: the joint design's own from-existing-corpus training
# (same MAF density-estimation objective, same corpus) needed well under
# its 2h budget. This run does ~4x as many (context, factor) training
# units per epoch (58 contexts x N_FACTORS=4), each over a 4x-smaller
# (130-dim, not 520-dim) proposal output -- net cost is not assumed to
# be identical, so this budget is set generously (3h) rather than
# copied unchanged, consistent with this protocol's repeated experience
# of LUMI time-budget corrections after real measurement (the M-H
# acceptance calibration stage needed two separate budget corrections
# for exactly this reason).

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
SOURCE_RUN_ROOT="${SOURCE_RUN_ROOT:-${USER_WORK}/hmsc-hpc-runs/eta_lambda_joint_proposal_v0_1_production_training_21910928}"
SOURCE_REPORT="${SOURCE_REPORT:-${SOURCE_RUN_ROOT}.report.json}"
RUN_NAME="${RUN_NAME:-eta_lambda_joint_proposal_v0_1_per_factor_production_training_${SLURM_JOB_ID:-manual}}"
RUN_ROOT="${RUN_ROOT:-${USER_WORK}/hmsc-hpc-runs/${RUN_NAME}}"

if [[ ! -f "${SOURCE_REPORT}" ]]; then
  echo "Source report not found: ${SOURCE_REPORT}" >&2
  exit 2
fi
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
echo "Source run root (read-only, no MCMC re-run): ${SOURCE_RUN_ROOT}"
echo "Source report: ${SOURCE_REPORT}"
echo "New run root (checkpoint output): ${RUN_ROOT}"
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"

SECONDS=0
"${PYTHON}" examples/run_eta_lambda_joint_proposal_v0_1_per_factor_production_training.py \
  --run-root "${SOURCE_RUN_ROOT}" \
  --source-report "${SOURCE_REPORT}" \
  --workdir "${RUN_ROOT}" \
  --report "${RUN_ROOT}.report.json"

"${PYTHON}" - "${RUN_ROOT}.report.json" <<'PY'
import json
import sys

report = json.loads(open(sys.argv[1]).read())
checks = {
    "protocol": report["protocol"] == "neural_hmsc_eta_lambda_joint_proposal_v0_1",
    "stage": report["stage"] == "per_factor_production_training",
    "corpus_source_recorded": report.get("corpus_source", "").startswith("existing_lumi_run"),
    "n_eligible_contexts": report["n_eligible_contexts"] == 58,
    "n_training_units_is_4x_contexts": report["n_training_units"] == report["n_eligible_contexts"] * report["n_factors"],
    "decision_recorded": report["decision"] in (
        "per_factor_production_training_complete_final_epoch_selected",
        "per_factor_production_training_failed_nonfinite_loss",
    ),
}
if not all(checks.values()):
    raise SystemExit(f"post-run validation failed: {checks}")
print(json.dumps({"validated": True, "checks": checks, "decision": report["decision"]}, indent=2))
PY

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "eta_lambda_joint_proposal_v0_1 per-factor production training completed: ${RUN_ROOT}"
