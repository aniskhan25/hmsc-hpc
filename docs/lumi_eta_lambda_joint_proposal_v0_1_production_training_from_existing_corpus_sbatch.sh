#!/bin/bash -l
#SBATCH --job-name=eta-lambda-joint-proposal-v0-1-train-from-corpus
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# Follow-up to job 21910928 (docs/lumi_eta_lambda_joint_proposal_v0_1_production_training_sbatch.sh),
# which completed all 72 contexts' MCMC (~62.6h) but got only 58/72
# eligible -- two short of that script's own unvalidated
# --min-eligible-contexts=60 default (not specified in this protocol's
# preregistration), so it exited without training. Rather than discard
# that compute and resubmit from scratch, this loads the existing
# per-context posterior.h5 shards directly (no re-sampling) and runs only
# the training phase on the 58 eligible contexts. See
# examples/run_eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus.py
# for the fingerprint/eligibility integrity checks this performs before
# training.
#
# No new seed is opened -- this only reads data already produced under
# the 840200M/840300M production-training authorization. Short time
# budget: NIS-HMSC's own completed production run (same MAF
# density-estimation training objective) measured an 18-minute training
# phase at full scale; 2h gives large margin.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
SOURCE_RUN_ROOT="${SOURCE_RUN_ROOT:-${USER_WORK}/hmsc-hpc-runs/eta_lambda_joint_proposal_v0_1_production_training_21910928}"
SOURCE_REPORT="${SOURCE_REPORT:-${SOURCE_RUN_ROOT}.report.json}"
RUN_NAME="${RUN_NAME:-eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus_${SLURM_JOB_ID:-manual}}"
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
"${PYTHON}" examples/run_eta_lambda_joint_proposal_v0_1_production_training_from_existing_corpus.py \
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
    "stage": report["stage"] == "production_training",
    "corpus_source_recorded": report.get("corpus_source", "").startswith("existing_lumi_run"),
    "n_eligible_contexts": report["n_eligible_contexts"] == 58,
    "decision_recorded": report["decision"] in (
        "production_training_complete_final_epoch_selected",
        "production_training_failed_nonfinite_loss",
    ),
}
if not all(checks.values()):
    raise SystemExit(f"post-run validation failed: {checks}")
print(json.dumps({"validated": True, "checks": checks, "decision": report["decision"]}, indent=2))
PY

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "eta_lambda_joint_proposal_v0_1 production training (from existing corpus) completed: ${RUN_ROOT}"
