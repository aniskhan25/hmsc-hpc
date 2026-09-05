#!/bin/bash -l
#SBATCH --job-name=flow-transport-v0-1-prod-train
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# Production training for the flow-matching transport-HMC candidate
# (neural_hmsc_flow_transport_v0_1) Milestone 1. Opens the sealed 821M
# production-training seed block. Local smoke testing
# (examples/run_flow_transport_v0_1_production_training.py with
# --n-contexts 9 --epochs 3 --min-eligible-contexts 1) already confirmed the
# training loop is mechanically correct (9/9 contexts eligible, finite and
# decreasing loss, checkpoint roundtrip); this script runs it at the full
# frozen scale (72 contexts, 200 epochs).
#
# CPU partition, not GPU: same reasoning as
# docs/lumi_nis_hmsc_v0_1_production_training_sbatch.sh -- the classical
# Gibbs teacher sampler is a sequential loop of many small (40-site x
# 75-species) TensorFlow ops, and a GPU measured ~8.5x slower for this exact
# workload shape on the closed NIS-HMSC protocol. The encoder/flow-matching
# network here is smaller still (no autoregressive coupling flow), so it
# does not need a GPU either.
#
# Time budget, larger than NIS-HMSC's 3h30m: this protocol's seed audit
# reserves 4 DISTINCT teacher-chain seeds per context (36 disposable /
# 288 production), not one shared seed for all 4 chains as NIS-HMSC used.
# HmscModel.sample's rng_seed sets one seed per call (chains within one call
# share it), so this protocol's teacher generation makes 4 separate
# single-chain sample() calls per context instead of NIS-HMSC's one
# 4-chains-in-one-call, each paying its own ~6-7s TF graph re-init overhead
# (this interpretation was already established and committed in the
# disposable gate, docs/neural_hmsc_flow_transport_v0_1_disposable_gate_2026-08-07.md,
# not a new decision made here). Local smoke test measured 2075s for 9
# contexts (~230s/context, ~4x NIS-HMSC's ~59-73s/context) and 24.2s for 3
# epochs on 9 contexts/1 batch-per-epoch. Linear extrapolation to full scale
# (72 contexts; 200 epochs x 6 batches/epoch): ~4.6h MCMC + ~2.7h training
# ~= 7.3h. 12h gives real margin over that estimate; the `small` partition
# allows up to 3 days, so this is not close to the partition's own ceiling.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
RUN_NAME="${RUN_NAME:-flow_transport_v0_1_production_training_${SLURM_JOB_ID:-manual}}"
RUN_ROOT="${RUN_ROOT:-${USER_WORK}/hmsc-hpc-runs/${RUN_NAME}}"
CONFIRMATION="${CONFIRMATION:-}"
EXPECTED_CONFIRMATION="GENERATE_FLOW_TRANSPORT_V0_1_821M_PRODUCTION_TRAINING"
EXPECTED_PREREGISTRATION_SHA256="73c4b8027cd7a78f850985007a99596ccdd7f41eeafe2cdffd9a16501c5d9cb1"
EXPECTED_SEED_AUDIT_SHA256="7c6bd336b98348277cdac062de0fdb0cef13385cdca0af7da048d84135405dbd"

if [[ "${CONFIRMATION}" != "${EXPECTED_CONFIRMATION}" ]]; then
  echo "Refusing to open the 821M production-training block." >&2
  echo "Set CONFIRMATION=${EXPECTED_CONFIRMATION}." >&2
  exit 2
fi
if [[ -e "${RUN_ROOT}" ]]; then
  echo "Refusing to reuse an existing flow-transport production-training run root: ${RUN_ROOT}" >&2
  exit 2
fi

mkdir -p output
module use /appl/local/csc/modulefiles
module load tensorflow/2.16
source "${VENV}/bin/activate"
cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
# Same silent-timeout-data-loss fix NIS-HMSC's production training needed:
# Python's default block-buffered stdout would otherwise lose the
# eligibility breakdown and epoch losses if a timeout killed the process
# before they flushed to the log file.
export PYTHONUNBUFFERED=1
export SINGULARITYENV_PYTHONPATH="${PYTHONPATH}"
export APPTAINERENV_PYTHONPATH="${PYTHONPATH}"
export MPLCONFIGDIR="${RUN_ROOT}.mpl"
export XDG_CACHE_HOME="${RUN_ROOT}.cache"

OBSERVED_PREREGISTRATION_SHA256="$(
  sha256sum docs/neural_hmsc_flow_transport_v0_1_preregistration_2026-08-04.md |
    awk '{print $1}'
)"
OBSERVED_SEED_AUDIT_SHA256="$(
  sha256sum docs/neural_hmsc_flow_transport_v0_1_seed_audit_2026-08-04.json.md |
    awk '{print $1}'
)"
if [[ "${OBSERVED_PREREGISTRATION_SHA256}" != "${EXPECTED_PREREGISTRATION_SHA256}" ]]; then
  echo "flow_transport_v0_1 preregistration hash differs." >&2
  exit 2
fi
if [[ "${OBSERVED_SEED_AUDIT_SHA256}" != "${EXPECTED_SEED_AUDIT_SHA256}" ]]; then
  echo "flow_transport_v0_1 seed-audit hash differs." >&2
  exit 2
fi

echo "Repository: ${REPO_DIR}"
echo "Run root: ${RUN_ROOT}"
echo "Authorized production-training contexts: 821000001-821000072"
echo "Authorized production-training teacher seeds (all 288 reserved, 4 per context): 821100001-821100288"
echo "Reserved and sealed: 822000001-823100108 (fixed validation, reserved evaluation)"
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__); print('GPUs:', tf.config.list_physical_devices('GPU'))"

SECONDS=0
"${PYTHON}" examples/run_flow_transport_v0_1_production_training.py \
  --workdir "${RUN_ROOT}" \
  --report "${RUN_ROOT}.report.json"

"${PYTHON}" - "${RUN_ROOT}.report.json" <<'PY'
import json
import sys

report = json.loads(open(sys.argv[1]).read())
checks = {
    "protocol": report["protocol"] == "neural_hmsc_flow_transport_v0_1",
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
    raise SystemExit(f"flow_transport_v0_1 production-training post-run validation failed: {checks}")
print(json.dumps({"validated": True, "checks": checks, "decision": report["decision"]}, indent=2))
PY

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "flow_transport_v0_1 production training completed: ${RUN_ROOT}"
echo "822M-823M (fixed validation, reserved evaluation) remain sealed."
