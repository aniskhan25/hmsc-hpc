#!/bin/bash -l
#SBATCH --job-name=eta-lambda-joint-proposal-v0-1-prod-train
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# Production training for the Eta/Lambda joint-proposal candidate
# (neural_hmsc_eta_lambda_joint_proposal_v0_1) Milestone 1. Opens the
# sealed 840200M/840300M production-training block. Fits the frozen
# context encoder and MAF flow proposal only, via conditional
# maximum-likelihood density estimation -- never invokes the
# Metropolis-Hastings machinery (that is Fixed Validation, a separate,
# later, not-yet-authorized stage).
#
# Teacher-chain budget: 180000 sweeps/chain (transient=60000, thin=120,
# samples=1000, 4 chains), NOT the single-dataset escalation procedure's
# own level-1 result (45000 sweeps). A 4-context local smoke test at
# level 1 found only 1/4 real production contexts eligible (one severe
# 87% outlier); re-testing the same 4 contexts at levels 2 (90000) and 3
# (180000) resolved this cleanly (1/4 -> 3/4 -> 4/4 eligible, tight
# 2.1%-3.2% margins at level 3, no outliers) -- see
# docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_production_training_smoketest_diagnosis_2026-09-09.md
# for the full record. This is real evidence from real production seeds,
# not a re-run of the single non-ledger-seed dataset the original
# escalation procedure used.
#
# CPU partition, not GPU: same reasoning as
# docs/lumi_flow_transport_v0_1_production_training_sbatch.sh and
# docs/lumi_nis_hmsc_v0_1_production_training_sbatch.sh -- the classical
# Gibbs teacher sampler is a sequential loop of small-to-medium
# TensorFlow ops (100 sites x 30 species, one 100x100 spatial precision
# matrix per sweep), and GPUs measured substantially slower for this
# workload shape on this branch's prior protocols. The encoder/MAF
# network is comparably small.
#
# Time budget: an earlier local-timing-based estimate (~33h) turned out
# to understate LUMI's actual per-chain cost -- a first live attempt
# (job 21909569, cancelled after 2 chains once the pattern was clear)
# measured a steady ~763s/chain at the 180000-sweep budget on LUMI's
# `small` partition, roughly 2x the local rate (the opposite of
# flow_transport's own LUMI-vs-local comparison, where LUMI ran faster
# -- this protocol's heavier per-sweep spatial-precision-matrix work
# apparently does not follow that pattern). 288 chains sequential
# (one sample() call per chain) -> ~61h MCMC. NIS-HMSC's own completed
# production run (same MAF density-estimation training objective)
# measured an 18-minute training phase at full scale, so training is not
# the bottleneck here. 72h (the `small` partition's ceiling) is used
# because the ~61h MCMC estimate alone leaves only ~1.17x margin at that
# ceiling -- thinner than this project's usual ~1.3-1.6x margin, and
# there is no larger single-job budget available on this partition to
# widen it further. The production-training script writes its interim
# report after every context's MCMC completes (not just once at the very
# end), specifically so that if this job is still killed by the time
# limit, every context computed so far is preserved on disk rather than
# the whole run being lost -- see the smoke-test diagnosis doc for why
# this safeguard was added.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
RUN_NAME="${RUN_NAME:-eta_lambda_joint_proposal_v0_1_production_training_${SLURM_JOB_ID:-manual}}"
RUN_ROOT="${RUN_ROOT:-${USER_WORK}/hmsc-hpc-runs/${RUN_NAME}}"
CONFIRMATION="${CONFIRMATION:-}"
EXPECTED_CONFIRMATION="GENERATE_ETA_LAMBDA_JOINT_PROPOSAL_V0_1_840M_PRODUCTION_TRAINING"
EXPECTED_PREREGISTRATION_SHA256="820b854bb0b3a8b0c367fec8dcd00737820e41dac0baa2c9f065eef4c7c8b31d"
EXPECTED_SEED_AUDIT_SHA256="18407e76a3bd8a2209e8a8eaac789476e8bd880fcc3011ebe641c839cc8d9fd1"

if [[ "${CONFIRMATION}" != "${EXPECTED_CONFIRMATION}" ]]; then
  echo "Refusing to open the 840200M/840300M production-training block." >&2
  echo "Set CONFIRMATION=${EXPECTED_CONFIRMATION}." >&2
  exit 2
fi
if [[ -e "${RUN_ROOT}" ]]; then
  echo "Refusing to reuse an existing eta_lambda_joint_proposal production-training run root: ${RUN_ROOT}" >&2
  exit 2
fi

mkdir -p output
module use /appl/local/csc/modulefiles
module load tensorflow/2.16
source "${VENV}/bin/activate"
cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
# Same silent-timeout-data-loss fix NIS-HMSC's and flow_transport's
# production training needed: unbuffered stdout so per-context
# eligibility and per-epoch losses survive a timeout kill.
export PYTHONUNBUFFERED=1
export SINGULARITYENV_PYTHONPATH="${PYTHONPATH}"
export APPTAINERENV_PYTHONPATH="${PYTHONPATH}"
export MPLCONFIGDIR="${RUN_ROOT}.mpl"
export XDG_CACHE_HOME="${RUN_ROOT}.cache"

OBSERVED_PREREGISTRATION_SHA256="$(
  sha256sum docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_preregistration_2026-09-07.md |
    awk '{print $1}'
)"
OBSERVED_SEED_AUDIT_SHA256="$(
  sha256sum docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_seed_audit_2026-09-07.json.md |
    awk '{print $1}'
)"
if [[ "${OBSERVED_PREREGISTRATION_SHA256}" != "${EXPECTED_PREREGISTRATION_SHA256}" ]]; then
  echo "eta_lambda_joint_proposal_v0_1 preregistration hash differs." >&2
  exit 2
fi
if [[ "${OBSERVED_SEED_AUDIT_SHA256}" != "${EXPECTED_SEED_AUDIT_SHA256}" ]]; then
  echo "eta_lambda_joint_proposal_v0_1 seed-audit hash differs." >&2
  exit 2
fi

echo "Repository: ${REPO_DIR}"
echo "Run root: ${RUN_ROOT}"
echo "Authorized production-training contexts: 840200001-840200072"
echo "Authorized production-training teacher seeds (288 of 576 reserved, 4/context): 840300001-840300288"
echo "Authorized network/shuffle seeds: 840900001-840900002"
echo "Reserved and sealed: 840300289-840300576 (unused teacher-seed headroom), 840400001-840800108 (fixed validation, gold-standard reference), 840900003 (MH proposal sampling)"
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__); print('GPUs:', tf.config.list_physical_devices('GPU'))"

SECONDS=0
"${PYTHON}" examples/run_eta_lambda_joint_proposal_v0_1_production_training.py \
  --workdir "${RUN_ROOT}" \
  --report "${RUN_ROOT}.report.json"

"${PYTHON}" - "${RUN_ROOT}.report.json" <<'PY'
import json
import sys

report = json.loads(open(sys.argv[1]).read())
checks = {
    "protocol": report["protocol"] == "neural_hmsc_eta_lambda_joint_proposal_v0_1",
    "stage": report["stage"] == "production_training",
    "full_scale": report["is_full_scale"] is True,
    "n_contexts": report["n_contexts"] == 72,
    "teacher_mcmc_transient": report["teacher_mcmc"]["transient"] == 60000,
    "teacher_mcmc_thin": report["teacher_mcmc"]["thin"] == 120,
    "teacher_mcmc_chains": report["teacher_mcmc"]["chains"] == 4,
    "eligibility_discrepancy_max": report["eligibility_discrepancy_max"] == 0.05,
    "decision_recorded": report["decision"] in (
        "production_training_complete_final_epoch_selected",
        "production_training_failed_nonfinite_loss",
        "production_training_closed_insufficient_eligible_contexts",
    ),
}
if not all(checks.values()):
    raise SystemExit(f"eta_lambda_joint_proposal_v0_1 production-training post-run validation failed: {checks}")
print(json.dumps({"validated": True, "checks": checks, "decision": report["decision"]}, indent=2))
PY

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "eta_lambda_joint_proposal_v0_1 production training completed: ${RUN_ROOT}"
echo "840300289-840300576, 840400001-840800108, 840900003 remain sealed."
