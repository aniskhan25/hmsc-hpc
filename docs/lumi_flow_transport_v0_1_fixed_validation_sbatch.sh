#!/bin/bash -l
#SBATCH --job-name=flow-transport-v0-1-fixed-validation
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=14:00:00
#SBATCH --output=output/%x-%j.out
#SBATCH --error=output/%x-%j.err

# Fixed Validation for the flow-matching transport-HMC candidate
# (neural_hmsc_flow_transport_v0_1) Milestone 1. Opens the sealed 822M
# fixed-validation seed block, scoring the frozen Fixed Validation Gates
# from docs/neural_hmsc_flow_transport_v0_1_preregistration_2026-08-04.md
# against the checkpoint from production training (job 21746648, see
# docs/neural_hmsc_flow_transport_v0_1_production_training_complete_2026-09-05.md).
#
# CPU partition, mem=180G: two real HMC diagnostics on LUMI (jobs 21767236,
# 21772491) directly measured cost at this candidate's real scale (100
# results + 100 burn-in, 4 chains, 75 species): wall-clock ~403s and peak
# RSS ~108GB per single run_transport_hmc call at N=100. This script makes
# 27 contexts x 2 candidates (identity_hmc, flow_transport_hmc) = 54 such
# calls sequentially in one process; 180G gives real margin above the
# single-call peak (measured 108GB) in case TF's CPU allocator does not
# fully release memory between distinct-shaped @tf.function retraces
# across calls, while staying safely under LUMI small-partition nodes'
# ~224GB physical ceiling. GPU was never considered: the classical
# native_gibbs teacher sampler measured ~8.5x slower on GPU for this exact
# workload shape under the closed NIS-HMSC protocol, and the augmented-ODE
# HMC machinery is CPU-bound dense-op work at this problem size, not a
# workload GPU kernel dispatch overhead would help.
#
# Time budget: 27 contexts x (~95s native_gibbs, from production's own
# measured ~95.4s/context) =~ 43 min, plus 27 x 2 x ~403s HMC =~ 6.0h,
# =~ 6.7h total estimated. 14h gives real margin, matching this protocol's
# established practice of budgeting well above the point estimate given
# LUMI-side timing has only been benchmarked at N=20/40/50/100 in isolation,
# not at the full 54-call sequence this job actually runs.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project_462000131}"
USER_WORK="${USER_WORK:-/scratch/${PROJECT_ID}/anisrahm}"
VENV="${VENV:-${USER_WORK}/venvs/hmsc_tf_env}"
PYTHON="${PYTHON:-${VENV}/bin/python3}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
RUN_NAME="${RUN_NAME:-flow_transport_v0_1_fixed_validation_${SLURM_JOB_ID:-manual}}"
RUN_ROOT="${RUN_ROOT:-${USER_WORK}/hmsc-hpc-runs/${RUN_NAME}}"
CONFIRMATION="${CONFIRMATION:-}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${USER_WORK}/hmsc-hpc-runs/flow_transport_v0_1_production_training_21746648/checkpoint/flow_transport_v0_1_production-1}"
EXPECTED_CONFIRMATION="GENERATE_FLOW_TRANSPORT_V0_1_822M_FIXED_VALIDATION"
EXPECTED_PREREGISTRATION_SHA256="73c4b8027cd7a78f850985007a99596ccdd7f41eeafe2cdffd9a16501c5d9cb1"
EXPECTED_SEED_AUDIT_SHA256="7c6bd336b98348277cdac062de0fdb0cef13385cdca0af7da048d84135405dbd"

if [[ "${CONFIRMATION}" != "${EXPECTED_CONFIRMATION}" ]]; then
  echo "Refusing to open the 822M fixed-validation block." >&2
  echo "Set CONFIRMATION=${EXPECTED_CONFIRMATION}." >&2
  exit 2
fi
if [[ -e "${RUN_ROOT}" ]]; then
  echo "Refusing to reuse an existing flow-transport fixed-validation run root: ${RUN_ROOT}" >&2
  exit 2
fi
if [[ ! -f "${CHECKPOINT_PATH}.index" ]]; then
  echo "Production checkpoint not found at ${CHECKPOINT_PATH}" >&2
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
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "Authorized fixed-validation contexts: 822000001-822000027"
echo "Authorized fixed-validation teacher seeds (all 108 reserved, 4 per context): 822100001-822100108"
echo "Reserved and sealed: 823000001-823100108 (reserved evaluation)"
"${PYTHON}" -c "import tensorflow as tf; print('TensorFlow:', tf.__version__); print('GPUs:', tf.config.list_physical_devices('GPU'))"

SECONDS=0
"${PYTHON}" examples/run_flow_transport_v0_1_fixed_validation.py \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --workdir "${RUN_ROOT}" \
  --report "${RUN_ROOT}.report.json"

"${PYTHON}" - "${RUN_ROOT}.report.json" <<'PY'
import json
import sys

report = json.loads(open(sys.argv[1]).read())
checks = {
    "protocol": report["protocol"] == "neural_hmsc_flow_transport_v0_1",
    "stage": report["stage"] == "fixed_validation",
    "full_scale": report["is_full_scale"] is True,
    "n_contexts": report["n_contexts"] == 27,
    "hmc_num_results": report["hmc_settings"]["num_results"] == 100,
    "hmc_num_burnin_steps": report["hmc_settings"]["num_burnin_steps"] == 100,
    "native_gibbs_thin": report["native_gibbs_settings"]["thin"] == 80,
    "native_gibbs_chains": report["native_gibbs_settings"]["chains"] == 4,
    "decision_recorded": report["decision"] in (
        "fixed_validation_pass",
        "fixed_validation_parity_pass_efficiency_fail",
        "fixed_validation_fail",
    ),
}
if not all(checks.values()):
    raise SystemExit(f"flow_transport_v0_1 fixed-validation post-run validation failed: {checks}")
print(json.dumps({"validated": True, "checks": checks, "decision": report["decision"]}, indent=2))
PY

printf 'wall_time_seconds=%s\n' "${SECONDS}" | tee "${RUN_ROOT}.wall_time.txt"
echo "flow_transport_v0_1 fixed validation completed: ${RUN_ROOT}"
echo "823M (reserved evaluation) remains sealed."
