#!/usr/bin/env bash
# Run the SWE-domain EVAL stage: an agentic SWE-bench-Verified resolve-rate.
#
# UNLIKE run_bench_stage_srun.sh (which enters the curation SIF), this stage runs
# entirely on the BARE HOST of the compute node. The eval pipeline — vLLM serve
# (env-vllm) -> mini-SWE-agent rollout (sweagent, --environment-class singularity)
# -> SWE-bench Apptainer grading harness (swebench) — issues `apptainer exec`
# itself, which cannot be nested inside the curation SIF. So we srun onto the
# allocation and run `datacuration-bench eval` via the curation-bench-HOST venv
# (a real host interpreter, editable-installed against the main checkout). The
# swe domain's run_evaluation then orchestrates the three conda-env tools by
# absolute path.
#
# The compute node is offline: the candidate checkpoint, the per-instance images
# (singularity rollout + eval SIFs), and the Verified dataset json must all be
# provisioned beforehand. Use with a swe-domain task (model qwen2.5-coder-7b-
# instruct), e.g. swe_traj_qwen7b_smoke / swe_traj_qwen7b_verified.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_ROOT=${BENCH_REPO_SCRIPT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}   # curation-bench/
COMPUTE_ROOT=${BENCH_REPO_COMPUTE:-$SCRIPT_ROOT}
ARTIFACT_ROOT=${ARTIFACT_ROOT:-$(cd "$COMPUTE_ROOT/.." && pwd)/artifacts}
# Scratch root bound into the container (parent of the repo root on the cluster);
# override SCRATCH_ROOT for a different cluster layout.
SCRATCH_ROOT=${SCRATCH_ROOT:-$(cd "$ARTIFACT_ROOT/../.." && pwd)}
DATA_ROOT=${DATA_ROOT:-$ARTIFACT_ROOT/cache/curation-bench}
OUTPUT_ROOT=${OUTPUT_ROOT:-$ARTIFACT_ROOT/curation-bench/runs}
# Host venv (real interpreter; the in-SIF curation-bench venv python dangles on
# the host). Editable-installed against the main checkout, so it runs live code.
ROOT_VENV_HOST=${ROOT_VENV_HOST:-$DATA_ROOT/venvs/curation-bench-host}
TRAIN_VENV=${TRAIN_VENV:-$DATA_ROOT/venvs/curation-train}
GPUS=${GPUS:-1}
CPUS_PER_TASK=${CPUS_PER_TASK:-8}
SRUN_JOB_ID=${SLURM_JOB_ID:-}

# SWE tooling (conda envs + harness checkout + apptainer image dirs). Defaults
# match the standard cluster layout; override via env. swe_evaluation.py reads the
# same SWE_* vars (these exports just make them explicit / overridable here).
SWE_VLLM_BIN=${SWE_VLLM_BIN:-$SCRATCH_ROOT/condaenvs/env-vllm/bin/vllm}
SWE_HARNESS_PYTHON=${SWE_HARNESS_PYTHON:-$SCRATCH_ROOT/condaenvs/swebench/bin/python}
SWE_HARNESS_REPO=${SWE_HARNESS_REPO:-$SCRATCH_ROOT/SWE-bench}
SWE_AGENT_BIN=${SWE_AGENT_BIN:-$SCRATCH_ROOT/condaenvs/sweagent/bin/mini-extra}
SWE_SIF_DIR=${SWE_SIF_DIR:-$SCRATCH_ROOT/swebench-sifs}
SWE_APPTAINER_BUILD_DIR=${SWE_APPTAINER_BUILD_DIR:-$SCRATCH_ROOT/swebench-apptainer-build}
SWE_OVERLAY_DIR=${SWE_OVERLAY_DIR:-$SCRATCH_ROOT/swebench-apptainer-overlays}

if [[ -z "$SRUN_JOB_ID" ]]; then
    echo "SLURM_JOB_ID is not set. Start an allocation with salloc first." >&2
    exit 1
fi
SUITE_DIR=${BENCHMARK_SUITE_DIR:-${SUITE_DIR:-}}
if [[ -z "$SUITE_DIR" || ! -d "$SUITE_DIR" ]]; then
    echo "missing suite directory: set BENCHMARK_SUITE_DIR (got '${SUITE_DIR:-}')" >&2
    exit 1
fi
SUITE_DIR=$(realpath "$SUITE_DIR")
if [[ ! -x "$ROOT_VENV_HOST/bin/datacuration-bench" && "${DRY_RUN:-0}" != "1" ]]; then
    echo "missing host CLI: $ROOT_VENV_HOST/bin/datacuration-bench" >&2
    exit 1
fi

RUN_ROOT=$(dirname "$SUITE_DIR")
LAUNCH_ROOT=${LAUNCH_ROOT:-$RUN_ROOT/_launch}
LOG_DIR=${LOG_DIR:-$LAUNCH_ROOT/_slurm/logs}
mkdir -p "$LOG_DIR" "$ARTIFACT_ROOT/cache/apptainer/cache" "$ARTIFACT_ROOT/cache/apptainer/tmp"
stamp=$(date +%Y%m%d_%H%M%S)
LOG_FILE=${LOG_FILE:-$LOG_DIR/srun-swe-eval-${stamp}.log}

# Apptainer state for the harness + rollout (both issue apptainer on the host).
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$ARTIFACT_ROOT/cache/apptainer/cache}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-$ARTIFACT_ROOT/cache/apptainer/tmp}

read -r -d '' INNER <<INNER_EOF || true
set -euo pipefail
cd "$COMPUTE_ROOT"
echo "host: \$(hostname -f)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

export BENCHMARK_SUITE_DIR="$SUITE_DIR"
export BENCHMARK_OUTPUT_ROOT="$OUTPUT_ROOT"
export BENCHMARK_DERIVED_STATE=1
export BENCHMARK_TRAIN_VENV="$TRAIN_VENV"
export HF_HOME=\${HF_HOME:-$SCRATCH_ROOT/hf_home}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

# SWE tool surface for tools/swe_evaluation.py.
export SWE_VLLM_BIN="$SWE_VLLM_BIN"
export SWE_HARNESS_PYTHON="$SWE_HARNESS_PYTHON"
export SWE_HARNESS_REPO="$SWE_HARNESS_REPO"
export SWE_AGENT_BIN="$SWE_AGENT_BIN"
export SWE_SIF_DIR="$SWE_SIF_DIR"
export SWE_APPTAINER_BUILD_DIR="$SWE_APPTAINER_BUILD_DIR"
export SWE_OVERLAY_DIR="$SWE_OVERLAY_DIR"
export APPTAINER_CACHEDIR="$APPTAINER_CACHEDIR"
export APPTAINER_TMPDIR="$APPTAINER_TMPDIR"

echo "== datacuration-bench eval (swe domain: serve -> rollout -> grade) =="
"$ROOT_VENV_HOST/bin/datacuration-bench" eval
INNER_EOF

cmd=(
    srun
    --jobid "$SRUN_JOB_ID"
    --overlap
    --chdir "$COMPUTE_ROOT"
    --nodes 1
    --ntasks 1
    --cpus-per-task "$CPUS_PER_TASK"
    --gres "gpu:$GPUS"
    bash -lc "$INNER"
)

printf 'Suite: %s\n' "$SUITE_DIR"
printf 'Host venv: %s\n' "$ROOT_VENV_HOST"
printf 'Log: %s\n' "$LOG_FILE"
printf 'Command:'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf 'DRY_RUN: command not executed\n'
    exit 0
fi

"${cmd[@]}" 2>&1 | tee "$LOG_FILE"
