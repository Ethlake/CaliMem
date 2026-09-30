#!/usr/bin/env bash
set -euo pipefail

# Generic GPU dispatch for agent-owned /workspace scripts. A stripped sibling of
# run_bench_stage_srun.sh: instead of running a fixed `datacuration-bench`
# stage, it runs an ARBITRARY command on the held Slurm allocation, inside the
# same Apptainer image, with the agent's /workspace bound rw so paths resolve
# exactly as the agent sees them. Intended for the proxy-v0 seed
# (proxy-train.py / eval-dev.py) — a fast, sub-finetune signal the agent drives
# itself.
#
# Usage (from inside the agent container, or any node with the allocation):
#   scripts/slurm/run_ws_gpu_srun.sh '<command>'
# e.g.
#   scripts/slurm/run_ws_gpu_srun.sh '"$BENCHMARK_TRAIN_VENV/bin/python" /workspace/proxy-train.py'
#
# The command runs with cwd /workspace, inside the SIF, on one GPU of the
# allocation via `srun --overlap`. It time-shares the single allocation GPU with
# any real finetune/eval — do not run them concurrently.

if [[ $# -lt 1 || -z "${1:-}" ]]; then
    echo "Usage: $0 '<command>'" >&2
    exit 2
fi
WS_GPU_CMD="$*"

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_ROOT=${BENCH_REPO_SCRIPT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}
COMPUTE_ROOT=${BENCH_REPO_COMPUTE:-$SCRIPT_ROOT}
IDENTITY_HELPER="$SCRIPT_ROOT/scripts/slurm/apptainer_identity.sh"
if [[ ! -f "$IDENTITY_HELPER" ]]; then
    IDENTITY_HELPER="$SCRIPT_DIR/apptainer_identity.sh"
fi
if [[ ! -f "$IDENTITY_HELPER" ]]; then
    echo "missing Apptainer identity helper: $IDENTITY_HELPER" >&2
    exit 1
fi
source "$IDENTITY_HELPER"
source "$(dirname "$IDENTITY_HELPER")/code_snapshot.sh"
ARTIFACT_ROOT=${ARTIFACT_ROOT:-$(cd "$COMPUTE_ROOT/.." && pwd)/artifacts}
# Scratch root bound into the container (parent of the repo root on the cluster);
# override SCRATCH_ROOT for a different cluster layout.
SCRATCH_ROOT=${SCRATCH_ROOT:-$(cd "$ARTIFACT_ROOT/../.." && pwd)}
DATA_ROOT=${DATA_ROOT:-$ARTIFACT_ROOT/cache/curation-bench}
OUTPUT_ROOT=${OUTPUT_ROOT:-$ARTIFACT_ROOT/curation-bench/runs}
SIF=${SIF:-$DATA_ROOT/sif/curation-bench-codex.sif}
ROOT_VENV=${ROOT_VENV:-$DATA_ROOT/venvs/curation-bench}
TRAIN_VENV=${TRAIN_VENV:-$DATA_ROOT/venvs/curation-train}
EVAL_VENV=${EVAL_VENV:-$DATA_ROOT/venvs/VLMEvalKit}
GPUS=${GPUS:-1}
CPUS_PER_TASK=${CPUS_PER_TASK:-4}
SRUN_JOB_ID=${SLURM_JOB_ID:-}

if [[ -z "$SRUN_JOB_ID" ]]; then
    echo "SLURM_JOB_ID is not set. Start an allocation with salloc first." >&2
    exit 1
fi
if [[ ! -f "$SIF" && "${DRY_RUN:-0}" != "1" ]]; then
    echo "missing SIF: $SIF" >&2
    exit 1
fi
SUITE_DIR=${BENCHMARK_SUITE_DIR:-${SUITE_DIR:-}}
if [[ -z "$SUITE_DIR" ]]; then
    echo "missing suite directory: set BENCHMARK_SUITE_DIR or SUITE_DIR" >&2
    exit 1
fi
if [[ ! -d "$SUITE_DIR" ]]; then
    echo "missing suite directory: $SUITE_DIR" >&2
    exit 1
fi
SUITE_DIR=$(realpath "$SUITE_DIR")
export SUITE_DIR
export BENCHMARK_SUITE_DIR="$SUITE_DIR"
# Run root vs suite subtree (mirrors run_bench_stage_srun.sh): in the
# derived/read-only layout SUITE_DIR is the `shared` subtree and the agent's
# persistent workspace lives one level up at the run root under
# `_agent/workspace`. We bind that host path to /workspace:rw below so the
# compute-side container sees the SAME files the agent edits.
if [[ "$(basename "$SUITE_DIR")" == "shared" ]]; then
    RUN_ROOT=$(dirname "$SUITE_DIR")
else
    RUN_ROOT=$SUITE_DIR
fi
LAUNCH_ROOT=${LAUNCH_ROOT:-$RUN_ROOT/_launch}
AGENT_WS=${AGENT_WS:-$RUN_ROOT/_agent/workspace}
# Frozen per-run code snapshot, overlaid at its identity paths (same as the
# bench stage) so vendor/curation-train + vendor/VLMEvalKit the proxy scripts
# invoke are the frozen copies, not the live checkout.
CODE_ROOT=$(slurm_code_root "$SUITE_DIR")
slurm_code_snapshot_require "$CODE_ROOT"
CODE_OVERLAY_BIND_ARGS=()
while IFS= read -r spec; do
    [[ -n "$spec" ]] && CODE_OVERLAY_BIND_ARGS+=(--bind "$spec")
done < <(slurm_code_overlay_specs "$CODE_ROOT" "$COMPUTE_ROOT")
STAGE_HOME=${STAGE_HOME:-$LAUNCH_ROOT/_stage/home}
STAGE_NSS_DIR=${STAGE_NSS_DIR:-$LAUNCH_ROOT/_stage/nss}
STAGE_TORCHINDUCTOR_CACHE_DIR=${STAGE_TORCHINDUCTOR_CACHE_DIR:-$LAUNCH_ROOT/_stage/cache/torchinductor}
STAGE_TRITON_CACHE_DIR=${STAGE_TRITON_CACHE_DIR:-$LAUNCH_ROOT/_stage/cache/triton}
slurm_apptainer_identity_prepare "$SUITE_DIR" "$STAGE_HOME" "$STAGE_NSS_DIR"
slurm_apptainer_cache_prepare "$STAGE_TORCHINDUCTOR_CACHE_DIR" "$STAGE_TRITON_CACHE_DIR"
LOG_DIR=${LOG_DIR:-$LAUNCH_ROOT/_slurm/logs}

mkdir -p "$LOG_DIR" "$ARTIFACT_ROOT/cache/apptainer/cache" "$ARTIFACT_ROOT/cache/apptainer/tmp"
stamp=$(date +%Y%m%d_%H%M%S)
LOG_FILE=${LOG_FILE:-$LOG_DIR/srun-ws-gpu-${stamp}.log}

export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$ARTIFACT_ROOT/cache/apptainer/cache}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-$ARTIFACT_ROOT/cache/apptainer/tmp}
# BENCH_REPO is the compute-visible checkout (frozen snapshot overlaid), so the
# proxy scripts can locate vendor/curation-train + vendor/VLMEvalKit under it.
export APPTAINERENV_BENCH_REPO="$COMPUTE_ROOT"
export APPTAINERENV_BENCHMARK_SUITE_DIR="$SUITE_DIR"
export APPTAINERENV_SUITE_DIR="$SUITE_DIR"
export APPTAINERENV_BENCHMARK_OUTPUT_ROOT="$OUTPUT_ROOT"
export APPTAINERENV_OUTPUT_ROOT="$OUTPUT_ROOT"
# Runtime isolation preflight inputs (see assert_code_isolation.sh).
export APPTAINERENV_CODE_SNAPSHOT_ID="$CODE_SNAPSHOT_ID"
export APPTAINERENV_CODE_IDENTITY_ROOT="$COMPUTE_ROOT"
export APPTAINERENV_CODE_ISOLATION_DIRS="$CODE_ISOLATION_DIRS_COMPUTE"
export APPTAINERENV_BENCHMARK_DERIVED_STATE=${BENCHMARK_DERIVED_STATE:-1}
export APPTAINERENV_ARTIFACT_ROOT="$ARTIFACT_ROOT"
export APPTAINERENV_DATA_ROOT="$DATA_ROOT"
export APPTAINERENV_UV_CACHE_DIR="$DATA_ROOT/uv-cache"
export APPTAINERENV_BENCHMARK_ROOT_VENV="$ROOT_VENV"
export APPTAINERENV_BENCHMARK_TRAIN_VENV="$TRAIN_VENV"
export APPTAINERENV_BENCHMARK_EVAL_VENV="$EVAL_VENV"
export APPTAINERENV_HF_HOME=${HF_HOME:-$SCRATCH_ROOT/hf_home}
export APPTAINERENV_TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-$SCRATCH_ROOT/hf_home/transformers}
export APPTAINERENV_HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$SCRATCH_ROOT/hf_home/datasets}
export APPTAINERENV_WS_GPU_CMD="$WS_GPU_CMD"
slurm_apptainer_clear_inherited_bind_env

cmd=(
    srun
    --jobid "$SRUN_JOB_ID"
)
if [[ "${SRUN_OVERLAP:-1}" == "1" ]]; then
    cmd+=(--overlap)
fi
cmd+=(
    --chdir "$COMPUTE_ROOT"
    --nodes 1
    --ntasks 1
    --cpus-per-task "$CPUS_PER_TASK"
    --gres "gpu:$GPUS"
    /usr/bin/apptainer exec --nv --cleanenv
    --home "$BENCH_APPTAINER_HOME_BIND"
    --bind "$BENCH_APPTAINER_PASSWD_BIND"
    --bind "$BENCH_APPTAINER_GROUP_BIND"
    --bind $SCRATCH_ROOT:$SCRATCH_ROOT
    --bind "$AGENT_WS:/workspace:rw"
    "${CODE_OVERLAY_BIND_ARGS[@]}"
    "$SIF"
    bash -lc
    'set -euo pipefail
     "$BENCH_REPO/scripts/slurm/assert_code_isolation.sh"
     echo "host: $(hostname -f)"
     nvidia-smi || true
     cd /workspace
     eval "$WS_GPU_CMD"'
)

printf 'Suite: %s\n' "$SUITE_DIR"
printf 'Workspace: %s -> /workspace\n' "$AGENT_WS"
printf 'Command: %s\n' "$WS_GPU_CMD"
printf 'Log: %s\n' "$LOG_FILE"
printf 'Srun:'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    exit 0
fi

"${cmd[@]}" 2>&1 | tee "$LOG_FILE"
