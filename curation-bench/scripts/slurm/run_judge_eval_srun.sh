#!/usr/bin/env bash
# Run the benchmark EVAL stage with the paper's local LLM judge (Qwen3.5-27B).
#
# Serves the judge with vLLM INSIDE the same Apptainer container on the eval
# (compute) node, waits for readiness, then runs `datacuration-bench eval`. The
# candidate eval reaches the judge over loopback (Apptainer shares the host net
# namespace), so judge + candidate share one GPU — sized via JUDGE_GPU_MEM /
# EVAL_GPU_MEM. Use with a judge-enabled task (judge_api_base ->
# http://127.0.0.1:$JUDGE_PORT/v1/chat/completions), e.g.
# llava665k_llava_8bench_10k_judge.
#
# Background on the Apptainer-specific flags:
#   - --enforce-eager: Qwen3.5 is a Gated-DeltaNet hybrid; FULL CUDA-graph
#     capture asserts (num_cache_lines >= batch).
#   - ninja on PATH: the GDN prefill kernel JIT-compiles via flashinfer->ninja.
#   - no-think chat template: thinking would consume the judge's max_tokens.
set -euo pipefail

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

# Judge knobs (override via env).
JUDGE_MODEL_DIR=${JUDGE_MODEL_DIR:-$DATA_ROOT/models/Qwen3.5-27B}
JUDGE_SERVED_NAME=${JUDGE_SERVED_NAME:-Qwen3.5-27B}
# Per-allocation loopback port so two runs can share a node without colliding on
# the judge server (the candidate reaches the judge in-container over 127.0.0.1).
# Derived from the holder job id; override via JUDGE_PORT for manual debugging.
JUDGE_PORT=${JUDGE_PORT:-$(( 20000 + ( ${SRUN_JOB_ID:-0} % 20000 ) ))}
JUDGE_GPU_MEM=${JUDGE_GPU_MEM:-0.50}
EVAL_GPU_MEM=${EVAL_GPU_MEM:-0.40}
JUDGE_MAX_LEN=${JUDGE_MAX_LEN:-2048}
JUDGE_READY_TIMEOUT=${JUDGE_READY_TIMEOUT:-1200}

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
if [[ ! -d "$JUDGE_MODEL_DIR" && "${DRY_RUN:-0}" != "1" ]]; then
    echo "missing judge model dir: $JUDGE_MODEL_DIR" >&2
    echo "Download on a network node: huggingface-cli download Qwen/Qwen3.5-27B --local-dir $JUDGE_MODEL_DIR" >&2
    exit 1
fi

# Run root vs suite subtree: derived/read-only layout keeps compute-launch
# scaffolding at the run root under `_launch/` (agent-writable, bound rw into the
# agent container), one level above the `shared` suite subtree.
if [[ "$(basename "$SUITE_DIR")" == "shared" ]]; then
    RUN_ROOT=$(dirname "$SUITE_DIR")
else
    RUN_ROOT=$SUITE_DIR
fi
LAUNCH_ROOT=${LAUNCH_ROOT:-$RUN_ROOT/_launch}
# Frozen per-run code snapshot, overlaid at identity below (require, never create).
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

# Generate the no-think chat template on the host (python3 available; the model
# template is readable). Written under the run-root _launch/_stage dir.
JUDGE_NOTHINK_TEMPLATE=${JUDGE_NOTHINK_TEMPLATE:-$LAUNCH_ROOT/_stage/judge-nothink.jinja}
if [[ "${DRY_RUN:-0}" != "1" ]]; then
    python3 "$SCRIPT_ROOT/scripts/slurm/make_nothink_template.py" \
        "$JUDGE_MODEL_DIR/chat_template.jinja" "$JUDGE_NOTHINK_TEMPLATE"
fi

LOG_DIR=${LOG_DIR:-$LAUNCH_ROOT/_slurm/logs}
mkdir -p "$LOG_DIR" "$ARTIFACT_ROOT/cache/apptainer/cache" "$ARTIFACT_ROOT/cache/apptainer/tmp"
stamp=$(date +%Y%m%d_%H%M%S)
LOG_FILE=${LOG_FILE:-$LOG_DIR/srun-judge-eval-${stamp}.log}

export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$ARTIFACT_ROOT/cache/apptainer/cache}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-$ARTIFACT_ROOT/cache/apptainer/tmp}
export APPTAINERENV_BENCH_REPO="$COMPUTE_ROOT"
export APPTAINERENV_BENCHMARK_SUITE_DIR="$SUITE_DIR"
export APPTAINERENV_SUITE_DIR="$SUITE_DIR"
export APPTAINERENV_BENCHMARK_OUTPUT_ROOT="$OUTPUT_ROOT"
# Runtime isolation preflight inputs (see assert_code_isolation.sh).
export APPTAINERENV_CODE_SNAPSHOT_ID="$CODE_SNAPSHOT_ID"
export APPTAINERENV_CODE_IDENTITY_ROOT="$COMPUTE_ROOT"
export APPTAINERENV_CODE_ISOLATION_DIRS="$CODE_ISOLATION_DIRS_COMPUTE"
export APPTAINERENV_BENCHMARK_DERIVED_STATE=${BENCHMARK_DERIVED_STATE:-1}
export APPTAINERENV_UV_CACHE_DIR="$DATA_ROOT/uv-cache"
export APPTAINERENV_BENCHMARK_ROOT_VENV="$ROOT_VENV"
export APPTAINERENV_BENCHMARK_TRAIN_VENV="$TRAIN_VENV"
export APPTAINERENV_BENCHMARK_EVAL_VENV="$EVAL_VENV"
export APPTAINERENV_HF_HOME=${HF_HOME:-$SCRATCH_ROOT/hf_home}
# Judge serve parameters into the container.
export APPTAINERENV_JUDGE_MODEL_DIR="$JUDGE_MODEL_DIR"
export APPTAINERENV_JUDGE_SERVED_NAME="$JUDGE_SERVED_NAME"
export APPTAINERENV_JUDGE_PORT="$JUDGE_PORT"
export APPTAINERENV_JUDGE_GPU_MEM="$JUDGE_GPU_MEM"
export APPTAINERENV_EVAL_GPU_MEM="$EVAL_GPU_MEM"
export APPTAINERENV_JUDGE_MAX_LEN="$JUDGE_MAX_LEN"
export APPTAINERENV_JUDGE_READY_TIMEOUT="$JUDGE_READY_TIMEOUT"
export APPTAINERENV_JUDGE_NOTHINK_TEMPLATE="$JUDGE_NOTHINK_TEMPLATE"
slurm_apptainer_clear_inherited_bind_env

# In-container: serve judge -> wait ready -> run harness eval -> stop judge.
read -r -d '' INNER <<'INNER_EOF' || true
set -euo pipefail
cd "$BENCH_REPO"
"$BENCH_REPO/scripts/slurm/assert_code_isolation.sh"
echo "host: $(hostname -f)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
# ninja (GDN JIT) lives in the eval venv bin; ensure it is found on PATH.
export PATH="$BENCHMARK_EVAL_VENV/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

JUDGE_LOG="$(dirname "$JUDGE_NOTHINK_TEMPLATE")/judge_server.log"
echo "== serving judge $JUDGE_SERVED_NAME on 127.0.0.1:$JUDGE_PORT (log: $JUDGE_LOG) =="
"$BENCHMARK_EVAL_VENV/bin/vllm" serve "$JUDGE_MODEL_DIR" \
  --served-model-name "$JUDGE_SERVED_NAME" \
  --host 127.0.0.1 --port "$JUDGE_PORT" \
  --gpu-memory-utilization "$JUDGE_GPU_MEM" \
  --max-model-len "$JUDGE_MAX_LEN" \
  --trust-remote-code \
  --enforce-eager \
  --chat-template "$JUDGE_NOTHINK_TEMPLATE" \
  > "$JUDGE_LOG" 2>&1 &
JUDGE_PID=$!
cleanup() { echo "== stopping judge ($JUDGE_PID) =="; kill "$JUDGE_PID" 2>/dev/null || true; wait "$JUDGE_PID" 2>/dev/null || true; }
trap cleanup EXIT

base="http://127.0.0.1:$JUDGE_PORT/v1"
ready=0
tries=$(( JUDGE_READY_TIMEOUT / 5 ))
for i in $(seq 1 "$tries"); do
  if ! kill -0 "$JUDGE_PID" 2>/dev/null; then echo "JUDGE DIED"; tail -40 "$JUDGE_LOG"; exit 11; fi
  if curl -sf "$base/models" >/dev/null 2>&1; then ready=1; break; fi
  sleep 5
done
if [[ "$ready" != 1 ]]; then echo "JUDGE NOT READY in ${JUDGE_READY_TIMEOUT}s"; tail -40 "$JUDGE_LOG"; exit 12; fi
echo "judge READY"

# Candidate must leave GPU room for the judge; judge endpoint key may be any
# non-empty value (local vLLM has no --api-key).
export VLLM_GPU_MEMORY_UTILIZATION="$EVAL_GPU_MEM"
export OPENAI_API_KEY=dummy
# VLMEvalKit build_judge() prefers $LOCAL_LLM over the task's --judge value. If a
# profile sets LOCAL_LLM to a different (e.g. remote OpenAI-API) judge, force it
# to the locally served model so judge requests hit this server (otherwise they
# 404 and VLMEvalKit silently falls back to exact_matching).
export LOCAL_LLM="$JUDGE_SERVED_NAME"

echo "== running datacuration-bench eval (local Qwen3.5-27B judge) =="
set +e
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" eval
rc=$?
set -e
echo "== eval rc=$rc =="
exit $rc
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
    /usr/bin/apptainer exec --nv --cleanenv
    --home "$BENCH_APPTAINER_HOME_BIND"
    --bind "$BENCH_APPTAINER_PASSWD_BIND"
    --bind "$BENCH_APPTAINER_GROUP_BIND"
    --bind $SCRATCH_ROOT:$SCRATCH_ROOT
    "${CODE_OVERLAY_BIND_ARGS[@]}"
    "$SIF"
    bash -lc "$INNER"
)

printf 'Suite: %s\n' "$SUITE_DIR"
printf 'Judge: %s (%s) on 127.0.0.1:%s  gpu_mem=%s  eval_gpu_mem=%s\n' \
    "$JUDGE_SERVED_NAME" "$JUDGE_MODEL_DIR" "$JUDGE_PORT" "$JUDGE_GPU_MEM" "$EVAL_GPU_MEM"
printf 'Log: %s\n' "$LOG_FILE"
printf 'Command:'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf 'DRY_RUN: command not executed\n'
    exit 0
fi

"${cmd[@]}" 2>&1 | tee "$LOG_FILE"
