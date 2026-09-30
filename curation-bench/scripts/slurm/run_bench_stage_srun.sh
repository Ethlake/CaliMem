#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 finetune|eval" >&2
    exit 2
fi

STAGE=$1
case "$STAGE" in
    finetune|eval) ;;
    *)
        echo "Usage: $0 finetune|eval" >&2
        exit 2
        ;;
esac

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
# Run root vs suite subtree: SUITE_DIR is the read-only `shared` subtree and
# compute-launch scaffolding lives one level up at the run root, under `_launch/`
# (agent-writable; bound rw into the agent container so the agent can launch this
# stage): `$RUN_ROOT/_launch/{_stage,_slurm}`.
RUN_ROOT=$(dirname "$SUITE_DIR")
LAUNCH_ROOT=${LAUNCH_ROOT:-$RUN_ROOT/_launch}
# Frozen per-run code snapshot (created at init; compute stages only require it).
# The live code is overlaid by the snapshot at its identity paths below so the
# stage imports the frozen copy, not the live checkout.
CODE_ROOT=$(slurm_code_root "$SUITE_DIR")
slurm_code_snapshot_require "$CODE_ROOT"
CODE_OVERLAY_BIND_ARGS=()
while IFS= read -r spec; do
    [[ -n "$spec" ]] && CODE_OVERLAY_BIND_ARGS+=(--bind "$spec")
done < <(slurm_code_overlay_specs "$CODE_ROOT" "$COMPUTE_ROOT")

# Extra host paths to expose to the compute container, as a comma-separated list of
# apptainer --bind specs, set by a profile's env block. Empty by default, so this is
# inert for every profile that does not set it. Needed when a task's dataset/model/eval
# assets live outside $SCRATCH_ROOT -- e.g. the text (Tulu-3) profile keeps its ~9GB of
# assets on the md127 array because the root disk (sda1) is near-full.
EXTRA_BIND_ARGS=()
if [[ -n "${BENCH_EXTRA_BINDS:-}" ]]; then
    IFS=',' read -r -a _extra_bind_specs <<< "$BENCH_EXTRA_BINDS"
    for spec in "${_extra_bind_specs[@]}"; do
        [[ -n "$spec" ]] && EXTRA_BIND_ARGS+=(--bind "$spec")
    done
fi
if [[ "$STAGE" == "finetune" && "${DRY_RUN:-0}" != "1" ]]; then
    slurm_apptainer_validate_train_venv "$TRAIN_VENV"
fi
STAGE_HOME=${STAGE_HOME:-$LAUNCH_ROOT/_stage/home}
STAGE_NSS_DIR=${STAGE_NSS_DIR:-$LAUNCH_ROOT/_stage/nss}
STAGE_TORCHINDUCTOR_CACHE_DIR=${STAGE_TORCHINDUCTOR_CACHE_DIR:-$LAUNCH_ROOT/_stage/cache/torchinductor}
STAGE_TRITON_CACHE_DIR=${STAGE_TRITON_CACHE_DIR:-$LAUNCH_ROOT/_stage/cache/triton}
# Per-run container /tmp on the md127-backed run dir (NOT the small root disk). The
# PerturBench finetune writes >1GB of transient files to /tmp; on the default
# host /tmp (sda1) that fills the near-full root disk and crashes the stage.
STAGE_TMP=${STAGE_TMP:-$LAUNCH_ROOT/_stage/tmp}
STAGE_MPL_DIR=${STAGE_MPL_DIR:-$LAUNCH_ROOT/_stage/cache/mpl}
slurm_apptainer_identity_prepare "$SUITE_DIR" "$STAGE_HOME" "$STAGE_NSS_DIR"
slurm_apptainer_cache_prepare "$STAGE_TORCHINDUCTOR_CACHE_DIR" "$STAGE_TRITON_CACHE_DIR"
mkdir -p "$STAGE_TMP" "$STAGE_MPL_DIR"
LOG_DIR=${LOG_DIR:-$LAUNCH_ROOT/_slurm/logs}
if [[ "$STAGE" == "eval" && -z "${OPENAI_API_KEY:-}" ]]; then
    cat >&2 <<'EOF'
Warning: OPENAI_API_KEY is not set. This is fine only for evals that do not
need a remote model judge/API. If the eval needs outbound API access, run it on
the visual-node Apptainer path instead of this srun path.
EOF
fi

mkdir -p "$LOG_DIR" "$ARTIFACT_ROOT/cache/apptainer/cache" "$ARTIFACT_ROOT/cache/apptainer/tmp"
stamp=$(date +%Y%m%d_%H%M%S)
LOG_FILE=${LOG_FILE:-$LOG_DIR/srun-${STAGE}-${stamp}.log}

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
# Derived-state model (marker-driven, read-only suite); on for the Slurm flow.
export APPTAINERENV_BENCHMARK_DERIVED_STATE=${BENCHMARK_DERIVED_STATE:-1}
export APPTAINERENV_UV_CACHE_DIR="$DATA_ROOT/uv-cache"
export APPTAINERENV_BENCHMARK_ROOT_VENV="$ROOT_VENV"
export APPTAINERENV_BENCHMARK_TRAIN_VENV="$TRAIN_VENV"
export APPTAINERENV_BENCHMARK_EVAL_VENV="$EVAL_VENV"
export APPTAINERENV_HF_HOME=${HF_HOME:-$SCRATCH_ROOT/hf_home}
export APPTAINERENV_TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-$SCRATCH_ROOT/hf_home/transformers}
export APPTAINERENV_HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$SCRATCH_ROOT/hf_home/datasets}
export APPTAINERENV_OPENAI_API_KEY=${OPENAI_API_KEY:-}
export APPTAINERENV_OPENAI_API_BASE=${OPENAI_API_BASE:-}
# GPU pin: forward CUDA_VISIBLE_DEVICES into the --cleanenv compute container
# (otherwise stripped, so a GPU model grabs GPU0). Default GPU4 if the profile
# env did not propagate to this stage wrapper. (Local operator fix.)
# scpert-native fix: `apptainer --nv` with a SINGLE-index CVD injects only that one GPU into the
# compute container, so the in-process trainer (whose per-run GPU is chosen by session.py from
# BENCHMARK_TRAIN_GPUS) can never reach any other GPU. When SCPERT_STAGE_GPUS is set (a device LIST),
# inject ALL of them so the process-level CVD can pick the target. Non-scpert stages are unaffected
# (SCPERT_STAGE_GPUS unset -> old single-GPU behavior).
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${SCPERT_STAGE_GPUS:-${CUDA_VISIBLE_DEVICES:-4}}"

# BLAS/OpenMP thread caps. The container is --cleanenv, so only APPTAINERENV_*
# vars cross; without this a profile that sets OMP_NUM_THREADS has no effect
# inside. Every var is EMPTY BY DEFAULT, so this is inert for every profile that
# does not set one. Why it matters: the CPU-only variant domains default each
# process to one BLAS thread per core -- 7 concurrent runs on a 255-core box came
# to ~2786 threads (load 1125) and spent more time context-switching than in
# GEMM. The fits here are ~1500x480, whose useful parallelism is well under 32.
for _t in OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS; do
    if [[ -n "${!_t:-}" ]]; then
        export "APPTAINERENV_${_t}=${!_t}"
    fi
done
# scpert-torch models (GEARS, PerturBench) train/eval in their OWN venv, selected by
# the profile's BENCHMARK_SCPERT_VENV. Forward it into the --cleanenv compute container
# (otherwise stripped -> runner._scpert_venv_python falls back to the curation-train
# venv, which has no torch/perturbench, and the stage fails). Default to the perturbench
# venv if the profile env did not propagate to this stage wrapper. (Local operator fix,
# mirrors CUDA_VISIBLE_DEVICES above.)
export APPTAINERENV_BENCHMARK_SCPERT_VENV="${BENCHMARK_SCPERT_VENV:-$DATA_ROOT/venvs/perturbench}"
# Text-eval vLLM knobs: forward into the --cleanenv compute container (otherwise stripped,
# so _eval_python() falls back to the train venv which has no vllm, and the vendored
# eval `import vllm` crashes). Second hop of the two-hop forward that mirrors
# BENCH_EXTRA_BINDS / CUDA_VISIBLE_DEVICES. Empty by default -> inert for HF-path runs.
if [[ -n "${BENCHMARK_TEXT_EVAL_VENV:-}" ]]; then export APPTAINERENV_BENCHMARK_TEXT_EVAL_VENV="$BENCHMARK_TEXT_EVAL_VENV"; fi
if [[ -n "${VLLM_GPU_MEM_UTIL:-}" ]]; then export APPTAINERENV_VLLM_GPU_MEM_UTIL="$VLLM_GPU_MEM_UTIL"; fi
if [[ -n "${VLLM_MAX_MODEL_LEN:-}" ]]; then export APPTAINERENV_VLLM_MAX_MODEL_LEN="$VLLM_MAX_MODEL_LEN"; fi
if [[ -n "${VLLM_USE_FLASHINFER_SAMPLER:-}" ]]; then export APPTAINERENV_VLLM_USE_FLASHINFER_SAMPLER="$VLLM_USE_FLASHINFER_SAMPLER"; fi
if [[ -n "${VLLM_SEED:-}" ]]; then export APPTAINERENV_VLLM_SEED="$VLLM_SEED"; fi
# 2026-09-06: these two were SET IN PROFILES BUT NEVER FORWARDED -- this list is a
# whitelist, and adding a key to a profile does nothing unless it is also added here.
#   VLLM_BATCH_INVARIANT: in slurm-tulu3-gpu{4,5} and slurm-less-gpu{6,7} since
#     2026-09-06 and silently dropped every time. The 20k tulu3 pair's bit-identical
#     iter_000 was credited to it and was in fact a quiet box: with a 4-GPU neighbour
#     running, the SAME untrained model scored 28.9569 vs 28.8459 across arms
#     (MMLU +0.04 / GSM8K -0.23 / BBH -0.37 pp; TruthfulQA and IFEval matched).
#   CUBLAS_WORKSPACE_CONFIG: in the slurm-opencode profiles. Harmless there only
#     because train_opencode_sft.py sets it itself via os.environ.setdefault before
#     torch.use_deterministic_algorithms -- the profile value never arrived.
if [[ -n "${VLLM_BATCH_INVARIANT:-}" ]]; then export APPTAINERENV_VLLM_BATCH_INVARIANT="$VLLM_BATCH_INVARIANT"; fi
if [[ -n "${CUBLAS_WORKSPACE_CONFIG:-}" ]]; then export APPTAINERENV_CUBLAS_WORKSPACE_CONFIG="$CUBLAS_WORKSPACE_CONFIG"; fi
if [[ -n "${VLLM_CACHE_ROOT:-}" ]]; then export APPTAINERENV_VLLM_CACHE_ROOT="$VLLM_CACHE_ROOT"; fi
if [[ -n "${FLASHINFER_WORKSPACE_BASE:-}" ]]; then export APPTAINERENV_FLASHINFER_WORKSPACE_BASE="$FLASHINFER_WORKSPACE_BASE"; fi
# Keep the compute stage's transient writes OFF the small near-full root disk (sda1):
# /tmp is bind-mounted to a md127-backed dir below, and TMPDIR + framework caches point
# into it. (Local operator fix: PerturBench finetune writes >1GB of temp; on sda1 that
# fills the root disk and crashes the run.)
export APPTAINERENV_TMPDIR=/tmp
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$STAGE_TORCHINDUCTOR_CACHE_DIR"
export APPTAINERENV_TRITON_CACHE_DIR="$STAGE_TRITON_CACHE_DIR"
export APPTAINERENV_XDG_CACHE_HOME="$LAUNCH_ROOT/_stage/cache"
export APPTAINERENV_MPLCONFIGDIR="$STAGE_MPL_DIR"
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
    --bind "$STAGE_TMP":/tmp
    "${CODE_OVERLAY_BIND_ARGS[@]}"
    "${EXTRA_BIND_ARGS[@]}"
    "$SIF"
    bash -lc
    'set -euo pipefail
     cd "$BENCH_REPO"
     "$BENCH_REPO/scripts/slurm/assert_code_isolation.sh"
     echo "host: $(hostname -f)"
     nvidia-smi
     test -x "$BENCHMARK_ROOT_VENV/bin/python"
     test -x "$BENCHMARK_ROOT_VENV/bin/datacuration-bench"
     test -x "$BENCHMARK_TRAIN_VENV/bin/python"
     test -x "$BENCHMARK_EVAL_VENV/bin/python"
     "$BENCHMARK_ROOT_VENV/bin/datacuration-bench" '"$STAGE"
)

printf 'Suite: %s\n' "$SUITE_DIR"
printf 'Log: %s\n' "$LOG_FILE"
printf 'Command:'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    exit 0
fi

"${cmd[@]}" 2>&1 | tee "$LOG_FILE"
