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

if [[ ! -f "$SIF" ]]; then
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
if [[ "$STAGE" == "finetune" ]]; then
    slurm_apptainer_validate_train_venv "$TRAIN_VENV"
fi
if [[ "$STAGE" == "eval" && -z "${OPENAI_API_KEY:-}" ]]; then
    echo "OPENAI_API_KEY is required for eval but is not set." >&2
    exit 1
fi

if [[ "$(basename "$SUITE_DIR")" == "shared" ]]; then
    RUN_ROOT=$(dirname "$SUITE_DIR")
else
    RUN_ROOT=$SUITE_DIR
fi
LAUNCH_ROOT=${LAUNCH_ROOT:-$RUN_ROOT/_launch}
STAGE_HOME=${STAGE_HOME:-$LAUNCH_ROOT/_stage/home}
STAGE_NSS_DIR=${STAGE_NSS_DIR:-$LAUNCH_ROOT/_stage/nss}
STAGE_TORCHINDUCTOR_CACHE_DIR=${STAGE_TORCHINDUCTOR_CACHE_DIR:-$LAUNCH_ROOT/_stage/cache/torchinductor}
STAGE_TRITON_CACHE_DIR=${STAGE_TRITON_CACHE_DIR:-$LAUNCH_ROOT/_stage/cache/triton}
slurm_apptainer_identity_prepare "$SUITE_DIR" "$STAGE_HOME" "$STAGE_NSS_DIR"
slurm_apptainer_cache_prepare "$STAGE_TORCHINDUCTOR_CACHE_DIR" "$STAGE_TRITON_CACHE_DIR"

export APPTAINERENV_BENCH_REPO="$COMPUTE_ROOT"
export APPTAINERENV_BENCHMARK_SUITE_DIR="$SUITE_DIR"
export APPTAINERENV_SUITE_DIR="$SUITE_DIR"
export APPTAINERENV_BENCHMARK_OUTPUT_ROOT="$OUTPUT_ROOT"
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
slurm_apptainer_clear_inherited_bind_env

apptainer exec --nv --cleanenv \
  --home "$BENCH_APPTAINER_HOME_BIND" \
  --bind "$BENCH_APPTAINER_PASSWD_BIND" \
  --bind "$BENCH_APPTAINER_GROUP_BIND" \
  --bind $SCRATCH_ROOT:$SCRATCH_ROOT \
  "$SIF" \
  bash -lc 'set -euo pipefail
    cd "$BENCH_REPO"
    test -x "$BENCHMARK_ROOT_VENV/bin/python"
    test -x "$BENCHMARK_ROOT_VENV/bin/datacuration-bench"
    test -x "$BENCHMARK_TRAIN_VENV/bin/python"
    test -x "$BENCHMARK_EVAL_VENV/bin/python"
    "$BENCHMARK_ROOT_VENV/bin/datacuration-bench" '"$STAGE"
