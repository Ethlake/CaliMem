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

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$ROOT/scripts/slurm/apptainer_identity.sh"
ARTIFACT_ROOT=${ARTIFACT_ROOT:-$(cd "$ROOT/.." && pwd)/artifacts}
# Scratch root bound into the container (parent of the repo root on the cluster);
# override SCRATCH_ROOT for a different cluster layout.
SCRATCH_ROOT=${SCRATCH_ROOT:-$(cd "$ARTIFACT_ROOT/../.." && pwd)}
DATA_ROOT=${DATA_ROOT:-$ARTIFACT_ROOT/cache/curation-bench}
OUTPUT_ROOT=${OUTPUT_ROOT:-$ARTIFACT_ROOT/curation-bench/runs}
SIF=${SIF:-$DATA_ROOT/sif/curation-bench-codex.sif}
ROOT_VENV=${ROOT_VENV:-$DATA_ROOT/venvs/curation-bench}
TRAIN_VENV=${TRAIN_VENV:-$DATA_ROOT/venvs/curation-train}
EVAL_VENV=${EVAL_VENV:-$DATA_ROOT/venvs/VLMEvalKit}
TIME_LIMIT=${TIME_LIMIT:-13:59:59}
PARTITION=${PARTITION:-ailab}
GPUS=${GPUS:-1}
CPUS_PER_TASK=${CPUS_PER_TASK:-4}
MEM_PER_CPU=${MEM_PER_CPU:-16G}
JOB_NAME=${JOB_NAME:-cb-${STAGE}}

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
if [[ "$(basename "$SUITE_DIR")" == "shared" ]]; then
    RUN_ROOT=$(dirname "$SUITE_DIR")
else
    RUN_ROOT=$SUITE_DIR
fi
LAUNCH_ROOT=${LAUNCH_ROOT:-$RUN_ROOT/_launch}
if [[ -n "${LOG_DIR:-}" ]]; then
    SBATCH_DIR=${SBATCH_DIR:-$LOG_DIR}
    SLURM_LOG_DIR=${SLURM_LOG_DIR:-$LOG_DIR}
else
    SBATCH_DIR=${SBATCH_DIR:-$LAUNCH_ROOT/_slurm/scripts}
    SLURM_LOG_DIR=${SLURM_LOG_DIR:-$LAUNCH_ROOT/_slurm/logs}
fi
if [[ "$STAGE" == "eval" && -z "${OPENAI_API_KEY:-}" && "${DRY_RUN:-0}" != "1" ]]; then
    echo "OPENAI_API_KEY is required for eval but is not set." >&2
    exit 1
fi
if [[ "$STAGE" == "finetune" && "${DRY_RUN:-0}" != "1" ]]; then
    CHECK_ONLY=1 "$ROOT/scripts/slurm/sync_vendor_venvs.sh"
fi

mkdir -p "$SBATCH_DIR" "$SLURM_LOG_DIR"
STAGE_HOME=${STAGE_HOME:-$LAUNCH_ROOT/_stage/home}
STAGE_NSS_DIR=${STAGE_NSS_DIR:-$LAUNCH_ROOT/_stage/nss}
STAGE_TORCHINDUCTOR_CACHE_DIR=${STAGE_TORCHINDUCTOR_CACHE_DIR:-$LAUNCH_ROOT/_stage/cache/torchinductor}
STAGE_TRITON_CACHE_DIR=${STAGE_TRITON_CACHE_DIR:-$LAUNCH_ROOT/_stage/cache/triton}
slurm_apptainer_identity_prepare "$SUITE_DIR" "$STAGE_HOME" "$STAGE_NSS_DIR"
slurm_apptainer_cache_prepare "$STAGE_TORCHINDUCTOR_CACHE_DIR" "$STAGE_TRITON_CACHE_DIR"
IDENTITY_EXPORTS=$(slurm_apptainer_identity_print_exports)
IDENTITY_EXEC_ARGS=$(slurm_apptainer_identity_print_exec_args "  ")
printf -v STAGE_HOME_Q '%q' "$BENCH_APPTAINER_HOME_HOST"
printf -v STAGE_PASSWD_Q '%q' "$BENCH_APPTAINER_PASSWD_FILE"
printf -v STAGE_GROUP_Q '%q' "$BENCH_APPTAINER_GROUP_FILE"
printf -v STAGE_TORCH_CACHE_Q '%q' "$BENCH_APPTAINER_TORCHINDUCTOR_CACHE_DIR"
printf -v STAGE_TRITON_CACHE_Q '%q' "$BENCH_APPTAINER_TRITON_CACHE_DIR"
stamp=$(date +%Y%m%d_%H%M%S)
script="$SBATCH_DIR/${JOB_NAME}-${stamp}.sbatch"

cat > "$script" <<EOF
#!/bin/bash
#SBATCH --job-name=$JOB_NAME
#SBATCH --output=$SLURM_LOG_DIR/${JOB_NAME}-%j.out
#SBATCH --error=$SLURM_LOG_DIR/${JOB_NAME}-%j.err
#SBATCH --time=$TIME_LIMIT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=$CPUS_PER_TASK
#SBATCH --mem-per-cpu=$MEM_PER_CPU
#SBATCH --gres=gpu:$GPUS
#SBATCH --partition=$PARTITION

set -euo pipefail

unset APPTAINER_BIND
unset APPTAINER_BINDPATH
unset SINGULARITY_BIND
unset SINGULARITY_BINDPATH

BENCH_APPTAINER_HOME_HOST=$STAGE_HOME_Q
BENCH_APPTAINER_PASSWD_FILE=$STAGE_PASSWD_Q
BENCH_APPTAINER_GROUP_FILE=$STAGE_GROUP_Q
BENCH_APPTAINER_TORCHINDUCTOR_CACHE_DIR=$STAGE_TORCH_CACHE_Q
BENCH_APPTAINER_TRITON_CACHE_DIR=$STAGE_TRITON_CACHE_Q

test -d "\$BENCH_APPTAINER_HOME_HOST"
test -f "\$BENCH_APPTAINER_PASSWD_FILE"
test -f "\$BENCH_APPTAINER_GROUP_FILE"
test -d "\$BENCH_APPTAINER_TORCHINDUCTOR_CACHE_DIR"
test -d "\$BENCH_APPTAINER_TRITON_CACHE_DIR"

export APPTAINER_CACHEDIR=\${APPTAINER_CACHEDIR:-$ARTIFACT_ROOT/cache/apptainer/cache}
export APPTAINER_TMPDIR=\${APPTAINER_TMPDIR:-$ARTIFACT_ROOT/cache/apptainer/tmp}
$IDENTITY_EXPORTS
export APPTAINERENV_BENCH_REPO="$ROOT"
export APPTAINERENV_BENCHMARK_SUITE_DIR="$SUITE_DIR"
export APPTAINERENV_SUITE_DIR="$SUITE_DIR"
export APPTAINERENV_BENCHMARK_OUTPUT_ROOT="$OUTPUT_ROOT"
export APPTAINERENV_BENCHMARK_DERIVED_STATE=\${BENCHMARK_DERIVED_STATE:-1}
export APPTAINERENV_UV_CACHE_DIR="$DATA_ROOT/uv-cache"
export APPTAINERENV_BENCHMARK_ROOT_VENV="$ROOT_VENV"
export APPTAINERENV_BENCHMARK_TRAIN_VENV="$TRAIN_VENV"
export APPTAINERENV_BENCHMARK_EVAL_VENV="$EVAL_VENV"
export APPTAINERENV_HF_HOME=\${HF_HOME:-$SCRATCH_ROOT/hf_home}
export APPTAINERENV_TRANSFORMERS_CACHE=\${TRANSFORMERS_CACHE:-$SCRATCH_ROOT/hf_home/transformers}
export APPTAINERENV_HF_DATASETS_CACHE=\${HF_DATASETS_CACHE:-$SCRATCH_ROOT/hf_home/datasets}
export APPTAINERENV_OPENAI_API_KEY=\${OPENAI_API_KEY:-}
export APPTAINERENV_OPENAI_API_BASE=\${OPENAI_API_BASE:-}

echo "host: \$(hostname -f)"
nvidia-smi

apptainer exec --nv --cleanenv \\
$IDENTITY_EXEC_ARGS
  --bind $SCRATCH_ROOT:$SCRATCH_ROOT \\
  "$SIF" \\
  bash -lc 'set -euo pipefail
    cd "\$BENCH_REPO"
    echo "container python: \$(python --version)"
    echo "container uv: \$(uv --version)"
    test -x "\$BENCHMARK_ROOT_VENV/bin/python"
    test -x "\$BENCHMARK_ROOT_VENV/bin/datacuration-bench"
    test -x "\$BENCHMARK_TRAIN_VENV/bin/python"
    test -x "\$BENCHMARK_EVAL_VENV/bin/python"
    "\$BENCHMARK_ROOT_VENV/bin/datacuration-bench" $STAGE'
EOF

chmod +x "$script"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "Suite: $SUITE_DIR"
    echo "$script"
    sed -n '1,220p' "$script"
    exit 0
fi

sbatch "$script"
