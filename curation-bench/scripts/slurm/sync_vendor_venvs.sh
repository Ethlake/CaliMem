#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$ROOT/scripts/slurm/apptainer_identity.sh"
ARTIFACT_ROOT=${ARTIFACT_ROOT:-$(cd "$ROOT/.." && pwd)/artifacts}
# Scratch root bound into the container (parent of the repo root on the cluster);
# override SCRATCH_ROOT for a different cluster layout.
SCRATCH_ROOT=${SCRATCH_ROOT:-$(cd "$ARTIFACT_ROOT/../.." && pwd)}
DATA_ROOT=${DATA_ROOT:-$ARTIFACT_ROOT/cache/curation-bench}
SIF=${SIF:-$DATA_ROOT/sif/curation-bench-codex.sif}
ROOT_VENV=${ROOT_VENV:-$DATA_ROOT/venvs/curation-bench}
TRAIN_VENV=${TRAIN_VENV:-$DATA_ROOT/venvs/curation-train}
EVAL_VENV=${EVAL_VENV:-$DATA_ROOT/venvs/VLMEvalKit}
UV_CACHE_DIR=${UV_CACHE_DIR:-$DATA_ROOT/uv-cache}
CONTAINER_PYTHON=${CONTAINER_PYTHON:-/usr/bin/python3.12}

validate_contained_venvs() {
  local cmd=(
    apptainer exec
    --nv
    --cleanenv
    --contain
    --bind $SCRATCH_ROOT:$SCRATCH_ROOT
    --env ROOT="$ROOT"
    --env ROOT_VENV="$ROOT_VENV"
    --env TRAIN_VENV="$TRAIN_VENV"
    --env EVAL_VENV="$EVAL_VENV"
    "$SIF"
    bash -lc
    'set -euo pipefail
     for script in "$ROOT_VENV/bin/datacuration-bench" "$TRAIN_VENV/bin/curation-train" "$TRAIN_VENV/bin/accelerate"; do
         test -x "$script"
         IFS= read -r first_line < "$script" || true
         case "$first_line" in
             "#!"/*)
                 interpreter=${first_line#\#!}
                 interpreter=${interpreter%%[[:space:]]*}
                 test -x "$interpreter"
                 ;;
         esac
     done
     test -x "$ROOT_VENV/bin/python"
     test -x "$ROOT_VENV/bin/datacuration-bench"
     "$ROOT_VENV/bin/python" -c "import benchmark.cli"
     "$ROOT_VENV/bin/datacuration-bench" --help >/dev/null
     test -x "$TRAIN_VENV/bin/python"
     "$TRAIN_VENV/bin/python" -c "import curation_train, accelerate"
     test -x "$EVAL_VENV/bin/python"
     "$EVAL_VENV/bin/python" -c "import vlmeval"'
  )

  printf 'Validation command:'
  printf ' %q' "${cmd[@]}"
  printf '\n'

  if [[ "${DRY_RUN:-0}" == "1" ]]; then
      return 0
  fi
  "${cmd[@]}"
}

if [[ ! -f "$SIF" ]]; then
    echo "missing SIF: $SIF" >&2
    echo "Run scripts/slurm/build_codex_sif.sh first." >&2
    exit 1
fi

slurm_apptainer_clear_inherited_bind_env

if [[ "${CHECK_ONLY:-0}" == "1" ]]; then
    validate_contained_venvs
    exit 0
fi

mkdir -p "$(dirname "$ROOT_VENV")" "$(dirname "$TRAIN_VENV")" "$(dirname "$EVAL_VENV")" "$UV_CACHE_DIR"

if [[ "${RECREATE:-0}" == "1" ]]; then
    rm -rf "$ROOT_VENV" "$TRAIN_VENV" "$EVAL_VENV"
fi

cmd=(
  apptainer exec
  --nv
  --cleanenv
  --bind $SCRATCH_ROOT:$SCRATCH_ROOT
  --env ROOT="$ROOT"
  --env ROOT_VENV="$ROOT_VENV"
  --env TRAIN_VENV="$TRAIN_VENV"
  --env EVAL_VENV="$EVAL_VENV"
  --env UV_CACHE_DIR="$UV_CACHE_DIR"
  --env CONTAINER_PYTHON="$CONTAINER_PYTHON"
  "$SIF"
  bash -lc
  'set -euo pipefail
   cd "$ROOT"
   UV_PROJECT_ENVIRONMENT="$ROOT_VENV" uv sync --project "$ROOT" --python "$CONTAINER_PYTHON" --no-managed-python
   UV_PROJECT_ENVIRONMENT="$TRAIN_VENV" uv sync --project "$ROOT/vendor/curation-train" --python "$CONTAINER_PYTHON" --no-managed-python
   UV_PROJECT_ENVIRONMENT="$EVAL_VENV" uv sync --project "$ROOT/vendor/VLMEvalKit" --python "$CONTAINER_PYTHON" --no-managed-python'
)

printf 'Command:'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    exit 0
fi

"${cmd[@]}"
validate_contained_venvs
