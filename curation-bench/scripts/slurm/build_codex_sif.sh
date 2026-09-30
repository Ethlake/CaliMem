#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
ARTIFACT_ROOT=${ARTIFACT_ROOT:-$(cd "$ROOT/.." && pwd)/artifacts}
DATA_ROOT=${DATA_ROOT:-$ARTIFACT_ROOT/cache/curation-bench}
SIF=${SIF:-$DATA_ROOT/sif/curation-bench-codex.sif}
DEF=${DEF:-$ROOT/apptainer/codex.def}

export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$ARTIFACT_ROOT/cache/apptainer/cache}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-$ARTIFACT_ROOT/cache/apptainer/tmp}

mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$(dirname "$SIF")"

read -r -a BUILD_ARGS <<< "${APPTAINER_BUILD_ARGS:---fakeroot}"
cmd=(apptainer build "${BUILD_ARGS[@]}" "$SIF" "$DEF")

printf 'Repository: %s\n' "$ROOT"
printf 'Definition: %s\n' "$DEF"
printf 'SIF: %s\n' "$SIF"
printf 'Command:'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    exit 0
fi

"${cmd[@]}"
