#!/usr/bin/env bash
set -euo pipefail

# In-container runtime fail-fast isolation preflight. Run before the real work in
# both the agent container (before `codex exec`) and the compute stage container
# (before `datacuration-bench finetune|eval`).
#
# Asserts that each managed code dir, at its identity path inside the container,
# carries the expected `.code_snapshot` sentinel — i.e. the frozen snapshot is the
# thing actually mounted there, not the live tree leaking through (e.g. an
# Apptainer overlay-ordering regression on the compute node). Aborts loudly on a
# mismatch rather than silently importing live code.
#
# Required env:
#   CODE_SNAPSHOT_ID     expected sentinel content
#   CODE_IDENTITY_ROOT   the curation-bench identity path inside the container
#   CODE_ISOLATION_DIRS  space-separated dirs (relative to CODE_IDENTITY_ROOT)

: "${CODE_SNAPSHOT_ID:?CODE_SNAPSHOT_ID not set}"
: "${CODE_IDENTITY_ROOT:?CODE_IDENTITY_ROOT not set}"
: "${CODE_ISOLATION_DIRS:?CODE_ISOLATION_DIRS not set}"

fail() {
    echo "CODE ISOLATION CHECK FAILED: $1" >&2
    exit 97
}

for d in $CODE_ISOLATION_DIRS; do
    marker="$CODE_IDENTITY_ROOT/$d/.code_snapshot"
    [[ -f "$marker" ]] || fail "missing snapshot sentinel: $marker (live tree leaking through?)"
    got=$(cat "$marker" 2>/dev/null || true)
    [[ "$got" == "$CODE_SNAPSHOT_ID" ]] || fail "snapshot sentinel mismatch at $marker (got '$got', want '$CODE_SNAPSHOT_ID')"
done

echo "code isolation OK (snapshot $CODE_SNAPSHOT_ID): $CODE_ISOLATION_DIRS" >&2
