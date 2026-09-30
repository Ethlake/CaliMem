#!/usr/bin/env bash

# Per-run code snapshot helpers for the Slurm launch path.
#
# Problem: the launchers bind the live curation-bench source (and the editable
# venvs import through it at absolute paths), so editing the working tree mutates
# what an already-running run executes. These helpers snapshot the run-affecting
# code once at init into `<run_root>/_code/`, then the launchers bind that frozen
# copy AT THE ORIGINAL IDENTITY PATHS (so the editable .pth resolves) instead of
# the live tree.
#
# Isolation is only as good as CODE_SNAPSHOT_MANIFEST below: anything imported or
# read via an absolute `…/curation-bench/...` path that is not listed silently
# falls through to the live tree. Keep this the single source of truth, and keep
# scripts/slurm/check_code_isolation.sh honest against it.
#
# Detection: each overlaid subtree gets a `.code_snapshot` sentinel containing the
# snapshot id (never present in the live tree). assert_code_isolation.sh checks it
# inside both containers, so a manifest gap or an Apptainer overlay-ordering
# regression aborts loudly instead of leaking to the live tree.

# Full set copied into the snapshot (relative to the curation-bench checkout).
CODE_SNAPSHOT_MANIFEST=(
    src
    vendor/curation-train
    vendor/VLMEvalKit
    scripts
    profiles
    skills
    protocols
    curation
)

# Subset bound at identity / overlaid on the compute node, and stamped with the
# sentinel. These are the absolute paths the editable venvs and CLI read.
CODE_SNAPSHOT_OVERLAY=(
    src
    vendor/curation-train
    vendor/VLMEvalKit
    scripts
    profiles
)

# Editable-import dirs the agent container binds at identity (src + vendor only;
# the agent binds the profile as a single file and scripts only at /code/scripts,
# so it cannot check those via the identity sentinel).
CODE_ISOLATION_DIRS_AGENT="src vendor/curation-train vendor/VLMEvalKit"
# The compute container overlays the full subset at identity.
CODE_ISOLATION_DIRS_COMPUTE="src vendor/curation-train vendor/VLMEvalKit scripts profiles"

# Echo the code-snapshot root for a suite dir; assert the derived/read-only layout
# (SUITE_DIR basename == shared). Fails explicitly on a flat/legacy suite dir.
slurm_code_root() {
    local suite_dir=$1
    if [[ "$(basename "$suite_dir")" != "shared" ]]; then
        echo "code snapshot requires the derived layout (SUITE_DIR basename 'shared'): $suite_dir" >&2
        return 1
    fi
    printf '%s\n' "$(dirname "$suite_dir")/_code"
}

# Create the snapshot if absent; reuse it if present (frozen across resumes).
# Sets and exports CODE_SNAPSHOT_ID. Args: <bench_repo> <code_root>.
slurm_code_snapshot_ensure() {
    local bench_repo=$1
    local code_root=$2
    local id_file="$code_root/.code_snapshot_id"

    if [[ -f "$id_file" ]]; then
        CODE_SNAPSHOT_ID=$(cat "$id_file")
        export CODE_SNAPSHOT_ID
        return 0
    fi
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        CODE_SNAPSHOT_ID="dry-run"
        export CODE_SNAPSHOT_ID
        return 0
    fi

    local commit dirty stamp id tmp rel
    commit=$(git -C "$bench_repo" rev-parse --short=12 HEAD 2>/dev/null || echo nogit)
    stamp=$(date +%Y%m%d_%H%M%S)
    id="${commit}-${stamp}-$$"
    tmp="${code_root}.tmp.$$"
    rm -rf "$tmp"
    mkdir -p "$tmp"

    for rel in "${CODE_SNAPSHOT_MANIFEST[@]}"; do
        if [[ -e "$bench_repo/$rel" ]]; then
            mkdir -p "$tmp/$(dirname "$rel")"
            cp -a "$bench_repo/$rel" "$tmp/$rel"
        fi
    done

    # Make the snapshot self-contained: a preserved symlink would still point at
    # the live tree (e.g. machine-local profiles symlinked to ../../artifacts),
    # defeating the freeze, or dangle (e.g. vestigial vendor/.venv). Replace a
    # symlink to a regular file with a frozen copy of its content; drop a symlink
    # to a directory or a broken link.
    #
    # Resolve the target via the ORIGINAL link in $bench_repo, not the copied one:
    # a relative symlink (../../artifacts/...) is valid at its source depth but
    # dangles once copied to $tmp/<rel>, so checking the copied link would wrongly
    # drop it.
    while IFS= read -r -d '' link; do
        local rel orig target
        rel=${link#"$tmp"/}
        orig="$bench_repo/$rel"
        target=$(readlink -f "$orig" 2>/dev/null || true)
        rm -f "$link"
        if [[ -n "$target" && -f "$target" ]]; then
            cp -a "$target" "$link"
        fi
    done < <(find "$tmp" -type l -print0)

    for rel in "${CODE_SNAPSHOT_OVERLAY[@]}"; do
        if [[ -d "$tmp/$rel" ]]; then
            printf '%s\n' "$id" > "$tmp/$rel/.code_snapshot"
        fi
    done

    {
        printf 'snapshot_id: %s\n' "$id"
        printf 'git_commit: %s\n' "$(git -C "$bench_repo" rev-parse HEAD 2>/dev/null || echo unknown)"
        printf 'git_status:\n'
        git -C "$bench_repo" status --short 2>/dev/null | sed 's/^/  /'
        printf 'apptainer_version: %s\n' "$(apptainer --version 2>/dev/null || echo unknown)"
        printf 'created: %s\n' "$(date -Is)"
        printf 'bench_repo: %s\n' "$bench_repo"
    } > "$tmp/SNAPSHOT.txt"
    printf '%s\n' "$id" > "$tmp/.code_snapshot_id"

    rm -rf "$code_root"
    mv "$tmp" "$code_root"
    CODE_SNAPSHOT_ID="$id"
    export CODE_SNAPSHOT_ID
}

# Require an existing snapshot (compute stages never create one). Sets and exports
# CODE_SNAPSHOT_ID. Args: <code_root>.
slurm_code_snapshot_require() {
    local code_root=$1
    local id_file="$code_root/.code_snapshot_id"
    if [[ ! -f "$id_file" ]]; then
        echo "missing code snapshot: $id_file" >&2
        echo "The run was not initialized with a code snapshot (init via slurmlaunch.sh/slurmbatchlaunch.sh)." >&2
        return 1
    fi
    CODE_SNAPSHOT_ID=$(cat "$id_file")
    export CODE_SNAPSHOT_ID
}

# Echo identity-overlay bind specs (src:dst:ro) for the compute node. Args:
# <code_root> <identity_root>.
slurm_code_overlay_specs() {
    local code_root=$1
    local identity_root=$2
    local rel
    for rel in "${CODE_SNAPSHOT_OVERLAY[@]}"; do
        if [[ -e "$code_root/$rel" ]]; then
            printf '%s:%s:ro\n' "$code_root/$rel" "$identity_root/$rel"
        fi
    done
}
