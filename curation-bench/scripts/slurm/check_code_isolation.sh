#!/usr/bin/env bash
set -euo pipefail

# Static code-isolation lint (standing regression guard). Two checks:
#   (1) Every editable-install finder root resolves to a path covered by
#       CODE_SNAPSHOT_MANIFEST — an editable rebuild that adds a source root must
#       be added to the manifest or it would import live.
#   (2) No Slurm launcher binds a runtime-code path (src/vendor/scripts/profiles/
#       skills/protocols/curation) from a live `$ROOT/...` source instead of
#       `$CODE_ROOT/...`. After the snapshot change all such bind SOURCES must be
#       snapshot-rooted.
#
# Exits non-zero on any finding. Run pre-launch / in CI.

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$ROOT/scripts/slurm/code_snapshot.sh"
WORKSPACE_ROOT=$(cd "$ROOT/.." && pwd)
DATA_ROOT=${DATA_ROOT:-$WORKSPACE_ROOT/artifacts/cache/curation-bench}
BENCH_REPO="$ROOT"

rc=0
note() { echo "[check] $*"; }
flag() { echo "LEAK RISK: $*" >&2; rc=1; }

manifest_covers() {
    # True if $1 (a bench-repo-relative path) is at or under a manifest entry.
    local p=$1 rel
    for rel in "${CODE_SNAPSHOT_MANIFEST[@]}"; do
        [[ "$p" == "$rel" || "$p" == "$rel/"* ]] && return 0
    done
    return 1
}

# (1) Editable finder roots ⊆ manifest.
note "checking editable-install finder roots against the manifest"
shopt -s nullglob
found_pth=0
declare -A seen_pth=()
for sp in "$DATA_ROOT"/venvs/*/lib/*/site-packages; do
    for pth in "$sp"/*.pth; do
        [[ -f "$pth" ]] || continue
        [[ -n "${seen_pth[$pth]:-}" ]] && continue
        seen_pth[$pth]=1
        # `|| [[ -n "$line" ]]` so a final line without a trailing newline (the
        # editable .pth files have none) is still processed.
        while IFS= read -r line || [[ -n "$line" ]]; do
            case "$line" in
                "$BENCH_REPO"/*)
                    found_pth=1
                    relpath=${line#"$BENCH_REPO"/}
                    if manifest_covers "$relpath"; then
                        note "  ok: $relpath ($(basename "$pth"))"
                    else
                        flag "editable root not in manifest: $relpath ($pth)"
                    fi
                    ;;
            esac
        done < "$pth"
    done
done
if [[ "$found_pth" == 0 ]]; then
    note "  (no venv editable .pth roots found under $DATA_ROOT; skipping check 1)"
fi
shopt -u nullglob

# (2) No live `$ROOT/<codedir>` used as a bind SOURCE in the launchers.
note "checking launchers for live runtime-code bind sources"
launchers=(
    "$ROOT/scripts/slurm/run_codex_agent_apptainer.sh"
    "$ROOT/scripts/slurm/shell_codex_apptainer.sh"
    "$ROOT/scripts/slurm/run_bench_stage_srun.sh"
    "$ROOT/scripts/slurm/run_judge_eval_srun.sh"
)
code_dirs='src|vendor|scripts|profiles|skills|protocols|curation'
for f in "${launchers[@]}"; do
    [[ -f "$f" ]] || continue
    # add_ro_bind/add_rw_bind/--bind with a live $ROOT/<codedir> source.
    while IFS= read -r hit; do
        flag "$f: live runtime-code bind source: $hit"
    done < <(grep -nE "(add_ro_bind|add_rw_bind|--bind)[[:space:]]+\"?\\\$ROOT/($code_dirs)(/|\"|:)" "$f" || true)
done

# (3) Critical vendored source files must be git-tracked. The snapshot copies the
# working tree (cp -a), so an untracked-but-present file works until a git clean /
# fresh checkout drops it, after which the snapshot silently ships broken code.
# vendor/VLMEvalKit/run.py imports result_transfer at runtime and the vendored
# .gitignore's `result*` rule once shadowed it; guard the whole class here.
note "checking that critical vendored source files are git-tracked"
critical_tracked_files=(
    "vendor/VLMEvalKit/run.py"
    "vendor/VLMEvalKit/vlmeval/utils/result_transfer.py"
)
for rel in "${critical_tracked_files[@]}"; do
    if [[ ! -e "$BENCH_REPO/$rel" ]]; then
        flag "critical vendored file missing from working tree: $rel"
    elif [[ -z "$(git -C "$BENCH_REPO" ls-files -- "$rel")" ]]; then
        flag "critical vendored file present but NOT git-tracked (a git clean would drop it from the snapshot): $rel"
    else
        note "  ok: tracked: $rel"
    fi
done

if [[ "$rc" == 0 ]]; then
    echo "code isolation lint: PASS"
else
    echo "code isolation lint: FAIL" >&2
fi
exit "$rc"
