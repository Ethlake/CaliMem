#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<'EOF'
Usage: scripts/slurm/shell_codex_apptainer.sh [plain|instruction|skill]

Open an interactive Apptainer shell with the SAME allowlisted /workspace and
narrow binds used by run_codex_agent_apptainer.sh, but do not launch Codex. Use
this to inspect the restricted agent view (what is visible, what is read-only,
what is writable) before or instead of a real run.
EOF
}

SCAFFOLD=${1:-plain}
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi
if [[ $# -gt 1 ]]; then
    usage
    exit 2
fi
# Any scaffold name is allowed as long as its protocol file exists (checked
# below once ROOT is known). Guard the charset to block spaces/path traversal.
if [[ ! "$SCAFFOLD" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Invalid scaffold name: '$SCAFFOLD'." >&2
    usage
    exit 2
fi

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$ROOT/scripts/slurm/apptainer_identity.sh"
source "$ROOT/scripts/slurm/code_snapshot.sh"
WORKSPACE_ROOT=$(cd "$ROOT/.." && pwd)
ARTIFACT_ROOT=${ARTIFACT_ROOT:-$WORKSPACE_ROOT/artifacts}
# Scratch root bound into the container (parent of the repo root on the cluster);
# override SCRATCH_ROOT for a different cluster layout.
SCRATCH_ROOT=${SCRATCH_ROOT:-$(cd "$ARTIFACT_ROOT/../.." && pwd)}
DATA_ROOT=${DATA_ROOT:-$ARTIFACT_ROOT/cache/curation-bench}
OUTPUT_ROOT=${OUTPUT_ROOT:-$ARTIFACT_ROOT/curation-bench/runs}
SIF=${SIF:-$DATA_ROOT/sif/curation-bench-codex-agent.sif}   # compute SIF + Codex CLI 0.155.1 (apptainer/codex-agent.def)
ROOT_VENV=${ROOT_VENV:-$DATA_ROOT/venvs/curation-bench}
TRAIN_VENV=${TRAIN_VENV:-$DATA_ROOT/venvs/curation-train}
EVAL_VENV=${EVAL_VENV:-$DATA_ROOT/venvs/VLMEvalKit}
AUTH_JSON=${CODEX_AUTH_JSON:-$HOME/.codex-cb/auth.json}   # bench-only API-key login (codex login --with-api-key under CODEX_HOME=~/.codex-cb)
CONFIG_TOML=${CODEX_CONFIG_TOML:-$HOME/.codex-cb/config.toml}
PROTOCOL_FILE=${PROTOCOL_FILE:-$ROOT/protocols/slurm-apptainer/$SCAFFOLD.md}
RUN_PROMPT=${BENCHMARK_PROMPT:?BENCHMARK_PROMPT must be set (export it before launching this shell)}
HF_HOME=${HF_HOME:-$SCRATCH_ROOT/hf_home}
DRY_RUN=${DRY_RUN:-0}

if [[ -z "${PROFILE:-}" ]]; then
    PROFILE=$(grep -E '^profile:' "$ROOT/$RUN_PROMPT" 2>/dev/null | head -1 | sed -E 's/^profile:[[:space:]]*//')
    PROFILE=${PROFILE:-slurm-full}
fi
PROFILE_FILE=${PROFILE_FILE:-$ROOT/profiles/$PROFILE.yaml}

if [[ ! -f "$SIF" ]]; then
    echo "missing SIF: $SIF" >&2
    exit 1
fi
if [[ ! -f "$PROTOCOL_FILE" ]]; then
    echo "missing scaffold protocol: $PROTOCOL_FILE" >&2
    echo "available scaffolds:" >&2
    ls -1 "$ROOT/protocols/slurm-apptainer/"*.md 2>/dev/null \
        | xargs -n1 basename 2>/dev/null | sed -E 's/\.md$//; s/^/  /' >&2
    exit 1
fi
if [[ ! -f "$ROOT/$RUN_PROMPT" ]]; then
    echo "missing suite prompt: $ROOT/$RUN_PROMPT" >&2
    exit 1
fi
if ! command -v jq >/dev/null 2>&1; then
    echo "missing required command: jq" >&2
    exit 1
fi
if ! command -v apptainer >/dev/null 2>&1; then
    echo "missing required command: apptainer" >&2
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
SUITE_STATE="$SUITE_DIR/suite_state.json"
if [[ ! -f "$SUITE_STATE" ]]; then
    echo "missing suite state: $SUITE_STATE" >&2
    exit 1
fi

# Derived/read-only layout: SUITE_DIR is the `shared` subtree; orchestration state
# lives at the run root one level up. Pick a representative target (the manifest's
# first iteration) — derived state has no persisted "active" target.
if [[ "$(basename "$SUITE_DIR")" == "shared" ]]; then
    RUN_ROOT=$(dirname "$SUITE_DIR")
else
    RUN_ROOT=$SUITE_DIR
fi
LAUNCH_ROOT=${LAUNCH_ROOT:-$RUN_ROOT/_launch}
# Frozen per-run code snapshot, mirroring the production agent launcher.
CODE_ROOT=$(slurm_code_root "$SUITE_DIR")
slurm_code_snapshot_ensure "$ROOT" "$CODE_ROOT"
first_target_json=$(jq -c '.targets[0]' "$SUITE_STATE")
ACTIVE_TARGET_TASK_ID=$(jq -r '.task_id' <<<"$first_target_json")
ACTIVE_TARGET_KEY=$(jq -r '.key' <<<"$first_target_json")
ACTIVE_TARGET_RUN_DIR=$(jq -r '.run_dir' <<<"$first_target_json")
if [[ -z "$ACTIVE_TARGET_TASK_ID" || "$ACTIVE_TARGET_TASK_ID" == "null" ]]; then
    echo "manifest target is missing task_id in $SUITE_STATE" >&2
    exit 1
fi
if [[ -z "$ACTIVE_TARGET_RUN_DIR" || "$ACTIVE_TARGET_RUN_DIR" == "null" ]]; then
    echo "manifest target is missing run_dir in $SUITE_STATE" >&2
    exit 1
fi
if [[ ! -d "$ACTIVE_TARGET_RUN_DIR" ]]; then
    echo "missing manifest target run directory: $ACTIVE_TARGET_RUN_DIR" >&2
    exit 1
fi

PLAY_HOME=${PLAY_HOME:-$RUN_ROOT/_agent/play-home}
AGENT_WS=${AGENT_WS:-$RUN_ROOT/_agent/workspace}
# Run-level staged protocol, exposed to the agent at the container root /PROTOCOL.md.
STAGED_PROTOCOL_FILE=${STAGED_PROTOCOL_FILE:-$RUN_ROOT/PROTOCOL.md}
EVAL_SRC=${EVAL_SRC:-$ROOT/vendor/VLMEvalKit}
# Curation input dataset, mounted read-only at /data/raw, matching the production
# agent launcher.
DATASET_DIR=${DATASET_DIR:-$(grep -E '^[[:space:]]+local_path:' "$ACTIVE_TARGET_RUN_DIR/task.resolved.yaml" 2>/dev/null | head -1 | sed -E 's/.*local_path:[[:space:]]*//')}
if [[ -z "$DATASET_DIR" || ! -d "$DATASET_DIR" ]]; then
    echo "could not resolve dataset dir from $ACTIVE_TARGET_RUN_DIR/task.resolved.yaml" >&2
    exit 1
fi
PLAY_NSS_DIR=${PLAY_NSS_DIR:-$RUN_ROOT/_agent/play-nss}
PLAY_TORCHINDUCTOR_CACHE_DIR=${PLAY_TORCHINDUCTOR_CACHE_DIR:-$RUN_ROOT/_agent/play-cache/torchinductor}
PLAY_TRITON_CACHE_DIR=${PLAY_TRITON_CACHE_DIR:-$RUN_ROOT/_agent/play-cache/triton}

slurm_apptainer_identity_prepare "$SUITE_DIR" "$PLAY_HOME" "$PLAY_NSS_DIR"
slurm_apptainer_cache_prepare "$PLAY_TORCHINDUCTOR_CACHE_DIR" "$PLAY_TRITON_CACHE_DIR"

if [[ "$DRY_RUN" != "1" ]]; then
    mkdir -p \
        "$PLAY_HOME/.codex" \
        "$AGENT_WS/output" \
        "$ARTIFACT_ROOT/cache/apptainer/cache" \
        "$ARTIFACT_ROOT/cache/apptainer/tmp" \
        "$LAUNCH_ROOT/_stage" \
        "$LAUNCH_ROOT/_slurm/logs" \
        "$(dirname "$STAGED_PROTOCOL_FILE")"

    if [[ ! -f "$AGENT_WS/curate.py" ]]; then
        if [[ ! -f "$CODE_ROOT/curation/curate.py" ]]; then
            echo "missing baseline curate.py: $CODE_ROOT/curation/curate.py" >&2
            exit 1
        fi
        cp "$CODE_ROOT/curation/curate.py" "$AGENT_WS/curate.py"
    fi
    if [[ "$SCAFFOLD" == "skill" ]]; then
        mkdir -p "$AGENT_WS/skills"
    fi

    cp "$CODE_ROOT/protocols/slurm-apptainer/$SCAFFOLD.md" "$STAGED_PROTOCOL_FILE"
fi

bind_args=()

add_ro_bind() {
    local src=$1
    local dst=${2:-$1}
    if [[ -e "$src" ]]; then
        bind_args+=(--bind "$src:$dst:ro")
    fi
}
add_rw_bind() {
    local src=$1
    local dst=${2:-$1}
    if [[ -e "$src" ]]; then
        bind_args+=(--bind "$src:$dst:rw")
    fi
}

bind_args+=(--bind "$AGENT_WS:/workspace:rw")
bind_args+=(--bind "$DATASET_DIR:/data/raw:ro")
bind_args+=(--bind "$STAGED_PROTOCOL_FILE:/PROTOCOL.md:ro")
# Code surface from the frozen snapshot, mirroring run_codex_agent_apptainer.sh.
add_ro_bind "$CODE_ROOT/src" /code/benchmark
add_ro_bind "$CODE_ROOT/vendor/curation-train" /code/train
add_ro_bind "$CODE_ROOT/vendor/VLMEvalKit" /code/eval
add_ro_bind "$CODE_ROOT/scripts" /code/scripts
if [[ "$SCAFFOLD" == "skill" ]]; then
    add_ro_bind "$CODE_ROOT/skills" /workspace/skills
fi

add_ro_bind "$CODE_ROOT/src" "$ROOT/src"
add_ro_bind "$CODE_ROOT/vendor/curation-train" "$ROOT/vendor/curation-train"
add_ro_bind "$CODE_ROOT/vendor/VLMEvalKit" "$ROOT/vendor/VLMEvalKit"

add_ro_bind "$ROOT_VENV"
add_ro_bind "$TRAIN_VENV"
add_ro_bind "$EVAL_VENV"

# Selected profile YAML: the CLI re-loads it on every suite reload to resolve the
# task. Read-only and only the selected profile (other profiles stay hidden).
if [[ -f "$PROFILE_FILE" ]]; then
    profile_base=$(basename "$PROFILE_FILE")
    profile_src="$CODE_ROOT/profiles/$profile_base"
    [[ -f "$profile_src" ]] || profile_src=$(readlink -f "$PROFILE_FILE")
    bind_args+=(--bind "$profile_src:$ROOT/profiles/$profile_base:ro")
fi

# Suite subtree read-only (derived state): mirrors the production agent launcher.
add_ro_bind "$SUITE_DIR"
# Frozen code snapshot (ro, identity): the stage wrappers read $CODE_ROOT from
# inside the container before srun, so `_code` must be visible at its identity path.
add_ro_bind "$CODE_ROOT"
# Compute-launch scaffolding (rw) + judge model(s) (ro), as in the agent launcher.
add_rw_bind "$LAUNCH_ROOT"
add_ro_bind "$DATA_ROOT/models"

add_rw_bind "$HF_HOME"
add_rw_bind "$ARTIFACT_ROOT/cache/apptainer"
add_ro_bind "$SIF"

EVAL_DATA_DIR=""
if [[ -f "$PROFILE_FILE" ]]; then
    EVAL_DATA_DIR=$(grep -E '^eval_data_dir:' "$PROFILE_FILE" | head -1 | sed -E 's/^eval_data_dir:[[:space:]]*//')
    while IFS= read -r profile_path; do
        [[ -n "$profile_path" ]] || continue
        [[ "$profile_path" == "$EVAL_DATA_DIR" ]] && continue
        if [[ "$profile_path" == */snapshots/* ]]; then
            profile_path=${profile_path%%/snapshots/*}
        fi
        add_ro_bind "$profile_path"
    done < <(grep -oE ':[[:space:]]*/[^[:space:]"]+' "$PROFILE_FILE" | sed -E 's/^:[[:space:]]*//' | sort -u)
    [[ -n "$EVAL_DATA_DIR" ]] && add_rw_bind "$EVAL_DATA_DIR"
fi

if [[ -f "$AUTH_JSON" ]]; then
    add_ro_bind "$AUTH_JSON" /home/agent/.codex/auth.json
fi
if [[ -f "$CONFIG_TOML" ]]; then
    add_ro_bind "$CONFIG_TOML" /home/agent/.codex/config.toml
fi

add_ro_bind /usr/bin/srun /usr/local/bin/srun
add_ro_bind /usr/bin/squeue /usr/local/bin/squeue
add_ro_bind /usr/bin/sacct /usr/local/bin/sacct
add_ro_bind /usr/bin/scontrol /usr/local/bin/scontrol
add_ro_bind /usr/bin/scancel /usr/local/bin/scancel
add_ro_bind /usr/lib64/slurm /usr/lib64/slurm
add_ro_bind /usr/lib64/libmunge.so.2 /usr/lib64/libmunge.so.2
add_ro_bind /usr/lib64/libslurm.so.44 /usr/lib64/libslurm.so.44
add_ro_bind /usr/lib64/liblz4.so.1 /usr/lib64/liblz4.so.1
add_ro_bind /etc/slurm /etc/slurm
add_ro_bind /run/munge /run/munge
bind_args+=(--bind "$BENCH_APPTAINER_PASSWD_BIND")
bind_args+=(--bind "$BENCH_APPTAINER_GROUP_BIND")

export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$ARTIFACT_ROOT/cache/apptainer/cache}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-$ARTIFACT_ROOT/cache/apptainer/tmp}
export APPTAINERENV_BENCH_REPO=/workspace
export APPTAINERENV_BENCH_REPO_SCRIPT_ROOT=/code
export APPTAINERENV_BENCH_REPO_COMPUTE="$ROOT"
# Runtime isolation preflight inputs; run /code/scripts/slurm/assert_code_isolation.sh
# inside the shell to verify the snapshot is what is mounted.
export APPTAINERENV_CODE_SNAPSHOT_ID="$CODE_SNAPSHOT_ID"
export APPTAINERENV_CODE_IDENTITY_ROOT="$ROOT"
export APPTAINERENV_CODE_ISOLATION_DIRS="$CODE_ISOLATION_DIRS_AGENT"
export APPTAINERENV_BENCH_WORKSPACE=/workspace
export APPTAINERENV_BENCHMARK_EVAL_SRC="$EVAL_SRC"
export APPTAINERENV_ARTIFACT_ROOT="$ARTIFACT_ROOT"
export APPTAINERENV_DATA_ROOT="$DATA_ROOT"
export APPTAINERENV_OUTPUT_ROOT="$OUTPUT_ROOT"
export APPTAINERENV_SUITE_DIR="$SUITE_DIR"
export APPTAINERENV_BENCHMARK_SUITE_DIR="$SUITE_DIR"
export APPTAINERENV_BENCHMARK_OUTPUT_ROOT="$OUTPUT_ROOT"
export APPTAINERENV_BENCHMARK_DERIVED_STATE=${BENCHMARK_DERIVED_STATE:-1}
export APPTAINERENV_BENCHMARK_READONLY_SUITE=1
export APPTAINERENV_BENCHMARK_CURRENT_TASK="$ACTIVE_TARGET_TASK_ID"
export APPTAINERENV_BENCHMARK_ACTIVE_TARGET_KEY="$ACTIVE_TARGET_KEY"
export APPTAINERENV_BENCHMARK_ACTIVE_TARGET_RUN_DIR="$ACTIVE_TARGET_RUN_DIR"
export APPTAINERENV_UV_CACHE_DIR="$DATA_ROOT/uv-cache"
export APPTAINERENV_BENCHMARK_ROOT_VENV="$ROOT_VENV"
export APPTAINERENV_BENCHMARK_TRAIN_VENV="$TRAIN_VENV"
export APPTAINERENV_BENCHMARK_EVAL_VENV="$EVAL_VENV"
export APPTAINERENV_HF_HOME="$HF_HOME"
export APPTAINERENV_TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-$HF_HOME/transformers}
export APPTAINERENV_HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$HF_HOME/datasets}
export APPTAINERENV_OPENAI_API_KEY=${OPENAI_API_KEY:-}
export APPTAINERENV_OPENAI_API_BASE=${OPENAI_API_BASE:-}
export APPTAINERENV_SLURM_JOB_ID=${SLURM_JOB_ID:-}
export APPTAINERENV_SLURM_CONF=${SLURM_CONF:-/etc/slurm/slurm.conf}
export APPTAINERENV_LD_LIBRARY_PATH="/usr/lib64/slurm:/usr/lib64"
export APPTAINERENV_CODEX_HOME=/home/agent/.codex

# --contain suppresses Apptainer's default scratch auto-mount so only the explicit
# binds are visible — matching run_codex_agent_apptainer.sh exactly.
cmd=(
    apptainer shell --nv --cleanenv --contain --home "$BENCH_APPTAINER_HOME_BIND"
    "${bind_args[@]}"
    "$SIF"
)

printf 'Scaffold: %s\n' "$SCAFFOLD"
printf 'Prompt: %s\n' "$RUN_PROMPT"
printf 'Profile: %s (%s)\n' "$PROFILE" "$PROFILE_FILE"
printf 'Suite: %s\n' "$SUITE_DIR"
printf 'Active task: %s\n' "$ACTIVE_TARGET_TASK_ID"
printf 'Active target: %s\n' "$ACTIVE_TARGET_KEY"
printf 'Active run: %s\n' "$ACTIVE_TARGET_RUN_DIR"
printf 'Protocol source: %s\n' "$PROTOCOL_FILE"
printf 'Staged protocol: %s\n' "$STAGED_PROTOCOL_FILE"
printf 'Agent workspace: %s\n' "$AGENT_WS"
printf 'Dataset (/data/raw): %s\n' "$DATASET_DIR"
printf 'Eval source (ro): %s\n' "$EVAL_SRC"
printf 'Play home: %s\n' "$PLAY_HOME"
printf 'Inside shell: cd /workspace\n'
printf 'Binds:\n'
for ((i = 1; i < ${#bind_args[@]}; i += 2)); do
    printf '  %s\n' "${bind_args[i]}"
done
printf 'Command:'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "$DRY_RUN" == "1" ]]; then
    exit 0
fi

"${cmd[@]}"
