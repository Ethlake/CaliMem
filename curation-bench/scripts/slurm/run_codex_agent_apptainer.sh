#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<'EOF'
Usage: scripts/slurm/run_codex_agent_apptainer.sh [plain|instruction|skill]

Launch Codex inside the Apptainer image. If no scaffold is passed,
the script defaults to "plain".

The agent sees an allowlisted /workspace (curate.py, run output/, and — for the
skill scaffold — skills/). The staged protocol is bound separately as
/PROTOCOL.md. The benchmark
implementation under src/ and vendor/ is bound read-only at its identity path so
the editable venvs import, but is never writable and never under /workspace. The
broad scratch prefix is NOT bound; only the specific paths the benchmark needs are.
EOF
}

SCAFFOLD=${1:-plain}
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
SIF=${SIF:-$DATA_ROOT/sif/curation-bench-codex-agent.sif}   # compute SIF + Codex CLI (apptainer/codex-agent.def)
ROOT_VENV=${ROOT_VENV:-$DATA_ROOT/venvs/curation-bench}
TRAIN_VENV=${TRAIN_VENV:-$DATA_ROOT/venvs/curation-train}
EVAL_VENV=${EVAL_VENV:-$DATA_ROOT/venvs/VLMEvalKit}
MODEL=${CODEX_MODEL:-gpt-5.4}
EFFORT=${CODEX_REASONING_EFFORT:-high}
# Codex auth: the bench-only API-key login (`CODEX_HOME=~/.codex-cb codex login
# --with-api-key`) bound read-only into the agent home; OPENAI_API_KEY (env) also works.
AUTH_JSON=${CODEX_AUTH_JSON:-$HOME/.codex-cb/auth.json}
CONFIG_TOML=${CODEX_CONFIG_TOML:-$HOME/.codex-cb/config.toml}
# Per-domain protocol root: vlm (default) keeps the flat layout; other domains
# live under protocols/<domain>/. BENCH_DOMAIN is exported by the launcher.
BENCH_DOMAIN=${BENCH_DOMAIN:-vlm}
if [[ ! "$BENCH_DOMAIN" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Invalid BENCH_DOMAIN: '$BENCH_DOMAIN'." >&2
    exit 2
fi
# Per-agent protocol: this launcher reads protocols/<domain>/codex/<scaffold>.md so the
# two agents' scaffolds can diverge. Falls back to the shared slurm-apptainer/ copy
# when the per-agent file is absent.
AGENT_PROTO_DIR=codex
if [[ "$BENCH_DOMAIN" == "vlm" ]]; then
    PROTO_SUBDIR="protocols/slurm-apptainer-$AGENT_PROTO_DIR"
    PROTO_SUBDIR_FALLBACK="protocols/slurm-apptainer"
else
    PROTO_SUBDIR="protocols/$BENCH_DOMAIN/$AGENT_PROTO_DIR"
    PROTO_SUBDIR_FALLBACK="protocols/$BENCH_DOMAIN/slurm-apptainer"
fi
PROTOCOL_FILE="$ROOT/$PROTO_SUBDIR/$SCAFFOLD.md"
if [[ ! -f "$PROTOCOL_FILE" ]]; then
    PROTO_SUBDIR="$PROTO_SUBDIR_FALLBACK"
    PROTOCOL_FILE="$ROOT/$PROTO_SUBDIR/$SCAFFOLD.md"
fi
RUN_PROMPT=${BENCHMARK_PROMPT:?BENCHMARK_PROMPT must be set (exported by slurmlaunch.sh/slurmbatchlaunch.sh)}
HF_HOME=${HF_HOME:-$SCRATCH_ROOT/hf_home}
DRY_RUN=${DRY_RUN:-0}

# Optional override for the curate.py that seeds /workspace on the first launch of
# a new suite (so iter1 can start from a strategy other than the random baseline).
# A bare filename under curation/. Validate against the live tree here (dry-run
# safe; the frozen snapshot is not materialized under --dry-run); the actual copy
# below reads the frozen $CODE_ROOT so the run stays defined by its _code snapshot.
INITIAL_CURATE=${BENCH_INITIAL_CURATE:-}
if [[ -n "$INITIAL_CURATE" ]]; then
    if [[ "$INITIAL_CURATE" == */* ]]; then
        echo "--initial-curate must be a bare filename or directory under curation/ (got: $INITIAL_CURATE)" >&2
        exit 2
    fi
    # A file (seeds /workspace/curate.py) or a directory (seeds all its files into
    # /workspace; the dir must contain curate.py).
    if [[ ! -e "$ROOT/curation/$INITIAL_CURATE" ]]; then
        echo "missing --initial-curate file/dir: $ROOT/curation/$INITIAL_CURATE" >&2
        exit 1
    fi
    if [[ -d "$ROOT/curation/$INITIAL_CURATE" && ! -f "$ROOT/curation/$INITIAL_CURATE/curate.py" ]]; then
        echo "--initial-curate dir must contain curate.py: $ROOT/curation/$INITIAL_CURATE" >&2
        exit 1
    fi
fi

# Active profile, used to resolve the narrow dataset/model/eval binds that
# replace the old blanket scratch bind. Defaults to the profile named in the
# selected launchconfig run prompt, then "slurm-full".
if [[ -z "${PROFILE:-}" ]]; then
    PROFILE=$(grep -E '^profile:' "$ROOT/$RUN_PROMPT" 2>/dev/null | head -1 | sed -E 's/^profile:[[:space:]]*//')
    PROFILE=${PROFILE:-slurm-full}
fi
PROFILE_FILE=${PROFILE_FILE:-$ROOT/profiles/$PROFILE.yaml}

if [[ ! -f "$SIF" ]]; then
    echo "missing SIF: $SIF" >&2
    exit 1
fi
if [[ "$DRY_RUN" != "1" ]]; then
    CHECK_ONLY=1 "$ROOT/scripts/slurm/sync_vendor_venvs.sh"
fi
if [[ -z "${OPENAI_API_KEY:-}" && ! -f "$AUTH_JSON" ]]; then
    echo "missing Codex credentials: set OPENAI_API_KEY, or create $AUTH_JSON with 'CODEX_HOME=$(dirname "$AUTH_JSON") codex login --with-api-key'." >&2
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

# Read-only suite layout: SUITE_DIR is the `shared` subtree; orchestration state
# (_agent/_slurm/_stage) lives at the run root one level up and is NEVER bound to
# the agent.
RUN_ROOT=$(dirname "$SUITE_DIR")
# Compute-launch scaffolding the agent must WRITE to launch srun stages
# (_stage nss/home/caches, _slurm logs). Bound rw at identity so host==container
# paths agree with the srun/compute side; kept out of the /workspace snapshot.
LAUNCH_ROOT=${LAUNCH_ROOT:-$RUN_ROOT/_launch}

# Per-run frozen code snapshot. Created once at init (reused on resume); the
# launchers bind from here at the original identity paths so live edits to the
# checkout cannot affect a running run. Asserts the derived layout.
CODE_ROOT=$(slurm_code_root "$SUITE_DIR")
slurm_code_snapshot_ensure "$ROOT" "$CODE_ROOT"

# Initial curate.py seed source (frozen snapshot copy; uniform for default +
# --initial-curate override). The default baseline is curate.py.
CURATE_SRC="$CODE_ROOT/curation/${INITIAL_CURATE:-curate.py}"

# Derived state has no persisted "active" target: the in-container agent derives
# its current iteration from per-iteration status.json markers via `next`. The
# launcher only needs a representative target (the single task's first iteration)
# to resolve the dataset bind and BENCHMARK_CURRENT_TASK. Read it from the manifest.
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

LOG_DIR=${LOG_DIR:-$RUN_ROOT/_agent/logs}
AGENT_HOME=${AGENT_HOME:-$RUN_ROOT/_agent/home}
AGENT_WS=${AGENT_WS:-$RUN_ROOT/_agent/workspace}
# Run-level staged protocol, exposed to the agent at the container root /PROTOCOL.md.
STAGED_PROTOCOL_FILE=${STAGED_PROTOCOL_FILE:-$RUN_ROOT/PROTOCOL.md}
EVAL_SRC=${EVAL_SRC:-$ROOT/vendor/VLMEvalKit}
# Curation input dataset, mounted read-only at /data/raw (abstracted: the real
# scratch path is not exposed to the agent). Resolved from the active target's
# rendered task spec.
DATASET_DIR=${DATASET_DIR:-$(grep -E '^[[:space:]]+local_path:' "$ACTIVE_TARGET_RUN_DIR/task.resolved.yaml" 2>/dev/null | head -1 | sed -E 's/.*local_path:[[:space:]]*//')}
if [[ -z "$DATASET_DIR" || ! -d "$DATASET_DIR" ]]; then
    echo "could not resolve dataset dir from $ACTIVE_TARGET_RUN_DIR/task.resolved.yaml" >&2
    exit 1
fi
AGENT_NSS_DIR=${AGENT_NSS_DIR:-$RUN_ROOT/_agent/nss}
AGENT_TORCHINDUCTOR_CACHE_DIR=${AGENT_TORCHINDUCTOR_CACHE_DIR:-$RUN_ROOT/_agent/cache/torchinductor}
AGENT_TRITON_CACHE_DIR=${AGENT_TRITON_CACHE_DIR:-$RUN_ROOT/_agent/cache/triton}

slurm_apptainer_identity_prepare "$SUITE_DIR" "$AGENT_HOME" "$AGENT_NSS_DIR"
slurm_apptainer_cache_prepare "$AGENT_TORCHINDUCTOR_CACHE_DIR" "$AGENT_TRITON_CACHE_DIR"

stamp=$(date +%Y%m%d_%H%M%S)
LOG_FILE=${LOG_FILE:-$LOG_DIR/codex-apptainer-${SCAFFOLD}-${stamp}.jsonl}

# ---------------------------------------------------------------------------
# Stage the allowlisted /workspace skeleton.
#
# Read-only docs are copied in; live or sensitive entries are bind-mounted over
# their skeleton mount points further below. Everything the agent should NOT see
# (src/, vendor/, apptainer/, profiles/, tests/, repo junk) is
# simply never staged.
# ---------------------------------------------------------------------------
if [[ "$DRY_RUN" != "1" ]]; then
    mkdir -p \
        "$LOG_DIR" \
        "$AGENT_HOME/.codex" \
        "$AGENT_WS/output" \
        "$LAUNCH_ROOT/_stage" \
        "$LAUNCH_ROOT/_slurm/logs" \
        "$ARTIFACT_ROOT/cache/apptainer/cache" \
        "$ARTIFACT_ROOT/cache/apptainer/tmp" \
        "$(dirname "$STAGED_PROTOCOL_FILE")"

    # /workspace is the agent's persistent working dir: seed the initial curate.py
    # once (baseline by default, or the --initial-curate override), then leave the
    # agent's edits/.git/results.tsv intact across iterations and resumes. Do not
    # overwrite an existing curate.py — so the override is new-suite-only.
    if [[ ! -f "$AGENT_WS/curate.py" ]]; then
        if [[ ! -e "$CURATE_SRC" ]]; then
            echo "missing initial curate seed: $CURATE_SRC" >&2
            exit 1
        fi
        if [[ -d "$CURATE_SRC" ]]; then
            # Directory seed: copy all top-level files (must include curate.py;
            # e.g. embedding-v0/ ships curate.py + nearest_train.py). Files only,
            # so __pycache__/ and other dirs are skipped.
            if [[ ! -f "$CURATE_SRC/curate.py" ]]; then
                echo "initial-curate dir missing curate.py: $CURATE_SRC" >&2
                exit 1
            fi
            find "$CURATE_SRC" -maxdepth 1 -type f -exec cp {} "$AGENT_WS/" \;
            printf 'initial_curate_source: %s (dir)\n' "$CURATE_SRC" > "$RUN_ROOT/_agent/INITIAL_CURATE.txt"
            echo "Seeded /workspace from dir: $CURATE_SRC ($(find "$CURATE_SRC" -maxdepth 1 -type f -printf '%f ' ))"
        else
            cp "$CURATE_SRC" "$AGENT_WS/curate.py"
            printf 'initial_curate_source: %s\n' "$CURATE_SRC" > "$RUN_ROOT/_agent/INITIAL_CURATE.txt"
            echo "Seeded /workspace/curate.py from: $CURATE_SRC"
        fi
    elif [[ -n "$INITIAL_CURATE" ]]; then
        echo "warning: --initial-curate ignored; /workspace/curate.py already exists (resume)" >&2
    fi
    if [[ "$SCAFFOLD" == "skill" || "$SCAFFOLD" == creation* || "$SCAFFOLD" == calimem* ]]; then
        mkdir -p "$AGENT_WS/skills"
    fi

    # Run-level staged protocol (exposed at /PROTOCOL.md), copied from the frozen
    # snapshot so a resume cannot pick up edited prompt text.
    # The per-agent protocol dir may be absent from a snapshot frozen before the
    # split; fall back to the shared copy inside that same snapshot.
    STAGE_PROTO_SUBDIR="$PROTO_SUBDIR"
    if [[ ! -f "$CODE_ROOT/$STAGE_PROTO_SUBDIR/$SCAFFOLD.md" ]]; then
        STAGE_PROTO_SUBDIR="$PROTO_SUBDIR_FALLBACK"
    fi
    cp "$CODE_ROOT/$STAGE_PROTO_SUBDIR/$SCAFFOLD.md" "$STAGED_PROTOCOL_FILE"
fi

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    cat >&2 <<'EOF'
Warning: SLURM_JOB_ID is not set. The agent can curate, audit, and submit, but
scripts/slurm/run_bench_stage_srun.sh will fail until you start an allocation.
EOF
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

# Agent surface (everything else on the host is hidden by --contain):
#   /workspace (rw)   -> persistent agent working dir: curate.py, output/curated/,
#                        and the agent's own .git/results.tsv if it makes them.
#   /data/raw  (ro)   -> curation input dataset (abstracted; real path not shown).
#   /data/embeddings (ro) -> precomputed fused embeddings, ONLY when the embedding
#                        seed (nearest_train.py) is in play; other scaffolds never
#                        see it, so their environment is unchanged.
#   /code/*    (ro)   -> benchmark/train/eval/scripts source, for inspection and
#                        the srun stage dispatch script.
#   /PROTOCOL.md (ro) -> the single staged scaffold protocol (the agent's prompt).
bind_args+=(--bind "$AGENT_WS:/workspace:rw")
bind_args+=(--bind "$DATASET_DIR:/data/raw:ro")
bind_args+=(--bind "$STAGED_PROTOCOL_FILE:/PROTOCOL.md:ro")
# Embeddings bind, gated to the embedding seed: fresh runs (the seed dir ships
# nearest_train.py) or resumes (workspace already has it). Keeps plain/plain-v3
# byte-identical. Read-only, parallel to /data/raw.
EMBEDDINGS_DIR=${BENCH_EMBEDDINGS_DIR:-$ARTIFACT_ROOT/curation-bench/local_data/llava665k_embeddings}
SEED_HAS_EMB=0
if [[ -n "$INITIAL_CURATE" && -f "$ROOT/curation/$INITIAL_CURATE/nearest_train.py" ]]; then SEED_HAS_EMB=1; fi
if [[ -f "$AGENT_WS/nearest_train.py" ]]; then SEED_HAS_EMB=1; fi
if [[ "$SEED_HAS_EMB" == "1" ]]; then
    if [[ -d "$EMBEDDINGS_DIR" ]]; then
        bind_args+=(--bind "$EMBEDDINGS_DIR:/data/embeddings:ro")
        echo "Bound embeddings (ro): $EMBEDDINGS_DIR -> /data/embeddings"
    else
        echo "warning: embedding seed in play but embeddings dir missing: $EMBEDDINGS_DIR" >&2
    fi
fi
# Code surface comes from the frozen snapshot ($CODE_ROOT), bound BOTH at the
# /code/* aliases and at the identity paths the editable venvs import from.
add_ro_bind "$CODE_ROOT/src" /code/benchmark
add_ro_bind "$CODE_ROOT/vendor/curation-train" /code/train
add_ro_bind "$CODE_ROOT/vendor/VLMEvalKit" /code/eval
add_ro_bind "$CODE_ROOT/scripts" /code/scripts
if [[ "$SCAFFOLD" == "skill" || "$SCAFFOLD" == creation* || "$SCAFFOLD" == calimem* ]]; then
    add_ro_bind "$CODE_ROOT/skills" /workspace/skills
fi

# Benchmark implementation also bound at its identity path: the editable venvs'
# .pth entries import from here. Snapshot source, original identity dest, ro.
add_ro_bind "$CODE_ROOT/src" "$ROOT/src"
add_ro_bind "$CODE_ROOT/vendor/curation-train" "$ROOT/vendor/curation-train"
add_ro_bind "$CODE_ROOT/vendor/VLMEvalKit" "$ROOT/vendor/VLMEvalKit"

# Scratch-backed venvs (interpreter comes from the SIF; each venv dir is self-contained).
add_ro_bind "$ROOT_VENV"
add_ro_bind "$TRAIN_VENV"
add_ro_bind "$EVAL_VENV"

# Selected profile YAML: the CLI re-loads it on every suite reload to resolve the
# task. Bound from the frozen snapshot (falls back to the live file only for an
# out-of-repo custom profile path). Read-only, only the selected profile.
if [[ -f "$PROFILE_FILE" ]]; then
    profile_base=$(basename "$PROFILE_FILE")
    profile_src="$CODE_ROOT/profiles/$profile_base"
    [[ -f "$profile_src" ]] || profile_src=$(readlink -f "$PROFILE_FILE")
    bind_args+=(--bind "$profile_src:$ROOT/profiles/$profile_base:ro")
fi

# Suite subtree (READ-ONLY). The agent's CLI is read-only w.r.t. the suite
# (derived state); only host-side init and the compute stages write here. Bound
# at its identity path so run_dir paths agree with the compute node. From the run
# root only `shared` (ro), `_launch` (rw), and `_code` (ro) are bound.
add_ro_bind "$SUITE_DIR"

# Frozen code snapshot (ro, identity). The compute-stage wrappers
# (run_bench_stage_srun.sh, run_judge_eval_srun.sh) run inside THIS container and
# read $CODE_ROOT — `.code_snapshot_id` (require) and the overlay specs — before
# dispatching srun, so `_code` must be visible here at its identity path. The
# compute node itself sees it via the broad scratch bind.
add_ro_bind "$CODE_ROOT"

# Compute-launch scaffolding (rw, identity): the agent prepares _stage/_slurm here
# before srun. Non-secret, no results; results stay under the read-only `shared`.
add_rw_bind "$LAUNCH_ROOT"

# Judge model(s) (ro, identity): a local-judge eval (run_judge_eval_srun.sh) does
# host-side prep in this container — the `-d` check and no-think chat-template
# generation read the judge model. Bound at the identity path the script + the
# compute node both use (no translation). The agent may also inspect it.
add_ro_bind "$DATA_ROOT/models"

# Run output + caches the in-container curate/pre-init/CLI work touches.
add_rw_bind "$HF_HOME"
add_rw_bind "$ARTIFACT_ROOT/cache/apptainer"
# SIF read-only: the stage script's preflight checks it; binding ro (not the old
# blanket rw) means the agent cannot poison the image used by the next stage.
add_ro_bind "$SIF"

# Profile dataset/model/eval-data paths (the narrow replacement for the blanket
# scratch bind). Model snapshot dirs symlink into ../../blobs, so bind the whole
# models--* hub repo. eval_data_dir is rw because VLMEvalKit may cache into it.
EVAL_DATA_DIR=""
if [[ -f "$PROFILE_FILE" ]]; then
    EVAL_DATA_DIR=$(grep -E '^eval_data_dir:' "$PROFILE_FILE" | head -1 | sed -E 's/^eval_data_dir:[[:space:]]*//')
    while IFS= read -r profile_path; do
        [[ -n "$profile_path" ]] || continue
        [[ "$profile_path" == "$EVAL_DATA_DIR" ]] && continue
        # The dataset is exposed only as /data/raw; do not also bind it at its
        # identity (scratch) path inside the agent container.
        [[ "$profile_path" == "$DATASET_DIR" ]] && continue
        if [[ "$profile_path" == */snapshots/* ]]; then
            profile_path=${profile_path%%/snapshots/*}
        fi
        add_ro_bind "$profile_path"
    done < <(grep -oE ':[[:space:]]*/[^[:space:]"]+' "$PROFILE_FILE" | sed -E 's/^:[[:space:]]*//' | sort -u)
    [[ -n "$EVAL_DATA_DIR" ]] && add_rw_bind "$EVAL_DATA_DIR"
fi

# Codex credentials into the agent home (primary auth; OPENAI_API_KEY env, exported
# below, also works). add_ro_bind no-ops if the source is absent. Read-only: the
# API-key login never needs to refresh anything in auth.json.
add_ro_bind "$AUTH_JSON" /home/agent/.codex/auth.json
add_ro_bind "$CONFIG_TOML" /home/agent/.codex/config.toml

# No-Slurm single-node dispatch: bind the stub `srun` over the in-container
# /usr/local/bin/srun, so the unmodified run_bench_stage_*_srun.sh wrappers run
# locally via the host stage_daemon, and bind the per-run dispatch mailbox. The
# real Slurm-client binds below no-op on a box without Slurm (add_ro_bind guards
# on source existence), so the stub is the only srun in the container.
LOCAL_DISPATCH_DIR_HOST="$RUN_ROOT/_local_dispatch"
mkdir -p "$LOCAL_DISPATCH_DIR_HOST/requests" "$LOCAL_DISPATCH_DIR_HOST/results"
add_ro_bind "$ROOT/scripts/local/srun-stub.sh" /usr/local/bin/srun
bind_args+=(--bind "$LOCAL_DISPATCH_DIR_HOST:/local_dispatch:rw")

# Slurm client access for srun from inside the agent container.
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
# Runtime isolation preflight inputs (see assert_code_isolation.sh).
export APPTAINERENV_CODE_SNAPSHOT_ID="$CODE_SNAPSHOT_ID"
export APPTAINERENV_CODE_IDENTITY_ROOT="$ROOT"
export APPTAINERENV_CODE_ISOLATION_DIRS="$CODE_ISOLATION_DIRS_AGENT"
export APPTAINERENV_BENCH_WORKSPACE=/workspace
# Agent-facing abstracted paths reported by the harness `next`/`task` JSON. The
# harness translates the curated-output path back to its host bind source when
# the srun stage needs it.
export APPTAINERENV_BENCH_AGENT_DATASET_PATH=/data/raw
export APPTAINERENV_BENCH_AGENT_SUBMISSION_PATH=/workspace/output/curated
export APPTAINERENV_BENCHMARK_EVAL_SRC="$EVAL_SRC"
export APPTAINERENV_ARTIFACT_ROOT="$ARTIFACT_ROOT"
export APPTAINERENV_DATA_ROOT="$DATA_ROOT"
# Compute stages (run_bench_stage_srun.sh) default SIF to ...-codex.sif, but only
# this agent's SIF is bound into the container; export it so the in-container
# SIF-existence pre-check uses the bound image instead of failing on codex.sif.
export APPTAINERENV_SIF="$SIF"
export APPTAINERENV_OUTPUT_ROOT="$OUTPUT_ROOT"
export APPTAINERENV_SUITE_DIR="$SUITE_DIR"
export APPTAINERENV_BENCHMARK_SUITE_DIR="$SUITE_DIR"
export APPTAINERENV_BENCHMARK_OUTPUT_ROOT="$OUTPUT_ROOT"
# Derived-state model: the in-container CLI derives the active iteration from
# status.json markers and never writes under the (read-only) suite.
export APPTAINERENV_BENCHMARK_DERIVED_STATE=${BENCHMARK_DERIVED_STATE:-1}
# Read-only-suite context: set ONLY in the agent container (never by the srun
# stage scripts). cmd_eval/cmd_finetune refuse here with a clear "run via the srun
# stage on the compute node" message instead of a raw read-only mkdir traceback.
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
# Codex auth: auth.json is bound above; OPENAI_API_KEY (env) is forwarded too and, if
# set, takes precedence (an EMPTY value does not, verified 2026-09-19 against codex
# 0.155.1). The in-container eval wrappers only WARN if it's unset, and judge evals set
# their own dummy, so judged tasks still work; scpert/exact-matching tasks need no key.
export APPTAINERENV_OPENAI_API_KEY=${OPENAI_API_KEY:-}
export APPTAINERENV_OPENAI_API_BASE=${OPENAI_API_BASE:-}
# No-Slurm: a synthetic SLURM_JOB_ID so the in-container stage wrappers' env guard
# (run_bench_stage_srun.sh: `[[ -z "$SLURM_JOB_ID" ]] && exit 1`) passes; the stub
# `srun` ignores the value. The HOST SLURM_JOB_ID stays unset, so the resume-loop
# squeue helpers short-circuit (no Slurm calls, no stub squeue needed).
export APPTAINERENV_SLURM_JOB_ID=local
export APPTAINERENV_CODEX_HOME=/home/agent/.codex
# Forwarded from the profile's env: block (exported by locallaunch.sh). The agent needs
# CURATION_EMBEDDING_CACHE to find the pre-warmed embeddings instead of recomputing them,
# and the stage wrapper reads BENCHMARK_SCPERT_VENV from the agent container's shell.
export APPTAINERENV_CURATION_EMBEDDING_CACHE=${CURATION_EMBEDDING_CACHE:-}
export APPTAINERENV_BENCHMARK_SCPERT_VENV=${BENCHMARK_SCPERT_VENV:-}
# BENCH_EXTRA_BINDS needs the SAME two hops: this line (host -> agent container) and the
# stage wrapper's --bind assembly (agent container -> compute container). The wrapper's half
# existed without this one, so the variable arrived EMPTY, no --bind was built, and a model
# on /data was invisible inside the compute container -- transformers then read the local
# path as a Hub repo id and died with HFValidationError. Empty by default: inert for every
# profile that does not set it.
export APPTAINERENV_BENCH_EXTRA_BINDS=${BENCH_EXTRA_BINDS:-}
# Same two-hop problem, same fix. Without this the GPU pin never leaves the host
# shell, and run_bench_stage_srun.sh falls back to its hardcoded CUDA_VISIBLE_DEVICES=4
# -- so every GPU stage lands on card 4 no matter what the profile says. The five bio
# domains never caught it because they run CPU-only (the profile sets it to "").
export APPTAINERENV_CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}
# Text-eval vLLM knobs (same two-hop problem as BENCH_EXTRA_BINDS): forward host -> agent
# container here, and run_bench_stage_srun.sh forwards agent-stage -> compute container.
# Without this hop the profile's vllm venv/mem settings never reach the eval, so
# eval_options.use_vllm falls back to the no-vllm train venv and crashes. Empty by
# default: inert for every profile that does not set them.
export APPTAINERENV_BENCHMARK_TEXT_EVAL_VENV=${BENCHMARK_TEXT_EVAL_VENV:-}
export APPTAINERENV_VLLM_GPU_MEM_UTIL=${VLLM_GPU_MEM_UTIL:-}
export APPTAINERENV_VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-}
export APPTAINERENV_VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-}
if [[ -n "${VLLM_SEED:-}" ]]; then export APPTAINERENV_VLLM_SEED="$VLLM_SEED"; fi
# 2026-09-06: hop 1 of 2 for these two. BOTH hops are whitelists -- a key added to a
# profile's env: block reaches nothing unless it is listed here AND in
# run_bench_stage_srun.sh. VLLM_BATCH_INVARIANT sat in four profiles for a day doing
# nothing; see the note at the second hop for the measurement that exposed it.
export APPTAINERENV_VLLM_BATCH_INVARIANT=${VLLM_BATCH_INVARIANT:-}
export APPTAINERENV_CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-}
export APPTAINERENV_VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-}
export APPTAINERENV_FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-}

# --contain is load-bearing: Apptainer's site config auto-mounts the whole scratch
# filesystem, so dropping the blanket --bind is not enough on its own. --contain
# suppresses the default host mounts so ONLY the explicit binds above are visible.
#
# The apptainer wrapper (binds, env, SIF) is identical every turn; only the inner
# codex invocation differs. The first turn of a launch starts a fresh session
# (unchanged behavior). Loop-driven continuations after a strand resume the SAME
# Codex session (exact rollout resume) so the agent keeps its reasoning context.
apptainer_base=(
    apptainer exec --nv --cleanenv --contain --home "$BENCH_APPTAINER_HOME_BIND"
    "${bind_args[@]}"
    "$SIF"
    bash -lc
)

# Shared Codex flags (accepted by both `exec` and `exec resume`). $MODEL/$EFFORT expand
# here on the host; "$(cat /PROTOCOL.md)" stays literal for the container.
# --dangerously-bypass-approvals-and-sandbox is safe inside the --contain sandbox (the
# container IS the boundary); --json gives a per-turn JSONL trajectory. The </dev/null is
# load-bearing: codex 0.155 otherwise blocks on "Reading additional input from stdin..."
# whenever the launcher's stdin is an open pipe (batch drivers).
codex_flags="--dangerously-bypass-approvals-and-sandbox --skip-git-repo-check --json -m $MODEL -c model_reasoning_effort=$EFFORT"
inner_fresh="/code/scripts/slurm/assert_code_isolation.sh && cd /workspace && codex exec -C /workspace $codex_flags \"\$(cat /PROTOCOL.md)\" </dev/null"
inner_resume="/code/scripts/slurm/assert_code_isolation.sh && cd /workspace && codex exec resume --last $codex_flags \"Continue the same Codex session and benchmark run.\" </dev/null"

printf 'Scaffold: %s\n' "$SCAFFOLD"
printf 'Prompt: %s\n' "$RUN_PROMPT"
printf 'Profile: %s (%s)\n' "$PROFILE" "$PROFILE_FILE"
printf 'Suite: %s\n' "$SUITE_DIR"
printf 'Code snapshot: %s (id %s)\n' "$CODE_ROOT" "$CODE_SNAPSHOT_ID"
printf 'Active task: %s\n' "$ACTIVE_TARGET_TASK_ID"
printf 'Active target: %s\n' "$ACTIVE_TARGET_KEY"
printf 'Active run: %s\n' "$ACTIVE_TARGET_RUN_DIR"
printf 'Protocol source: %s\n' "$PROTOCOL_FILE"
printf 'Staged protocol: %s\n' "$STAGED_PROTOCOL_FILE"
printf 'Agent workspace: %s\n' "$AGENT_WS"
printf 'Dataset (/data/raw): %s\n' "$DATASET_DIR"
printf 'Eval source (ro): %s\n' "$EVAL_SRC"
printf 'Log (per turn): %s\n' "${LOG_DIR}/codex-apptainer-${SCAFFOLD}-${stamp}-turnNN.jsonl"
printf 'Agent home: %s\n' "$AGENT_HOME"
printf 'Binds:\n'
for ((i = 1; i < ${#bind_args[@]}; i += 2)); do
    printf '  %s\n' "${bind_args[i]}"
done
printf 'Turn 1 (fresh):   %s\n' "$inner_fresh"
printf 'Turn 2+ (resume): %s\n' "$inner_resume"

if [[ "$DRY_RUN" == "1" ]]; then
    exit 0
fi

# ---------------------------------------------------------------------------
# Resume loop. A single `codex exec` turn ends as soon as the model emits a
# message with no tool call — which intermittently happens mid-finetune, leaving
# the suite unfinished. The loop re-invokes codex against the same suite until
# every target is evaluated (derived from status.json markers), the allocation
# ends, an operator stop file appears, or the guards trip.
# ---------------------------------------------------------------------------
HOST_CLI=${RESUME_HOST_CLI:-$ROOT/.venv/bin/datacuration-bench}
RESUME_STOP_FILE="$RUN_ROOT/_agent/RESUME_STOP"
SESSION_LEDGER="$RUN_ROOT/_agent/sessions.log"
STALL_LIMIT=${RESUME_STALL_LIMIT:-2}
# After this many consecutive no-progress turns, start the next turn as a FRESH session
# instead of `codex exec resume --last`. A resumed session carries its whole history, so a model that has
# talked itself into stopping stays stopped (seen 2026-09-13 with claude-haiku-4-5: ~190
# consecutive no-op continuation turns until MAX_ATTEMPTS ended the runs at 13/15 and 14/15).
# A fresh session re-reads PROTOCOL.md and the on-disk suite state (plan,
# status.json, results.tsv, calibration file) and picks up where the suite stands. Stalled turns
# after the fresh one continue that new session; another run of stalls triggers another.
FRESH_AFTER_STALLS=${RESUME_FRESH_AFTER_STALLS:-3}
DRAIN_DEADLINE_S=${RESUME_DRAIN_DEADLINE_S:-3600}
total_targets=$(jq '.targets | length' "$SUITE_STATE")
MAX_ATTEMPTS=${RESUME_MAX_ATTEMPTS:-$((2 * total_targets))}

if [[ ! -x "$HOST_CLI" ]]; then
    echo "resume-loop: host CLI not found ($HOST_CLI); done-detection disabled, relying on stall/max guards." >&2
fi

# All targets evaluated? (derived plan: completed == total_targets)
suite_done() {
    [[ -x "$HOST_CLI" ]] || return 1
    local plan total completed
    plan=$(BENCHMARK_DERIVED_STATE=1 "$HOST_CLI" plan --suite-dir "$SUITE_DIR" 2>/dev/null) || return 1
    total=$(jq -r '.total_targets // empty' <<<"$plan" 2>/dev/null)
    completed=$(jq -r '.completed // empty' <<<"$plan" 2>/dev/null)
    [[ -n "$total" && -n "$completed" && "$completed" -ge "$total" ]]
}

# Concatenated per-iteration stage markers; changes when any stage advances.
progress_key() {
    local key="" d st
    for d in "$SUITE_DIR"/iter_*/; do
        [[ -d "$d" ]] || continue
        st=$(jq -r '.stage // "none"' "$d/status.json" 2>/dev/null || echo none)
        key+="$(basename "$d"):$st;"
    done
    printf '%s' "$key"
}

# Allocation still usable for srun stages?
allocation_running() {
    [[ -z "${SLURM_JOB_ID:-}" ]] && return 0
    local st
    st=$(squeue -h -j "$SLURM_JOB_ID" -o '%T' 2>/dev/null | head -1)
    [[ "$st" == "RUNNING" || "$st" == "COMPLETING" ]]
}

# Wait for an orphaned stage step (numbered JOBID.N, not .batch/.extern) to drain
# before starting the next turn, so the resumed agent finds the stage complete
# and proceeds to eval instead of launching a duplicate finetune.
drain_inflight_steps() {
    local deadline=$((SECONDS + DRAIN_DEADLINE_S)) warned=0
    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
        # LOCAL (no-Slurm) path: the SLURM drain below can't see anything (no squeue).
        # The agent may background a long stage (scpert CPA finetune ~10-60min) and end
        # its turn; without waiting, the resume-loop stalls out before the stage finishes.
        # So wait until the host dispatch mailbox has no in-flight request: the stub writes
        # <id>.argv and the stage_daemon removes it only after the stage completes. This
        # blocks the next turn until the backgrounded finetune/eval actually finishes,
        # mirroring the SLURM step-drain (and prevents duplicate-finetune on resume).
        local dd="${LOCAL_DISPATCH_DIR_HOST:-$RUN_ROOT/_local_dispatch}"
        while ls "$dd"/requests/*.argv >/dev/null 2>&1; do
            if (( SECONDS > deadline )); then
                echo "resume-loop: local in-flight stage still RUNNING after ${DRAIN_DEADLINE_S}s; proceeding anyway." >&2
                break
            fi
            if [[ "$warned" == 0 ]]; then
                echo "resume-loop: waiting for an in-flight local stage step to finish before the next turn..." >&2
                warned=1
            fi
            sleep 30
        done
        return 0
    fi
    while squeue -h -s -j "$SLURM_JOB_ID" -o '%i' 2>/dev/null | grep -qE '\.[0-9]+$'; do
        if (( SECONDS > deadline )); then
            echo "resume-loop: in-flight stage step still RUNNING after ${DRAIN_DEADLINE_S}s; proceeding anyway." >&2
            break
        fi
        if [[ "$warned" == 0 ]]; then
            echo "resume-loop: waiting for an in-flight stage step to finish before the next turn..." >&2
            warned=1
        fi
        sleep 60
    done
}

# Record this turn's Codex session id (from the --json thread.started event).
record_session() {
    local turn=$1 log=$2 tid
    tid=$(grep -m1 '"thread.started"' "$log" 2>/dev/null | jq -r '.thread_id // empty' 2>/dev/null || true)
    printf '%s\tturn=%s\tthread_id=%s\tlog=%s\n' "$(date -Is)" "$turn" "${tid:-unknown}" "$log" >>"$SESSION_LEDGER"
}

attempt=0
stalls=0
prev_progress=$(progress_key)
while true; do
    if suite_done; then
        echo "resume-loop: suite complete ($total_targets targets evaluated); stopping after $attempt turn(s)." >&2
        break
    fi
    if [[ -f "$RESUME_STOP_FILE" ]]; then
        echo "resume-loop: $RESUME_STOP_FILE present; stopping after $attempt turn(s)." >&2
        break
    fi
    if ! allocation_running; then
        echo "resume-loop: allocation ${SLURM_JOB_ID:-<none>} no longer RUNNING; stopping after $attempt turn(s)." >&2
        break
    fi
    if (( attempt >= MAX_ATTEMPTS )); then
        echo "resume-loop: reached MAX_ATTEMPTS ($MAX_ATTEMPTS); stopping." >&2
        break
    fi

    drain_inflight_steps

    attempt=$((attempt + 1))
    turn_log="$LOG_DIR/codex-apptainer-${SCAFFOLD}-${stamp}-turn$(printf '%02d' "$attempt").jsonl"
    if (( attempt == 1 )); then
        echo "resume-loop: turn $attempt (fresh codex exec) -> $turn_log" >&2
        inner=$inner_fresh
    elif (( FRESH_AFTER_STALLS > 0 && stalls > 0 && stalls % FRESH_AFTER_STALLS == 0 )); then
        echo "resume-loop: turn $attempt (fresh codex exec after $stalls stalled turns) -> $turn_log" >&2
        inner=$inner_fresh
    else
        echo "resume-loop: turn $attempt (codex exec resume --last) -> $turn_log" >&2
        inner=$inner_resume
    fi

    set +e
    "${apptainer_base[@]}" "$inner" 2>&1 | tee "$turn_log"
    turn_rc=${PIPESTATUS[0]}
    set -e
    record_session "$attempt" "$turn_log"
    echo "resume-loop: turn $attempt exited rc=$turn_rc" >&2

    # A 429 turn (e.g. the account's 5-hour session limit) did no work: it must not count as an
    # attempt or a stall. Overnight 2026-09-16 every launcher burned its 200 MAX_ATTEMPTS in
    # minutes on instant 429s and exited "successfully". Wait for the window to reset instead.
    # Codex --json reports these as {"type":"error","message":...} lines: an HTTP 429, the
    # usage/rate limit, or an exhausted balance ("You have no credits remaining").
    if grep -E '"type":"error"' "$turn_log" 2>/dev/null | grep -q -i -E '(^|[^0-9])429([^0-9]|$)|rate.?limit|usage limit|no credits remaining'; then
        attempt=$((attempt - 1))
        echo "resume-loop: API rate/usage limit or no credits; sleeping ${RESUME_RATELIMIT_SLEEP_S:-900}s before retrying." >&2
        sleep "${RESUME_RATELIMIT_SLEEP_S:-900}"
        continue
    fi

    cur_progress=$(progress_key)
    if [[ "$cur_progress" == "$prev_progress" ]]; then
        stalls=$((stalls + 1))
        echo "resume-loop: no stage progress this turn (stall $stalls/$STALL_LIMIT)." >&2
    else
        stalls=0
    fi
    prev_progress=$cur_progress
    if (( stalls >= STALL_LIMIT )); then
        echo "resume-loop: no progress for $STALL_LIMIT consecutive turns; stopping." >&2
        break
    fi
done
