#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<'EOF'
Usage:
  ./slurmbatchlaunch.sh (--new-suite | --suite-dir PATH) [options]

Submit one long-running Slurm allocation-holder job, then supervise one Codex
agent run from the login or visual node. The compute node never runs Codex.

Suite options:
      --new-suite           Initialize a fresh suite before submitting Slurm.
      --suite-dir PATH      Existing suite directory to resume.
  -e, --experiment NAME     Experiment to launch (-> experiments/NAME.yaml, or a
                            path). One file declares profile/tasks/iterations/
                            scaffold/initial_curate. Required with --new-suite.

Supervisor options:
      --tmux-session NAME   Start this supervisor in a detached tmux session.
      --foreground          Run in the current shell, even with --tmux-session.
      --run-label NAME      Human label for default job naming.
      --dry-run             Print intended actions without mutating state.
      --keep-allocation     Leave the Slurm holder alive after the agent exits
                            (resume-friendly; release with touch STOP or scancel).
      --drain-timeout SEC   Before cancelling the holder on agent exit, wait up
                            to SEC for any RUNNING job step (e.g. finetune/eval)
                            to finish, so a stray agent exit cannot kill live
                            training. Default: 7200 (120 min). 0 disables waiting.
      --skip-srun-smoke     Skip the hostname smoke check.

Slurm options:
      --job-name NAME       Slurm job name. Default: dataagent[-RUN_LABEL].
      --time HH:MM:SS       Time limit. Default: 23:59:59.
      --partition NAME      Partition. Default: ailab.
      --nodes N             Nodes. Default: 1.
      --ntasks N            Tasks. Default: 1.
      --cpus-per-task N     CPU cores per task. Default: 4.
      --mem-per-cpu SIZE    Memory per CPU. Default: 16G.
      --gres VALUE          Generic resources. Default: gpu:1.
      --exclusive           Request exclusive access to allocated node(s).
      --mail-user EMAIL     Optional Slurm mail recipient.
      --mail-type TYPE      Optional Slurm mail type. May be repeated.

Codex/API options:
      --model NAME          Codex model for the contained agent.
      --effort LEVEL        Codex reasoning effort.
      --keep-openai-base    Preserve OPENAI_API_BASE. Default: unset it.
      --allow-missing-key   Do not require OPENAI_API_KEY before launch.
  -h, --help                Show this help.

Concurrency: runs isolate their judge vLLM by deriving a per-allocation
loopback port, so two runs may share a node. Do NOT use --exclusive to avoid
port collisions; it only makes the holder harder to schedule.

Example:
  ./slurmbatchlaunch.sh --tmux-session dataagent-llava665k-a \
    --new-suite --time 23:59:59 --partition ailab --gres gpu:1 \
    --experiment llava665k-full
EOF
}

ORIGINAL_ARGS=("$@")
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SELF="$ROOT/slurmbatchlaunch.sh"
SLURMLAUNCH="$ROOT/slurmlaunch.sh"
BENCH_REPO="$ROOT/curation-bench"

NEW_SUITE=0
SUITE_DIR=
SUITE_DIR_ARG=0
EXPERIMENT=
EXPERIMENT_REL=
# Resolved from the experiment (or the run's EXPERIMENT.yaml snapshot on resume).
PROFILE=
SCAFFOLD=
DOMAIN=

TMUX_SESSION=
FOREGROUND=0
RUN_LABEL=
DRY_RUN=0
KEEP_ALLOCATION=0
DRAIN_TIMEOUT=7200
SKIP_SRUN_SMOKE=0

JOB_NAME=dataagent
TIME_LIMIT=23:59:59
PARTITION=ailab
NODES=1
NTASKS=1
CPUS_PER_TASK=4
MEM_PER_CPU=16G
GRES=gpu:1
EXCLUSIVE=0
MAIL_USER=
MAIL_TYPES=()

KEEP_OPENAI_BASE=0
ALLOW_MISSING_KEY=0
CODEX_MODEL_OVERRIDE=
CODEX_EFFORT_OVERRIDE=

while [[ $# -gt 0 ]]; do
    case "$1" in
        --new-suite)
            NEW_SUITE=1
            shift
            ;;
        --suite-dir)
            SUITE_DIR=${2:?--suite-dir requires a value}
            SUITE_DIR_ARG=1
            shift 2
            ;;
        -e|--experiment)
            EXPERIMENT=${2:?--experiment requires a value}
            shift 2
            ;;
        --tmux-session)
            TMUX_SESSION=${2:?--tmux-session requires a value}
            shift 2
            ;;
        --foreground)
            FOREGROUND=1
            shift
            ;;
        --run-label)
            RUN_LABEL=${2:?--run-label requires a value}
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --keep-allocation)
            KEEP_ALLOCATION=1
            shift
            ;;
        --drain-timeout)
            DRAIN_TIMEOUT=${2:?--drain-timeout requires a value}
            shift 2
            ;;
        --skip-srun-smoke)
            SKIP_SRUN_SMOKE=1
            shift
            ;;
        --job-name)
            JOB_NAME=${2:?--job-name requires a value}
            shift 2
            ;;
        --time)
            TIME_LIMIT=${2:?--time requires a value}
            shift 2
            ;;
        --partition)
            PARTITION=${2:?--partition requires a value}
            shift 2
            ;;
        --nodes)
            NODES=${2:?--nodes requires a value}
            shift 2
            ;;
        --ntasks)
            NTASKS=${2:?--ntasks requires a value}
            shift 2
            ;;
        --cpus-per-task)
            CPUS_PER_TASK=${2:?--cpus-per-task requires a value}
            shift 2
            ;;
        --mem-per-cpu)
            MEM_PER_CPU=${2:?--mem-per-cpu requires a value}
            shift 2
            ;;
        --gres)
            GRES=${2:?--gres requires a value}
            shift 2
            ;;
        --exclusive)
            EXCLUSIVE=1
            shift
            ;;
        --mail-user)
            MAIL_USER=${2:?--mail-user requires a value}
            shift 2
            ;;
        --mail-type)
            MAIL_TYPES+=("${2:?--mail-type requires a value}")
            shift 2
            ;;
        --model)
            CODEX_MODEL_OVERRIDE=${2:?--model requires a value}
            shift 2
            ;;
        --effort)
            CODEX_EFFORT_OVERRIDE=${2:?--effort requires a value}
            shift 2
            ;;
        --keep-openai-base)
            KEEP_OPENAI_BASE=1
            shift
            ;;
        --allow-missing-key)
            ALLOW_MISSING_KEY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage
            exit 2
            ;;
    esac
done

if [[ -n "$RUN_LABEL" && "$JOB_NAME" == "dataagent" ]]; then
    JOB_NAME="dataagent-$RUN_LABEL"
fi

if [[ -n "$TMUX_SESSION" && "$FOREGROUND" != "1" ]]; then
    if ! command -v tmux >/dev/null 2>&1; then
        echo "Missing required command: tmux" >&2
        exit 1
    fi
    tmux_cmd=("$SELF" "${ORIGINAL_ARGS[@]}" "--foreground")
    tmux_cmd_text=
    for part in "${tmux_cmd[@]}"; do
        printf -v quoted '%q' "$part"
        tmux_cmd_text+=" $quoted"
    done
    printf -v root_q '%q' "$ROOT"
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "DRY_RUN: tmux new-session -d -s $TMUX_SESSION \"cd $root_q && BENCH_BATCH_IN_TMUX=1$tmux_cmd_text\""
        exit 0
    fi
    if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
        echo "tmux session already exists: $TMUX_SESSION" >&2
        exit 1
    fi
    if tmux ls >/dev/null 2>&1; then
        tmux set-option -gq update-environment \
            "DISPLAY SSH_AUTH_SOCK SSH_CONNECTION WINDOWID XAUTHORITY OPENAI_API_KEY OPENAI_API_BASE CODEX_AUTH_JSON CODEX_CONFIG_TOML HF_HOME TRANSFORMERS_CACHE HF_DATASETS_CACHE"
    fi
    tmux new-session -d -s "$TMUX_SESSION" \
        "cd $root_q && BENCH_BATCH_IN_TMUX=1$tmux_cmd_text"
    echo "Started tmux session: $TMUX_SESSION"
    echo "Attach with: tmux attach -t $TMUX_SESSION"
    exit 0
fi

if [[ "$NEW_SUITE" == "1" && "$SUITE_DIR_ARG" == "1" ]]; then
    echo "--new-suite and --suite-dir are mutually exclusive." >&2
    exit 2
fi
if [[ "$NEW_SUITE" != "1" && -z "$SUITE_DIR" ]]; then
    SUITE_DIR=${BENCHMARK_SUITE_DIR:-${SUITE_DIR:-}}
fi
if [[ "$NEW_SUITE" != "1" && -z "$SUITE_DIR" ]]; then
    echo "Missing suite directory. Pass --suite-dir, set BENCHMARK_SUITE_DIR, or use --new-suite." >&2
    exit 2
fi
if [[ "$NEW_SUITE" == "1" && -z "$EXPERIMENT" ]]; then
    echo "--new-suite requires --experiment NAME (-> experiments/NAME.yaml)." >&2
    exit 2
fi
if [[ "$NEW_SUITE" != "1" && -n "$EXPERIMENT" ]]; then
    echo "--experiment is only valid with --new-suite; on resume the run's saved EXPERIMENT.yaml is used." >&2
    exit 2
fi
if [[ "$ALLOW_MISSING_KEY" != "1" && -z "${OPENAI_API_KEY:-}" ]]; then
    echo "OPENAI_API_KEY is not set. Export it or pass --allow-missing-key." >&2
    exit 1
fi

for cmd in uv jq sbatch squeue srun scancel; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "Missing required command: $cmd" >&2
        exit 1
    fi
done
if [[ ! -x "$SLURMLAUNCH" ]]; then
    echo "Missing executable launcher: $SLURMLAUNCH" >&2
    exit 1
fi

# Resolve scaffold/profile from the experiment file (--new-suite) or the run's
# saved EXPERIMENT.yaml snapshot (resume), via the CLI config resolver. slurmlaunch
# re-resolves the same source, so only the EXPERIMENT.yaml path needs forwarding.
resolve_config() {
    local out
    out=$(cd "$BENCH_REPO" && env BENCHMARK_DERIVED_STATE=1 \
        uv run datacuration-bench config resolve "$@") || {
        echo "Failed to resolve experiment config: config resolve $*" >&2
        exit 1
    }
    while IFS='=' read -r k v; do
        case "$k" in
            BENCH_PROFILE) PROFILE=$v ;;
            BENCH_SCAFFOLD) SCAFFOLD=$v ;;
            BENCH_DOMAIN) DOMAIN=$v ;;
        esac
    done <<<"$out"
}

if [[ "$NEW_SUITE" == "1" ]]; then
    if [[ -f "$BENCH_REPO/experiments/$EXPERIMENT.yaml" ]]; then
        EXPERIMENT_REL="experiments/$EXPERIMENT.yaml"
    elif [[ -f "$BENCH_REPO/$EXPERIMENT" ]]; then
        EXPERIMENT_REL="$EXPERIMENT"
    elif [[ -f "$EXPERIMENT" ]]; then
        EXPERIMENT_REL=$(realpath "$EXPERIMENT")
    else
        echo "Unknown experiment '$EXPERIMENT': no experiments/$EXPERIMENT.yaml under $BENCH_REPO." >&2
        exit 1
    fi
    resolve_config --experiment "$EXPERIMENT_REL"
else
    resolve_config --suite-dir "$(realpath "$SUITE_DIR")"
fi

if [[ ! "$SCAFFOLD" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Invalid scaffold name: '$SCAFFOLD' (allowed: A-Z a-z 0-9 . _ -)." >&2
    exit 2
fi
if [[ -n "${DOMAIN:-}" && ! "$DOMAIN" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Invalid domain name: '$DOMAIN' (allowed: A-Z a-z 0-9 . _ -)." >&2
    exit 2
fi
# Per-domain protocol root: vlm (default) flat, other domains under <domain>/.
if [[ -z "${DOMAIN:-}" || "$DOMAIN" == "vlm" ]]; then
    PROTO_SUBDIR="protocols/slurm-apptainer"
else
    PROTO_SUBDIR="protocols/$DOMAIN/slurm-apptainer"
fi
if [[ ! -f "$BENCH_REPO/$PROTO_SUBDIR/$SCAFFOLD.md" ]]; then
    echo "Unknown scaffold '$SCAFFOLD': no $PROTO_SUBDIR/$SCAFFOLD.md (domain=${DOMAIN:-vlm})." >&2
    echo "Available scaffolds:" >&2
    ls -1 "$BENCH_REPO/$PROTO_SUBDIR/"*.md 2>/dev/null \
        | xargs -n1 basename 2>/dev/null | sed -E 's/\.md$//; s/^/  /' >&2
    exit 2
fi

print_cmd() {
    printf '+'
    printf ' %q' "$@"
    printf '\n'
}

export BENCHMARK_DERIVED_STATE=1

cd "$BENCH_REPO"
if [[ "$NEW_SUITE" == "1" ]]; then
    init_cmd=(
        env BENCHMARK_AGENT=codex BENCHMARK_DERIVED_STATE=1
        uv run datacuration-bench init --experiment "$EXPERIMENT_REL"
    )
    if [[ "$DRY_RUN" == "1" ]]; then
        print_cmd "${init_cmd[@]}"
        echo "DRY_RUN: no suite or Slurm job created."
        exit 0
    fi
    init_output=$("${init_cmd[@]}")
    printf '%s\n' "$init_output"
    SUITE_DIR=$(jq -r '.suite_dir // empty' <<<"$init_output")
    if [[ -z "$SUITE_DIR" || "$SUITE_DIR" == "null" ]]; then
        echo "Suite init did not return .suite_dir." >&2
        exit 1
    fi
else
    SUITE_DIR=$(realpath "$SUITE_DIR")
fi
cd "$ROOT"

if [[ ! -d "$SUITE_DIR" || ! -f "$SUITE_DIR/suite_state.json" ]]; then
    echo "Invalid suite directory: $SUITE_DIR" >&2
    exit 1
fi
if [[ "$(basename "$SUITE_DIR")" == "shared" ]]; then
    RUN_ROOT=$(dirname "$SUITE_DIR")
else
    RUN_ROOT=$SUITE_DIR
fi

# Freeze the run-affecting code at submit time, before the (possibly long) queue
# wait, so edits during the wait cannot leak into the run. Create-if-absent:
# resume reuses, and the downstream slurmlaunch/agent calls reuse this snapshot.
source "$BENCH_REPO/scripts/slurm/code_snapshot.sh"
CODE_ROOT=$(slurm_code_root "$SUITE_DIR")
slurm_code_snapshot_ensure "$BENCH_REPO" "$CODE_ROOT"
echo "Code snapshot: $CODE_ROOT (id ${CODE_SNAPSHOT_ID:-dry-run})"

BATCH_DIR=${BATCH_DIR:-$RUN_ROOT/_launch/batch}
stamp=$(date +%Y%m%d_%H%M%S)
READY_FILE="$BATCH_DIR/holder-${stamp}.ready"
STOP_FILE="$BATCH_DIR/holder-${stamp}.stop"
SBATCH_SCRIPT="$BATCH_DIR/hold-${stamp}.sbatch"

emit_sbatch() {
    printf '#!/bin/bash\n'
    printf '#SBATCH --job-name=%s\n' "$JOB_NAME"
    printf '#SBATCH --output=%s/holder-%%j.out\n' "$BATCH_DIR"
    printf '#SBATCH --error=%s/holder-%%j.err\n' "$BATCH_DIR"
    printf '#SBATCH --time=%s\n' "$TIME_LIMIT"
    printf '#SBATCH --nodes=%s\n' "$NODES"
    printf '#SBATCH --ntasks=%s\n' "$NTASKS"
    printf '#SBATCH --cpus-per-task=%s\n' "$CPUS_PER_TASK"
    printf '#SBATCH --mem-per-cpu=%s\n' "$MEM_PER_CPU"
    printf '#SBATCH --gres=%s\n' "$GRES"
    printf '#SBATCH --partition=%s\n' "$PARTITION"
    if [[ "$EXCLUSIVE" == "1" ]]; then
        printf '#SBATCH --exclusive\n'
    fi
    if [[ -n "$MAIL_USER" ]]; then
        printf '#SBATCH --mail-user=%s\n' "$MAIL_USER"
    fi
    for mail_type in "${MAIL_TYPES[@]}"; do
        printf '#SBATCH --mail-type=%s\n' "$mail_type"
    done
    cat <<EOF

set -euo pipefail

READY_FILE=$READY_FILE
STOP_FILE=$STOP_FILE

mkdir -p "\$(dirname "\$READY_FILE")"
tmp="\$READY_FILE.tmp.\$\$"
{
    printf 'job_id=%s\n' "\${SLURM_JOB_ID:-}"
    printf 'host=%s\n' "\$(hostname -f)"
    printf 'started_at=%s\n' "\$(date -Is)"
    printf 'job_name=%s\n' "$JOB_NAME"
    printf 'time_limit=%s\n' "$TIME_LIMIT"
    printf 'nodes=%s\n' "$NODES"
    printf 'ntasks=%s\n' "$NTASKS"
    printf 'cpus_per_task=%s\n' "$CPUS_PER_TASK"
    printf 'mem_per_cpu=%s\n' "$MEM_PER_CPU"
    printf 'gres=%s\n' "$GRES"
    printf 'partition=%s\n' "$PARTITION"
    printf 'exclusive=%s\n' "$EXCLUSIVE"
} > "\$tmp"
mv "\$tmp" "\$READY_FILE"

cleanup() {
    rm -f "\$tmp" 2>/dev/null || true
}
trap cleanup EXIT
trap 'touch "\$STOP_FILE"; exit 0' TERM INT

while [[ ! -f "\$STOP_FILE" ]]; do
    sleep 60
done
EOF
}

echo "Suite: $SUITE_DIR"
echo "Run root: $RUN_ROOT"
echo "Batch script: $SBATCH_SCRIPT"
if [[ "$DRY_RUN" == "1" ]]; then
    emit_sbatch
    echo "DRY_RUN: Slurm job not submitted."
    exit 0
fi

mkdir -p "$BATCH_DIR"
emit_sbatch > "$SBATCH_SCRIPT"
chmod +x "$SBATCH_SCRIPT"

submit_output=$(sbatch --parsable --export=NONE "$SBATCH_SCRIPT")
SBATCH_JOB_ID=${submit_output%%;*}
if [[ -z "$SBATCH_JOB_ID" ]]; then
    echo "sbatch did not return a job id: $submit_output" >&2
    exit 1
fi
echo "Submitted Slurm holder: $SBATCH_JOB_ID"

cleanup_holder() {
    rc=$?
    if [[ "${KEEP_ALLOCATION:-0}" == "1" ]]; then
        echo "Keeping Slurm holder $SBATCH_JOB_ID alive; stop it with: touch $STOP_FILE or scancel $SBATCH_JOB_ID" >&2
        return "$rc"
    fi
    # A stray/early agent exit must not kill a live training or eval step. The
    # finetune/eval stages run as numbered job steps under the holder (launched
    # via `srun --jobid "$SBATCH_JOB_ID" --overlap ...`, e.g. JOBID.0, JOBID.1).
    # The persistent `.batch`/`.extern` steps are NOT numbered, so a numbered
    # step present means a stage is in flight: wait for it to drain before
    # cancelling, capped by DRAIN_TIMEOUT. A genuine end-of-run has no numbered
    # step and cancels immediately; a hung step cannot pin the alloc past the cap.
    if [[ -n "${SBATCH_JOB_ID:-}" && "${DRAIN_TIMEOUT:-0}" -gt 0 ]]; then
        local drain_deadline=$((SECONDS + DRAIN_TIMEOUT))
        local warned=0
        while squeue -j "$SBATCH_JOB_ID" -s -h -o '%i' 2>/dev/null | grep -qE '\.[0-9]+$'; do
            if (( SECONDS > drain_deadline )); then
                echo "Holder $SBATCH_JOB_ID still has a RUNNING step after ${DRAIN_TIMEOUT}s drain timeout; cancelling anyway." >&2
                break
            fi
            if [[ "$warned" == 0 ]]; then
                echo "Holder $SBATCH_JOB_ID has a RUNNING step; waiting up to ${DRAIN_TIMEOUT}s for it to finish before scancel..." >&2
                warned=1
            fi
            sleep 30
        done
    fi
    if [[ -n "${STOP_FILE:-}" ]]; then
        touch "$STOP_FILE" 2>/dev/null || true
    fi
    if [[ -n "${SBATCH_JOB_ID:-}" ]]; then
        scancel "$SBATCH_JOB_ID" >/dev/null 2>&1 || true
    fi
    return "$rc"
}
trap cleanup_holder EXIT

# No wait-for-RUNNING deadline: queue time on a busy partition can be days, and
# the supervisor is expected to wait in its tmux session. Bail only if the job
# actually leaves the queue before it runs.
echo "Waiting for Slurm job $SBATCH_JOB_ID to run (no deadline; queue time may be long)..."
while true; do
    state=$(squeue -j "$SBATCH_JOB_ID" -h -o "%T" | head -1 || true)
    if [[ "$state" == "RUNNING" ]]; then
        break
    fi
    if [[ -z "$state" ]]; then
        echo "Slurm job $SBATCH_JOB_ID disappeared before RUNNING." >&2
        exit 1
    fi
    case "$state" in
        CANCELLED|COMPLETED|FAILED|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|TIMEOUT)
            echo "Slurm job $SBATCH_JOB_ID ended before RUNNING: $state" >&2
            exit 1
            ;;
    esac
    sleep 15
done

ready_deadline=$((SECONDS + 300))
while [[ ! -f "$READY_FILE" ]]; do
    if (( SECONDS > ready_deadline )); then
        echo "Timed out waiting for holder ready marker: $READY_FILE" >&2
        exit 1
    fi
    sleep 5
done
echo "Holder ready:"
sed -n '1,40p' "$READY_FILE"

if [[ "$SKIP_SRUN_SMOKE" != "1" ]]; then
    echo "Checking allocation reachability with srun hostname..."
    srun --jobid "$SBATCH_JOB_ID" --overlap --nodes 1 --ntasks 1 hostname
fi

# The suite already exists (init ran above and snapshotted EXPERIMENT.yaml), so
# slurmlaunch resumes by --suite-dir and re-resolves scaffold/profile/initial-curate
# from that snapshot — no config flags to forward.
launch_cmd=(
    "$SLURMLAUNCH"
    --job-id "$SBATCH_JOB_ID"
    --suite-dir "$SUITE_DIR"
    --skip-srun-smoke
)
if [[ "$KEEP_OPENAI_BASE" == "1" ]]; then
    launch_cmd+=(--keep-openai-base)
fi
if [[ "$ALLOW_MISSING_KEY" == "1" ]]; then
    launch_cmd+=(--allow-missing-key)
fi
if [[ -n "$CODEX_MODEL_OVERRIDE" ]]; then
    launch_cmd+=(--model "$CODEX_MODEL_OVERRIDE")
fi
if [[ -n "$CODEX_EFFORT_OVERRIDE" ]]; then
    launch_cmd+=(--effort "$CODEX_EFFORT_OVERRIDE")
fi

print_cmd env BENCHMARK_SUITE_DIR="$SUITE_DIR" SUITE_DIR="$SUITE_DIR" "${launch_cmd[@]}"
BENCHMARK_SUITE_DIR="$SUITE_DIR" SUITE_DIR="$SUITE_DIR" "${launch_cmd[@]}"
