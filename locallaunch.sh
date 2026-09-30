#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<'EOF'
Usage:
  ./locallaunch.sh (--new-suite --experiment NAME | --suite-dir PATH) [options]

Launch the Apptainer-contained curation agent (Claude Code by default, or Codex
with --agent codex) on a single node (NO Slurm). Compute stages run on the host
via the stub-srun + stage_daemon escape; the agent stays contained.
Auth: claude -> ANTHROPIC_API_KEY / CLAUDE_CODE_OAUTH_TOKEN / `claude login`;
      codex  -> ~/.codex-cb/auth.json (CODEX_HOME=~/.codex-cb codex login --with-api-key)
                or OPENAI_API_KEY.

Options:
  -j, --job-id JOBID        Slurm allocation job id. Defaults to SLURM_JOB_ID.
  -e, --experiment NAME     Experiment to launch (-> experiments/NAME.yaml, or a
                            path). Declares profile/tasks/iterations/scaffold/
                            initial_curate in one file. Required with --new-suite.
      --suite-dir PATH      Existing suite directory to resume. Scaffold/profile/
                            initial-curate are read back from the run's saved
                            EXPERIMENT.yaml snapshot; do not pass --experiment.
      --new-suite           Initialize a fresh suite before launch.
      --agent NAME          claude (default) or codex. Selects the agent launcher,
                            the suite stamp suffix, and which credentials are checked.
                            Env AGENT=... sets the default.
      --model NAME          Model for the contained agent (CLAUDE_MODEL or CODEX_MODEL).
                            Default: the launcher's default.
      --effort LEVEL        Reasoning effort (both agents). Default: launcher default (high).
      --keep-openai-base    Preserve OPENAI_API_BASE. Default: unset it.
      --allow-missing-key   Do not require OPENAI_API_KEY before launch.
      --skip-srun-smoke     Skip the lightweight srun hostname allocation check.
      --dry-run             Print commands without launching Codex or mutating suite.
  -h, --help                Show this help.

Examples:
  ./slurmlaunch.sh --job-id 9556533 --new-suite --experiment llava665k-full
  ./slurmlaunch.sh 9556533 --suite-dir artifacts/curation-bench/runs/<run>/shared
  BENCHMARK_SUITE_DIR=artifacts/curation-bench/runs/<run>/shared ./slurmlaunch.sh 9556533
EOF
}

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BENCH_REPO="$ROOT/curation-bench"
AGENT=${AGENT:-claude}

JOB_ID=${SLURM_JOB_ID:-}
SUITE_DIR_ARG=0
SUITE_DIR=
EXPERIMENT=
# Resolved from the experiment file (or the run's EXPERIMENT.yaml snapshot on
# resume) via `datacuration-bench config resolve`, never passed as flags.
SCAFFOLD=
INITIAL_CURATE=
DOMAIN=
PROFILE=
PROFILE_ARG=
PROFILE_FILE=
EXPERIMENT_REL=
NEW_SUITE=0
DRY_RUN=${DRY_RUN:-0}
KEEP_OPENAI_BASE=0
ALLOW_MISSING_KEY=0
SKIP_SRUN_SMOKE=0
CODEX_MODEL_OVERRIDE=
CODEX_EFFORT_OVERRIDE=

if [[ $# -gt 0 && ${1:-} != -* ]]; then
    JOB_ID=$1
    shift
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        -j|--job-id)
            JOB_ID=${2:?--job-id requires a value}
            shift 2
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
        --new-suite)
            NEW_SUITE=1
            shift
            ;;
        --agent)
            AGENT=${2:?--agent requires a value}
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
        --skip-srun-smoke)
            SKIP_SRUN_SMOKE=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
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

# No Slurm allocation required on a single node (local launcher); --job-id is ignored.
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

case "$AGENT" in
    claude) AGENT_LAUNCHER="$BENCH_REPO/scripts/slurm/run_claude_agent_apptainer.sh" ;;
    codex)  AGENT_LAUNCHER="$BENCH_REPO/scripts/slurm/run_codex_agent_apptainer.sh" ;;
    *) echo "Unknown --agent '$AGENT' (claude|codex)." >&2; exit 2 ;;
esac

for cmd in uv jq apptainer; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "Missing required command: $cmd" >&2
        exit 1
    fi
done
# No squeue/srun required — the contained agent's stage wrappers dispatch via the
# stub `srun` + host stage_daemon on this single node.

if [[ ! -d "$BENCH_REPO" ]]; then
    echo "Missing nested benchmark repo: $BENCH_REPO" >&2
    exit 1
fi
if [[ ! -x "$AGENT_LAUNCHER" ]]; then
    echo "Missing executable agent launcher: $AGENT_LAUNCHER" >&2
    exit 1
fi

# Resolve scaffold/profile/initial_curate from a single source: the experiment
# file (--new-suite) or the run's saved EXPERIMENT.yaml snapshot (resume). The
# CLI parses the YAML; bash never re-parses it.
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
            BENCH_INITIAL_CURATE) INITIAL_CURATE=$v ;;
            BENCH_DOMAIN) DOMAIN=$v ;;
        esac
    done <<<"$out"
}

# Per-domain protocol root: vlm (default) keeps the flat layout; other domains
# live under protocols/<domain>/. The domain comes from config resolve, not a
# flag, and is validated against the charset guard (no slashes).
protocol_subdir() {
    if [[ -z "${DOMAIN:-}" || "$DOMAIN" == "vlm" ]]; then
        echo "protocols/slurm-apptainer"
    else
        echo "protocols/$DOMAIN/slurm-apptainer"
    fi
}

if [[ "$NEW_SUITE" == "1" ]]; then
    # Resolve the experiment to a curation-bench-relative path (also the value
    # the agent launcher stats and prints as BENCHMARK_PROMPT).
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
    SUITE_DIR=$(realpath "$SUITE_DIR")
    resolve_config --suite-dir "$SUITE_DIR"
fi

# Validate the resolved scaffold (charset guard blocks spaces/path traversal).
if [[ ! "$SCAFFOLD" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Invalid scaffold name: '$SCAFFOLD' (allowed: A-Z a-z 0-9 . _ -)." >&2
    exit 2
fi
if [[ -n "${DOMAIN:-}" && ! "$DOMAIN" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Invalid domain name: '$DOMAIN' (allowed: A-Z a-z 0-9 . _ -)." >&2
    exit 2
fi
PROTO_SUBDIR=$(protocol_subdir)
if [[ ! -f "$BENCH_REPO/$PROTO_SUBDIR/$SCAFFOLD.md" ]]; then
    echo "Unknown scaffold '$SCAFFOLD': no $PROTO_SUBDIR/$SCAFFOLD.md (domain=${DOMAIN:-vlm})." >&2
    echo "Available scaffolds:" >&2
    ls -1 "$BENCH_REPO/$PROTO_SUBDIR/"*.md 2>/dev/null \
        | xargs -n1 basename 2>/dev/null | sed -E 's/\.md$//; s/^/  /' >&2
    exit 2
fi

# Resolve PROFILE_FILE from the resolved profile name (or an explicit path).
if [[ -f "$PROFILE" ]]; then
    PROFILE_ARG=$(realpath "$PROFILE")
    PROFILE_FILE=$PROFILE_ARG
elif [[ -f "$BENCH_REPO/profiles/$PROFILE.yaml" ]]; then
    PROFILE_ARG=$PROFILE
    PROFILE_FILE="$BENCH_REPO/profiles/$PROFILE.yaml"
else
    echo "Missing profile '$PROFILE' under curation-bench/profiles/ or as a file path." >&2
    exit 1
fi

# Export the profile's `env:` block into this shell. Without this the block only reaches the
# harness process (suite.py injects it into its own os.environ), so neither the agent container
# nor the stage wrapper sees it — which is why an agent had to re-export BENCHMARK_SCPERT_VENV
# by hand on every stage call, and why CURATION_EMBEDDING_CACHE was invisible to the agent and
# the embedding-cache path had to be hard-coded into the protocol.
while IFS='=' read -r _k _v; do
    [[ -z "$_k" ]] && continue
    export "$_k=$_v"
done < <("$BENCH_REPO/.venv/bin/python" - "$PROFILE_FILE" <<'PYPROF'
import sys
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(sys.argv[1]), "..", "src"))
from benchmark.core.profile import load_profile
for k, v in (load_profile(sys.argv[1]).env or {}).items():
    print(f"{k}={v}")
PYPROF
)
if [[ "$AGENT" == "claude" && "$ALLOW_MISSING_KEY" != "1" && -z "${ANTHROPIC_API_KEY:-}" && ! -f "${HOME}/.claude/.credentials.json" ]]; then
    echo "ANTHROPIC_API_KEY is not set (and no ~/.claude/.credentials.json). Export it, run 'claude login', or pass --allow-missing-key." >&2
    exit 1
fi
if [[ "$AGENT" == "codex" && "$ALLOW_MISSING_KEY" != "1" && -z "${OPENAI_API_KEY:-}" && ! -f "${CODEX_AUTH_JSON:-$HOME/.codex-cb/auth.json}" ]]; then
    echo "No Codex credentials: set OPENAI_API_KEY, or run 'CODEX_HOME=~/.codex-cb codex login --with-api-key', or pass --allow-missing-key." >&2
    exit 1
fi

print_cmd() {
    printf '+'
    printf ' %q' "$@"
    printf '\n'
}

run_cmd() {
    print_cmd "$@"
    if [[ "$DRY_RUN" != "1" ]]; then
        "$@"
    fi
}

echo "Local (no-Slurm) launch on $(hostname)"
echo "Agent: $AGENT ($AGENT_LAUNCHER)"
echo "Scaffold: $SCAFFOLD"
echo "Profile: $PROFILE"

if [[ "$KEEP_OPENAI_BASE" != "1" ]]; then
    unset OPENAI_API_BASE
fi

# No srun reachability smoke on a single node.

# cluster suite state is marker-derived: the agent container mounts shared/ read-only
# and compute stages write per-iteration status.json markers.
export BENCHMARK_DERIVED_STATE=1

cd "$BENCH_REPO"
if [[ "$NEW_SUITE" == "1" ]]; then
    # init parses the experiment, builds the suite, and snapshots EXPERIMENT.yaml
    # + PROFILE.yaml into the run root for reproducibility/resume.
    init_cmd=(
        env BENCHMARK_AGENT="$AGENT" BENCHMARK_DERIVED_STATE=1
        uv run datacuration-bench init --experiment "$EXPERIMENT_REL"
    )
    if [[ "$DRY_RUN" == "1" ]]; then
        print_cmd "${init_cmd[@]}"
        echo "DRY_RUN: no suite created; rerun without --dry-run to launch the agent."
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
if [[ ! -d "$SUITE_DIR" ]]; then
    echo "Missing suite directory: $SUITE_DIR" >&2
    exit 1
fi
if [[ ! -f "$SUITE_DIR/suite_state.json" ]]; then
    echo "Missing suite state: $SUITE_DIR/suite_state.json" >&2
    exit 1
fi

export SUITE_DIR
export BENCHMARK_SUITE_DIR="$SUITE_DIR"

# Freeze the run-affecting code once per run (create-if-absent; resume reuses).
# The agent/compute containers bind from this snapshot, not the live checkout.
source "$BENCH_REPO/scripts/slurm/code_snapshot.sh"
CODE_ROOT=$(slurm_code_root "$SUITE_DIR")
slurm_code_snapshot_ensure "$BENCH_REPO" "$CODE_ROOT"
echo "Code snapshot: $CODE_ROOT (id ${CODE_SNAPSHOT_ID:-dry-run})"

run_cmd uv run datacuration-bench plan --suite-dir "$SUITE_DIR"
run_cmd uv run datacuration-bench task --suite-dir "$SUITE_DIR"

cd "$ROOT"
# Host SLURM_JOB_ID stays UNSET (do not export it): the agent launcher's resume
# loop then makes zero squeue calls, while the claude launcher gives the
# in-container stage wrappers a synthetic SLURM_JOB_ID=local. Start the per-run
# host stage-daemon that executes the compute containers the in-container stub
# `srun` forwards via the bound /local_dispatch mailbox.
RUN_ROOT=$(dirname "$SUITE_DIR")
DISPATCH_DIR="$RUN_ROOT/_local_dispatch"
mkdir -p "$DISPATCH_DIR/requests" "$DISPATCH_DIR/results"
export RESUME_HOST_CLI="${RESUME_HOST_CLI:-$BENCH_REPO/.venv/bin/datacuration-bench}"
if [[ "$DRY_RUN" != "1" ]]; then
    "$BENCH_REPO/scripts/local/stage_daemon.sh" "$DISPATCH_DIR" &
    STAGE_DAEMON_PID=$!
    trap 'touch "$DISPATCH_DIR/STOP" 2>/dev/null || true; kill "$STAGE_DAEMON_PID" 2>/dev/null || true' EXIT
    echo "Started host stage_daemon (pid $STAGE_DAEMON_PID) on $DISPATCH_DIR"
fi
# The agent launcher takes its config from the explicit PROFILE/PROFILE_FILE +
# scaffold arg + BENCH_INITIAL_CURATE below; BENCHMARK_PROMPT just points it at
# the experiment file (curation-bench-relative) for its existence check/banner.
# New suite: the resolved path. Resume: the path init recorded in suite_state.
if [[ "$NEW_SUITE" == "1" ]]; then
    export BENCHMARK_PROMPT="$EXPERIMENT_REL"
else
    BENCHMARK_PROMPT=$(jq -r '.prompt_source // empty' "$SUITE_DIR/suite_state.json" 2>/dev/null)
    export BENCHMARK_PROMPT
fi
export PROFILE="$PROFILE"
export PROFILE_FILE
echo "Suite: $SUITE_DIR"
# --model/--effort pass through to the selected launcher under its own variable names.
if [[ "$AGENT" == "codex" ]]; then
    [[ -n "$CODEX_MODEL_OVERRIDE" ]] && export CODEX_MODEL="$CODEX_MODEL_OVERRIDE"
    [[ -n "$CODEX_EFFORT_OVERRIDE" ]] && export CODEX_REASONING_EFFORT="$CODEX_EFFORT_OVERRIDE"
else
    [[ -n "$CODEX_MODEL_OVERRIDE" ]] && export CLAUDE_MODEL="$CODEX_MODEL_OVERRIDE"
    [[ -n "$CODEX_EFFORT_OVERRIDE" ]] && export CLAUDE_AGENT_EFFORT="$CODEX_EFFORT_OVERRIDE"
fi
if [[ -n "$INITIAL_CURATE" ]]; then
    export BENCH_INITIAL_CURATE="$INITIAL_CURATE"
fi
# Curation domain (vlm|text|...) selects the agent's per-domain protocol root.
export BENCH_DOMAIN="${DOMAIN:-vlm}"

if [[ "$DRY_RUN" == "1" ]]; then
    export DRY_RUN=1
fi

run_cmd "$AGENT_LAUNCHER" "$SCAFFOLD"
