#!/usr/bin/env bash
# SWE-domain EVAL stage for a single node with NO Slurm.
#
# PURE ADDITION. It edits nothing: not run_swe_eval_srun.sh (the Slurm stage),
# not srun-stub.sh, not stage_daemon.sh. On a Slurm cluster nothing calls this.
#
# Why the Slurm stage cannot serve this box, and why the stub cannot either:
#   - run_swe_eval_srun.sh requires SLURM_JOB_ID and exits 1 without it.
#   - With no Slurm, `srun` is scripts/local/srun-stub.sh, which forwards to the
#     host by scanning argv for `apptainer`. The swe stage is the ONE stage that
#     deliberately has no apptainer in its argv -- its pipeline (vLLM serve ->
#     mini-SWE-agent rollout -> SWE-bench grading) issues its OWN containers and
#     cannot nest inside the curation SIF. So the stub errors with
#     "no apptainer/singularity command found" and swe never reaches the host.
#
# This script uses the SAME host escape the stub uses -- the dispatch mailbox
# that stage_daemon.sh drains -- but writes the request itself instead of going
# through `srun`. stage_daemon already runs any argv whose argv[0] is not
# apptainer directly on the host, so no change is needed there.
#
# Two modes, auto-detected:
#   A. inside the agent container (/local_dispatch present) -> hand the command
#      to the host daemon, block, relay its output and exit code.
#   B. on the bare host -> run it here.
#
# Usage (either mode):  scripts/local/run_swe_eval_local.sh
set -uo pipefail

DISPATCH=${LOCAL_DISPATCH_DIR:-/local_dispatch}

# Host-side paths. Inside the agent container these arrive as env vars that
# already hold HOST paths (run_claude_agent_apptainer.sh exports them), so the
# command we hand to the daemon is valid on the host in both modes.
if [[ -d "$DISPATCH" && -w "$DISPATCH" ]]; then
    MODE=dispatch
    BENCH_ROOT=${BENCH_REPO_COMPUTE:?BENCH_REPO_COMPUTE (host repo root) not set}
else
    MODE=host
    SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    BENCH_ROOT=${BENCH_REPO_COMPUTE:-$(cd "$SCRIPT_DIR/../.." && pwd)}
fi

WS=$(dirname "$BENCH_ROOT")
ARTIFACTS=${ARTIFACT_ROOT:-$WS/artifacts}
OUTPUT_ROOT=${BENCHMARK_OUTPUT_ROOT:-${OUTPUT_ROOT:-$ARTIFACTS/curation-bench/runs}}
TRAIN_VENV=${BENCHMARK_TRAIN_VENV:-${DATA_ROOT:-$ARTIFACTS/cache/curation-bench}/venvs/curation-train}
SUITE_DIR=${BENCHMARK_SUITE_DIR:-${SUITE_DIR:-}}
if [[ -z "$SUITE_DIR" ]]; then
    echo "missing suite directory: set BENCHMARK_SUITE_DIR" >&2
    exit 1
fi

# The host command. Everything swe-specific (SWE_HARNESS_BACKEND, the vLLM /
# mini-extra / harness binaries, the JIT cache redirects, the rollout step limit)
# comes from the profile's `env:`, which suite.py injects into os.environ before
# eval -- so this stays machine-neutral. See profiles/slurm-swe.yaml.
read -r -d '' INNER <<INNER_EOF || true
set -uo pipefail
cd "$BENCH_ROOT"
echo "== swe eval (no-Slurm local stage) on \$(hostname -f) =="
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader || true
export BENCHMARK_SUITE_DIR="$SUITE_DIR"
export BENCHMARK_OUTPUT_ROOT="$OUTPUT_ROOT"
export BENCHMARK_DERIVED_STATE=1
export BENCHMARK_TRAIN_VENV="$TRAIN_VENV"
export HF_HOME=\${HF_HOME:-$WS/../hf_home}
# NOT offline: the rollout resolves princeton-nlp/SWE-Bench_Verified through the
# Hub and the docker backend pulls per-instance images on first use. Pre-cache
# both with scripts/prepare_swebench_verified.sh to run without network.
uv run datacuration-bench eval
INNER_EOF

if [[ "$MODE" == host ]]; then
    exec bash -lc "$INNER"
fi

# --- dispatch mode: same mailbox contract as srun-stub.sh -------------------
mkdir -p "$DISPATCH/requests" "$DISPATCH/results"
id="req-swe-$(date +%s%N)-$$-${RANDOM}"
printf '%s\0' /bin/bash -lc "$INNER" >"$DISPATCH/requests/$id.argv.tmp"
# The daemon runs `env "${envkv[@]}" "${cmd[@]}"`; an empty file would leave an
# empty array, so always write at least one var.
env -0 | grep -zE '^(APPTAINER_|APPTAINERENV_)' >"$DISPATCH/requests/$id.env.tmp" 2>/dev/null || true
[[ -s "$DISPATCH/requests/$id.env.tmp" ]] || printf 'BENCH_SWE_LOCAL_STAGE=1\0' >"$DISPATCH/requests/$id.env.tmp"
mv "$DISPATCH/requests/$id.env.tmp" "$DISPATCH/requests/$id.env"
mv "$DISPATCH/requests/$id.argv.tmp" "$DISPATCH/requests/$id.argv"   # .argv last = ready

echo "swe-eval-local: dispatched $id to the host stage_daemon; waiting..." >&2
while [[ ! -f "$DISPATCH/results/$id.rc" ]]; do
    sleep 5
done
[[ -f "$DISPATCH/results/$id.out" ]] && cat "$DISPATCH/results/$id.out"
rc=$(cat "$DISPATCH/results/$id.rc" 2>/dev/null || echo 1)
rm -f "$DISPATCH/requests/$id".* "$DISPATCH/results/$id".* 2>/dev/null || true
exit "$rc"
