#!/usr/bin/env bash
# The six LLM cells (tulu3 / opencode / less x creation-wmc, plain) with Codex.
# One chain per GPU, three chains in parallel, each chain sequential -- so at most
# three runs are live at once, one per card, and a card starts its second run the
# moment its first one exits (a group-wise wait would idle the fast cards while
# LESS, ~2x slower, finishes).
#   GPU 5: tulu3-full-creation-wmc    -> tulu3-full-random     (profile slurm-tulu3-gpu5)
#   GPU 6: opencode-full-creation-wmc -> opencode-full         (profile slurm-opencode-gpu6)
#   GPU 7: less-full-creation-wmc     -> less-full-plain       (profile slurm-less-gpu7)
# The GPU pin lives in each experiment's profile (CUDA_VISIBLE_DEVICES =
# BENCHMARK_TRAIN_GPUS = BENCHMARK_EVAL_GPUS); nothing here touches GPUs 0-4.
# Same guards as batch_codex.sh. Logs: batchlogs_codex/<exp>.log, MASTER.log ([llm] lines).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS=$ROOT/batchlogs_codex
MASTER=$LOGS/MASTER.log
mkdir -p "$LOGS"
if [ ! -f ~/.codex-cb/auth.json ]; then echo "missing ~/.codex-cb/auth.json" >&2; exit 1; fi
export RESUME_MAX_ATTEMPTS=200 RESUME_STALL_LIMIT=200
MODEL=${MODEL:-gpt-5.3-codex}

log(){ echo "[$(date +%H:%M:%S)] [llm] $*" | tee -a "$MASTER"; }

chain(){  # chain <gpu> <exp>...
  local gpu=$1; shift
  for e in "$@"; do
    log "gpu$gpu: launching $e"
    ( cd "$ROOT" && ./locallaunch.sh --agent codex --new-suite --experiment "$e" \
        --model "$MODEL" > "$LOGS/$e.log" 2>&1 < /dev/null )
    log "gpu$gpu: DONE $e rc=$?"
  done
  log "gpu$gpu: chain finished"
}

log "=== llm batch start: model=$MODEL, 3 chains ==="
chain 5 tulu3-full-creation-wmc    tulu3-full-random & sleep 8
chain 6 opencode-full-creation-wmc opencode-full     & sleep 8
chain 7 less-full-creation-wmc     less-full-plain   &
wait
log "=== llm batch finished ==="
