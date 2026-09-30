#!/usr/bin/env bash
# Commitment ablation on proteinvar: scaffold creation-wmc-memonly (creation-wmc with every
# clause that presupposes a prediction deleted -- the basis cell and its freeze, the two-step
# row rule, the settles-the-most probe rule, the post-run comparison). The four HEAD items,
# the convergence-declaration ban, the no-resubmission rule and the 7 lever cards are untouched.
# Controls are the EXISTING creation-wmc runs on the same 4 cells, same model.
#
# 4 cells x 2 models = 8 runs. Group 1 = opus, group 2 = sonnet, so an interrupted batch
# leaves one complete model arm behind.
# The proteinvar profile is CUDA_VISIBLE_DEVICES="" -- CPU only, no GPU coordination.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS=$ROOT/batchlogs_protein_memonly
MASTER=$LOGS/MASTER.log
mkdir -p "$LOGS"

export CLAUDE_CODE_OAUTH_TOKEN; CLAUDE_CODE_OAUTH_TOKEN=$(cat ~/.claude/.cb_oauth_token)
export RESUME_MAX_ATTEMPTS=200 RESUME_STALL_LIMIT=200
export CLAUDE_AGENT_EFFORT=high
GROUP_N=${GROUP_N:-4}

log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$MASTER"; }

CELLS=(proteinvar-cp2c9-human-esm2-ridge proteinvar-blat-ecolx-esm2-ridge
       proteinvar-pten-human-esm2-mlp   proteinvar-tpmt-human-esm2-ridge)
JOBS=()
for m in claude-opus-4-8 claude-sonnet-5; do
  for c in "${CELLS[@]}"; do JOBS+=("$c-50pct-creation-wmc-memonly|$m"); done
done

for j in "${JOBS[@]}"; do
  e=${j%%|*}
  [ -f "$ROOT/curation-bench/experiments/$e.yaml" ] || { echo "missing config: $e.yaml" >&2; exit 2; }
done

log "=== proteinvar memonly batch start: ${#JOBS[@]} runs, groups of $GROUP_N ==="

i=0; g=0
while (( i < ${#JOBS[@]} )); do
  g=$((g+1)); pids=(); names=()
  for ((k=0; k<GROUP_N && i<${#JOBS[@]}; k++, i++)); do
    e=${JOBS[$i]%%|*}; m=${JOBS[$i]##*|}
    ( cd "$ROOT" && ./locallaunch.sh --new-suite --experiment "$e" \
        --model "$m" --allow-missing-key > "$LOGS/$e.$m.log" 2>&1 ) &
    pids+=($!); names+=("$e [$m]")
    log "  group $g: launched $e [$m] (pid ${pids[-1]})"
    sleep 8
  done
  log "group $g: waiting for ${#pids[@]} runs"
  for idx in "${!pids[@]}"; do
    wait "${pids[$idx]}"; rc=$?
    log "  group $g: DONE ${names[$idx]} rc=$rc"
  done
  log "group $g complete ($i/${#JOBS[@]} launched so far)"
done
log "=== proteinvar memonly batch finished: $i runs ==="
