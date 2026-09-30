#!/usr/bin/env bash
# Component ablation on ncvar, claude-opus-4-8 / effort high.
# Two arms, both built from creation-wmc by deleting exactly one component:
#   creation-wmc-nopred : world model kept, prediction removed
#   creation-wmc-nomem  : prediction kept, world model (and the creation module) removed
# Controls are the EXISTING opus creation-wmc and plain runs on the same 6 cells.
#
# 6 cells x 2 arms = 12 runs, in groups of GROUP_N; the next group starts only
# after every member of the current one has exited. Order puts a cell's two arms
# next to each other, so an interrupted batch leaves complete pairs behind.
#
# The ncvar profile is CUDA_VISIBLE_DEVICES="" -- CPU only, no GPU coordination.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS=$ROOT/batchlogs_ablation
MASTER=$LOGS/MASTER.log
mkdir -p "$LOGS"

export CLAUDE_CODE_OAUTH_TOKEN; CLAUDE_CODE_OAUTH_TOKEN=$(cat ~/.claude/.cb_oauth_token)
export RESUME_MAX_ATTEMPTS=200 RESUME_STALL_LIMIT=200
export CLAUDE_AGENT_EFFORT=high
MODEL=${MODEL:-claude-opus-4-8}
GROUP_N=${GROUP_N:-4}

log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$MASTER"; }

EXPS=()
for c in ncvar-clinvar-splice-dnabert-logistic ncvar-clinvar-splice-kmer-logistic \
         ncvar-eqtl-grasp-dnabert-logistic     ncvar-eqtl-grasp-kmer-logistic \
         ncvar-mpra-hepg2-dnabert-logistic     ncvar-mpra-hepg2-kmer-logistic; do
  EXPS+=("$c-50pct-creation-wmc-nomem" "$c-50pct-creation-wmc-nopred")
done

for e in "${EXPS[@]}"; do
  [ -f "$ROOT/curation-bench/experiments/$e.yaml" ] || { echo "missing config: $e.yaml" >&2; exit 2; }
done

log "=== ablation batch start: ${#EXPS[@]} experiments, model=$MODEL, groups of $GROUP_N ==="

i=0; g=0
while (( i < ${#EXPS[@]} )); do
  g=$((g+1)); pids=(); names=()
  for ((k=0; k<GROUP_N && i<${#EXPS[@]}; k++, i++)); do
    e=${EXPS[$i]}
    ( cd "$ROOT" && ./locallaunch.sh --new-suite --experiment "$e" \
        --model "$MODEL" --allow-missing-key > "$LOGS/$e.log" 2>&1 ) &
    pids+=($!); names+=("$e")
    log "  group $g: launched $e (pid ${pids[-1]})"
    sleep 8
  done
  log "group $g: waiting for ${#pids[@]} runs"
  for idx in "${!pids[@]}"; do
    wait "${pids[$idx]}"; rc=$?
    log "  group $g: DONE ${names[$idx]} rc=$rc"
  done
  log "group $g complete ($i/${#EXPS[@]} launched so far)"
done
log "=== ablation batch finished: $i experiments ==="
