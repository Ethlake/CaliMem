#!/usr/bin/env bash
# Third point of the commitment dose-response on ncvar, claude-opus-4-8 / effort high.
#   creation-wmc          : numeric prediction + qualitative basis + world model   (already run)
#   creation-wmc-nopred   : basis + world model, no number                          (already run)
#   creation-wmc-memonly  : world model only, no pre-commitment of any kind         (THIS BATCH)
# Built from creation-wmc-nopred by deleting only clauses that presuppose a prediction:
# the basis cell, the two-step row rule and its freeze, the settles-the-most probe rule,
# and the post-run comparison against the basis. The four HEAD items, the convergence-
# declaration ban, the no-resubmission rule and the lever cards are untouched.
#
# 6 cells x 1 arm = 6 runs, in groups of GROUP_N.
# The ncvar profile is CUDA_VISIBLE_DEVICES="" -- CPU only, no GPU coordination.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS=$ROOT/batchlogs_memonly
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
  EXPS+=("$c-50pct-creation-wmc-memonly")
done

for e in "${EXPS[@]}"; do
  [ -f "$ROOT/curation-bench/experiments/$e.yaml" ] || { echo "missing config: $e.yaml" >&2; exit 2; }
done

log "=== memonly batch start: ${#EXPS[@]} experiments, model=$MODEL, groups of $GROUP_N ==="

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
log "=== memonly batch finished: $i experiments ==="
