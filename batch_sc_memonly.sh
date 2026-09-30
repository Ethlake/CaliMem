#!/usr/bin/env bash
# Commitment ablation on scbatch + sccelltype, claude-opus-4-8 / effort high.
# scaffold creation-wmc-memonly = creation-wmc with every clause that presupposes a prediction
# deleted (the basis cell and its freeze, the two-step row rule, the settles-the-most probe
# rule, the post-run comparison). The four HEAD items, the convergence-declaration ban, the
# no-resubmission rule and the lever cards are untouched.
# Controls are the EXISTING opus creation-wmc runs on the same cell that used the CURRENT
# (four-slot) protocol; older-protocol runs on these cells are NOT comparable.
# Both profiles are CUDA_VISIBLE_DEVICES="" -- CPU only, no GPU coordination.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS=$ROOT/batchlogs_sc_memonly
MASTER=$LOGS/MASTER.log
mkdir -p "$LOGS"
export CLAUDE_CODE_OAUTH_TOKEN; CLAUDE_CODE_OAUTH_TOKEN=$(cat ~/.claude/.cb_oauth_token)
export RESUME_MAX_ATTEMPTS=200 RESUME_STALL_LIMIT=200
export CLAUDE_AGENT_EFFORT=high
MODEL=${MODEL:-claude-opus-4-8}
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$MASTER"; }

EXPS=(sccelltype-pbmc_open_set-svm-50pct-creation-wmc-memonly
      sccelltype-pancreas_crosstech-svm-50pct-creation-wmc-memonly
      scbatch-immune-pca-50pct-creation-wmc-memonly
      sccelltype-pbmc_crossprotocol-logistic-50pct-creation-wmc-memonly)
for e in "${EXPS[@]}"; do
  [ -f "$ROOT/curation-bench/experiments/$e.yaml" ] || { echo "missing config: $e.yaml" >&2; exit 2; }
done

log "=== sc memonly batch start: ${#EXPS[@]} runs, model=$MODEL ==="
pids=(); names=()
for e in "${EXPS[@]}"; do
  ( cd "$ROOT" && ./locallaunch.sh --new-suite --experiment "$e" \
      --model "$MODEL" --allow-missing-key > "$LOGS/$e.log" 2>&1 ) &
  pids+=($!); names+=("$e")
  log "  launched $e (pid ${pids[-1]})"
  sleep 8
done
for i in "${!pids[@]}"; do wait "${pids[$i]}"; log "  DONE ${names[$i]} rc=$?"; done
log "=== sc memonly batch finished ==="
