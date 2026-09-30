#!/usr/bin/env bash
# Run every 50pct plain/creation-wmc cell of ncvar + sccelltype + scbatch with
# Codex (--agent codex; effort defaults to high in run_codex_agent_apptainer.sh).
# Mirror of batch_sonnet5.sh: same grouping, same guards, only the agent differs.
# Auth: ~/.codex-cb/auth.json (CODEX_HOME=~/.codex-cb codex login --with-api-key).
# Groups of GROUP_N, one group at a time -- the next group starts only after every
# member of the current one has exited.
#
# Ordering: by domain (homogeneous groups, so a group is not held up by a much
# slower member), then alphabetically -- which puts a cell's creation-wmc and plain
# next to each other, so an interrupted batch leaves COMPLETE PAIRS behind.
#
# All three profiles are CUDA_VISIBLE_DEVICES="" -- these are CPU-only, no GPU
# coordination needed and no conflict with whatever holds GPU 4-7.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS=$ROOT/batchlogs_codex
MASTER=$LOGS/MASTER.log
mkdir -p "$LOGS"

if [ ! -f ~/.codex-cb/auth.json ]; then echo "missing ~/.codex-cb/auth.json (codex login --with-api-key)" >&2; exit 1; fi
# Both guards silently stop a healthy run at their defaults: STALL_LIMIT=2 and
# MAX_ATTEMPTS=2*15=30. Raise both well past anything a 15-iteration run needs.
export RESUME_MAX_ATTEMPTS=200 RESUME_STALL_LIMIT=200
# THREAD LIMIT -- OFF by default. Set THREADS=8 to enable.
# Measured 2026-09-08 on this box, same command, same moment (scratchpad, no run touched):
#   OMP_NUM_THREADS=8   -> 27s, <2 cores
#   unlimited (383 thr) -> >300s TIMEOUT, 83 cores   (in-batch it took 38 min/iteration)
# The sccelltype eval trains ACTINN on 4274x2000 -- far too small for 383 threads, so the
# barrier overhead swamps the work (49% of the box idle, 114k ctx-switches/s, load 730).
# Result safety, measured: macro_f1 is IDENTICAL to 10 decimals at 8 vs 32 threads, and
# bit-identical across two runs at 8. Only prediction_tuple_sha256 moves (confidence floats
# differ in the last bits; the argmax class does not, so the metric does not).
# scbatch: MEASURED AND DISQUALIFIED. Same model dir, 8 vs 32 threads:
#   overall_score 0.801309318400 vs 0.803602246545   (+0.0023)
#   bio_score     0.830861793368 vs 0.834882124376   (+0.0040)
# +0.0023 is the size of REAL effects in this domain (pancreas/combat +0.0026,
# pancreas/mmd +0.0025, pancreas/harmony +0.0000), so a thread limit would inject
# noise as large as the signal. The payoff there is small anyway -- 260s vs 446s,
# 1.7x, not sccelltype's 80x, because scbatch's scIB metrics are heavy enough to
# actually use the threads. DO NOT set THREADS for scbatch.
if [ -n "${THREADS:-}" ]; then
  # A plain export does NOT reach the compute container: apptainer runs --cleanenv and
  # stage_daemon.sh only restores forwarded APPTAINERENV_*/APPTAINER_* vars. Verified on
  # 2026-09-08 -- the first attempt set only the bare names and the dispatch .env showed none
  # of them. Set both: the bare names for anything host-side, APPTAINERENV_* for the container.
  for v in OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS TORCH_NUM_THREADS; do
    export "$v=$THREADS" "APPTAINERENV_$v=$THREADS"
  done
  echo "thread limit: $THREADS" >&2
fi
MODEL=${MODEL:-gpt-5.4}
GROUP_N=${GROUP_N:-6}
FIRST_N=${FIRST_N:-$GROUP_N}     # smaller first group if something is already running
SKIP=${SKIP:-}                   # newline-separated experiment names to leave out
DOMAINS=${DOMAINS:-"ncvar sccelltype scbatch"}   # restrict to these, in this order

log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$MASTER"; }

mapfile -t EXPS < <(
  cd "$ROOT/curation-bench/experiments" || exit 1
  for d in $DOMAINS; do
    ls | grep -E "^${d}-.*-50pct-(creation-wmc|plain)\.yaml$" | sort | sed 's/\.yaml$//'
  done | { [ -n "$SKIP" ] && grep -vxF "$SKIP" || cat; }
)

log "=== batch start: ${#EXPS[@]} experiments, model=$MODEL, groups of $GROUP_N (first $FIRST_N) ==="

i=0; g=0; n=$FIRST_N
while (( i < ${#EXPS[@]} )); do
  g=$((g+1)); pids=(); names=()
  for ((k=0; k<n && i<${#EXPS[@]}; k++, i++)); do
    e=${EXPS[$i]}
    ( cd "$ROOT" && ./locallaunch.sh --agent codex --new-suite --experiment "$e" \
        --model "$MODEL" > "$LOGS/$e.log" 2>&1 < /dev/null ) &
    pids+=($!); names+=("$e")
    log "  group $g: launched $e (pid ${pids[-1]})"
    sleep 8      # stagger: `init` writes the suite skeleton; don't start six at the same instant
  done
  log "group $g: waiting for ${#pids[@]} runs"
  for idx in "${!pids[@]}"; do
    wait "${pids[$idx]}"; rc=$?
    log "  group $g: DONE ${names[$idx]} rc=$rc"
  done
  log "group $g complete ($i/${#EXPS[@]} launched so far)"
  n=$GROUP_N
done
log "=== batch finished: $i experiments ==="
