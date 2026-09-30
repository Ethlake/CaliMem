#!/usr/bin/env bash
# Stub `srun` for single-node (no-Slurm) runs — bound into the agent container at
# /usr/local/bin/srun by run_claude_agent_apptainer.sh.
#
# The benchmark's stage wrappers (run_bench_stage_srun.sh, run_judge_eval_srun.sh)
# build `srun <sched flags> /usr/bin/apptainer exec ... bash -lc '...'` and run it
# inside the agent container. The real srun escapes the container via the Slurm
# controller to run the apptainer (compute) container on the host. With no Slurm,
# this stub instead forwards the wrapped `apptainer exec ...` argv + the
# APPTAINERENV_*/APPTAINER_* env to a host-side stage_daemon via the bound
# /local_dispatch mailbox, blocks for the result, prints the stage output (so the
# wrapper's `tee` and the agent see it), and exits with the stage's code. The
# agent never leaves its container; the compute stage still runs in a separate
# host-side container.
set -euo pipefail

DISPATCH=${LOCAL_DISPATCH_DIR:-/local_dispatch}
args=("$@")
n=${#args[@]}

# The stage wrappers always run apptainer/singularity after the srun flags. Find
# it; everything from there is the wrapped command. (Robust to any srun flag set.)
start=-1
for ((i = 0; i < n; i++)); do
    base=${args[i]##*/}
    if [[ "$base" == "apptainer" || "$base" == "singularity" ]]; then
        start=$i
        break
    fi
done
if ((start < 0)); then
    echo "srun-stub: no apptainer/singularity command found in argv: $*" >&2
    exit 2
fi
cmd=("${args[@]:start}")

mkdir -p "$DISPATCH/requests" "$DISPATCH/results"
id="req-$(date +%s%N)-$$-${RANDOM}"

# Serialize the command argv NUL-delimited (the wrapped inner `bash -lc '...'`
# contains newlines, so NUL is required). Capture the env apptainer needs to pass
# into the compute container (APPTAINERENV_*) plus its own cache/tmp (APPTAINER_*).
printf '%s\0' "${cmd[@]}" >"$DISPATCH/requests/$id.argv.tmp"
env -0 | grep -zE '^(APPTAINERENV_|APPTAINER_)' >"$DISPATCH/requests/$id.env.tmp" || true
mv "$DISPATCH/requests/$id.env.tmp" "$DISPATCH/requests/$id.env"
mv "$DISPATCH/requests/$id.argv.tmp" "$DISPATCH/requests/$id.argv" # .argv last = ready signal

# Block until the daemon reports the result; then emit the captured output and exit.
while [[ ! -f "$DISPATCH/results/$id.rc" ]]; do
    sleep 2
done
[[ -f "$DISPATCH/results/$id.out" ]] && cat "$DISPATCH/results/$id.out"
rc=$(cat "$DISPATCH/results/$id.rc" 2>/dev/null || echo 1)
rm -f "$DISPATCH/requests/$id".* "$DISPATCH/results/$id".* 2>/dev/null || true
exit "$rc"
