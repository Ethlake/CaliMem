#!/usr/bin/env bash
# Host-side stage dispatcher for single-node (no-Slurm) runs. Started
# (backgrounded) by locallaunch.sh and scoped to ONE run's dispatch mailbox.
#
# It watches <dispatch_dir>/requests for jobs forwarded by the in-container
# srun-stub, restores the forwarded APPTAINERENV_*/APPTAINER_* env, and runs the
# wrapped `apptainer exec ...` ON THE HOST — so the compute stage runs in the SIF
# as a container SEPARATE from the agent container (preserving the agent↔compute
# boundary), which is exactly what srun does on a Slurm node. The stage output is
# captured and the exit code written back for the stub to return.
#
# Usage:  stage_daemon.sh <dispatch_dir>
# Stop:   kill the pid, or `touch <dispatch_dir>/STOP`.
set -uo pipefail

DISPATCH=${1:?usage: stage_daemon.sh <dispatch_dir>}
mkdir -p "$DISPATCH/requests" "$DISPATCH/results"

# Resolve the host apptainer (the forwarded argv[0] is the literal /usr/bin/apptainer
# the wrapper would use on a compute node; rewrite to this host's actual binary).
HOST_APPTAINER=$(command -v apptainer || echo /usr/bin/apptainer)

echo "stage_daemon: watching $DISPATCH (pid $$, apptainer=$HOST_APPTAINER)" >&2

while true; do
    [[ -f "$DISPATCH/STOP" ]] && { echo "stage_daemon: STOP seen, exiting" >&2; break; }
    shopt -s nullglob
    for argv_f in "$DISPATCH/requests"/*.argv; do
        id=$(basename "$argv_f" .argv)
        env_f="$DISPATCH/requests/$id.env"
        [[ -f "$env_f" ]] || continue                 # wait until env is also present
        mkdir "$DISPATCH/requests/$id.claimed" 2>/dev/null || continue  # atomic claim

        mapfile -d '' -t cmd <"$argv_f"               # NUL-delimited argv (inner has newlines)
        mapfile -d '' -t envkv <"$env_f"              # NUL-delimited KEY=VAL
        # Rewrite argv[0] (apptainer/singularity) to the host binary.
        if [[ "${cmd[0]##*/}" == "apptainer" || "${cmd[0]##*/}" == "singularity" ]]; then
            cmd[0]=$HOST_APPTAINER
        fi

        echo "stage_daemon: running $id: ${cmd[*]:0:3} ..." >&2
        env "${envkv[@]}" "${cmd[@]}" >"$DISPATCH/results/$id.out" 2>&1
        rc=$?
        echo "$rc" >"$DISPATCH/results/$id.rc"
        echo "stage_daemon: $id finished rc=$rc" >&2
        rm -f "$argv_f" "$env_f"
        rmdir "$DISPATCH/requests/$id.claimed" 2>/dev/null || true
    done
    sleep 2
done
