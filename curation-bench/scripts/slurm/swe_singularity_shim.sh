#!/usr/bin/env bash
# Offline shim for mini-SWE-agent's singularity environment.
#
# mini-SWE-agent's runner (run/benchmarks/swebench.py) forces the per-instance
# image to `docker://…swebench/sweb.eval.x86_64.<dc>:latest` and the singularity
# environment does `singularity build --sandbox <tmp> <image>`. The Slurm compute
# node is OFFLINE, so that dockerhub pull fails. This shim — set as
# `MSWEA_SINGULARITY_EXECUTABLE` — rewrites the build image to a PRE-PULLED local
# SIF under `$SWE_ROLLOUT_SIF_DIR` (`apptainer build --sandbox <tmp> <local.sif>`
# works offline). Every other invocation (exec, …) passes through unchanged.
set -euo pipefail
# Scratch root holding the pre-pulled SIFs (parent of the repo root on
# the cluster); override SCRATCH_ROOT or SWE_ROLLOUT_SIF_DIR for another layout.
SCRATCH_ROOT=${SCRATCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}
SIFDIR=${SWE_ROLLOUT_SIF_DIR:-$SCRATCH_ROOT/swebench-rollout-sifs}
APP=${SWE_APPTAINER_BIN:-/usr/bin/apptainer}
out=()
for a in "$@"; do
  case "$a" in
    docker://*swebench/sweb.eval.x86_64.*:latest)
      dc=$(printf '%s' "$a" | sed -E 's#.*sweb\.eval\.x86_64\.([^:]+):latest$#\1#')
      sif="$SIFDIR/sweb.eval.x86_64.${dc}.sif"
      if [[ -f "$sif" ]]; then
        a="$sif"
      else
        echo "swe_singularity_shim: no local SIF for '$dc' at $sif — an offline build will fail (pre-pull it on a network node)." >&2
      fi
      ;;
  esac
  out+=("$a")
done
exec "$APP" "${out[@]}"
