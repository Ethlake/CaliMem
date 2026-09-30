#!/usr/bin/env bash
# Run build_llava665k_embeddings.py inside the curation-bench Apptainer image on
# the current Slurm allocation. All arguments are forwarded to the python script.
#
# Usage (inside an salloc/sbatch allocation, SLURM_JOB_ID set):
#   run_embed_stage_srun.sh --target pool --dataset-path <arrow> --output-dir <dir> \
#       --checkpoint <model> [--max-rows N] [--batch-size B] ...
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$SCRIPT_DIR/../.." && pwd)                      # curation-bench/
ARTIFACT_ROOT=${ARTIFACT_ROOT:-$(cd "$REPO/.." && pwd)/artifacts}
# Scratch root bound into the container (parent of the repo root on the cluster);
# override SCRATCH_ROOT for a different cluster layout.
SCRATCH_ROOT=${SCRATCH_ROOT:-$(cd "$ARTIFACT_ROOT/../.." && pwd)}
DATA_ROOT=${DATA_ROOT:-$ARTIFACT_ROOT/cache/curation-bench}
SIF=${SIF:-$DATA_ROOT/sif/curation-bench-codex.sif}
TRAIN_VENV=${TRAIN_VENV:-$DATA_ROOT/venvs/curation-train}
SCRATCH_BIND=${SCRATCH_BIND:-$SCRATCH_ROOT}
GPUS=${GPUS:-1}
CPUS_PER_TASK=${CPUS_PER_TASK:-4}

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "SLURM_JOB_ID not set; run inside salloc/sbatch." >&2
    exit 1
fi
if [[ ! -f "$SIF" ]]; then
    echo "missing SIF: $SIF" >&2
    exit 1
fi

EMBED_SCRIPT="$REPO/scripts/build_llava665k_embeddings.py"

export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$ARTIFACT_ROOT/cache/apptainer/cache}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-$ARTIFACT_ROOT/cache/apptainer/tmp}
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
# Local checkpoint + arrow only; never reach the hub from a compute node.
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TRANSFORMERS_OFFLINE=1
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_PYTHONUNBUFFERED=1

INNER="test -x '$TRAIN_VENV/bin/python'; nvidia-smi -L; \
'$TRAIN_VENV/bin/python' '$EMBED_SCRIPT'"
for a in "$@"; do INNER+=" $(printf '%q' "$a")"; done

srun --jobid "$SLURM_JOB_ID" --overlap \
     --nodes 1 --ntasks 1 --cpus-per-task "$CPUS_PER_TASK" --gres "gpu:$GPUS" \
     /usr/bin/apptainer exec --nv --cleanenv \
       --bind "$SCRATCH_BIND:$SCRATCH_BIND" \
       "$SIF" bash -lc "$INNER"
