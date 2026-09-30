#!/usr/bin/env bash
# Provision the text-domain (LESS) evaluation data + metric caches into our own
# scratch, in the layout the vendored open-instruct eval (vendor/open-instruct-eval)
# expects. The compute-stage container binds only $SCRATCH_ROOT,
# so the data must live under our tree (not the group-shared GREATS dir).
#
# Reproduces what the 2026-06-18 text-domain bring-up did by hand:
#   - copy GREATS/data/eval -> local_data/less_eval
#   - BBH: vendored run_eval globs <dir>/bbh/*.json; GREATS ships test/ -> symlink
#   - TydiQA: vendored run_eval reads <dir>/tydiqa-goldp-v1.1-dev.json at root
#     -> symlink from dev/ (the 1-shot *train* split is still missing; see NOTE)
#   - pre-cache the `exact_match` (BBH) and `squad` (TydiQA) evaluate metrics
#     under HF_HOME/modules so offline compute nodes resolve them
#     (HF_EVALUATE_OFFLINE=1, set by tools/text_evaluation).
#
# NOTE: TydiQA is not yet runnable — the vendored version samples 1-shot from
# tydiqa-goldp-v1.1-train.json, which GREATS did not ship and whose public GCS
# URL now 403s. Provision that split (HF google-research-datasets/tydiqa goldp +
# convert to the GoldP json schema) before adding "TydiQA" to a task.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# Scratch root bound into the container (parent of the repo root on the cluster);
# override SCRATCH_ROOT for a different cluster layout.
SCRATCH_ROOT=${SCRATCH_ROOT:-$(cd "$ROOT/../.." && pwd)}
WS=$(cd "$ROOT/.." && pwd)
# LESS/GREATS eval data (external — provision it yourself from the GREATS repo
# and point LESS_EVAL_SRC at it). Default is a repo-local placeholder.
SRC=${LESS_EVAL_SRC:-$WS/artifacts/curation-bench/local_data/less_source/eval}
DEST=${LESS_EVAL_DEST:-$WS/artifacts/curation-bench/local_data/less_eval}
HFHOME=${HF_HOME:-$SCRATCH_ROOT/hf_home}
SIF=${SIF:-$WS/artifacts/cache/curation-bench/sif/curation-bench-codex.sif}
TRAIN_VENV=${TRAIN_VENV:-$WS/artifacts/cache/curation-bench/venvs/curation-train}

echo "== copy eval data =="
if [[ ! -d "$DEST" ]]; then
    [[ -d "$SRC" ]] || { echo "missing source eval data: $SRC" >&2; exit 1; }
    cp -r "$SRC" "$DEST"
fi

echo "== BBH layout (bbh/ -> test/) + cruft cleanup =="
find "$DEST/bbh/test" "$DEST/bbh/cot-prompts" \( -name '*.swp' -o -name 'README.md' -o -name '.DS_Store' \) -delete 2>/dev/null || true
ln -sfn test "$DEST/bbh/bbh"

echo "== TydiQA dev json at data_dir root =="
ln -sfn dev/tydiqa-goldp-v1.1-dev.json "$DEST/tydiqa/tydiqa-goldp-v1.1-dev.json"

# Cache evaluate metrics next to the eval data (NOT under HF_HOME): the stage
# container's `bash -lc` rewrites HF_HOME, so tools/text_evaluation pins
# HF_MODULES_CACHE to <eval_data_dir>/.hf_evaluate_modules instead.
MODCACHE="$DEST/.hf_evaluate_modules"
echo "== pre-cache evaluate metrics (exact_match, squad) into $MODCACHE =="
if [[ -f "$SIF" ]]; then
    mkdir -p "$MODCACHE"
    apptainer exec --cleanenv \
        --bind $SCRATCH_ROOT:$SCRATCH_ROOT \
        --env HF_MODULES_CACHE="$MODCACHE" \
        "$SIF" bash -lc "$TRAIN_VENV/bin/python -c '
import evaluate
for n in [\"exact_match\", \"squad\"]:
    print(\"cached:\", evaluate.load(n).name)
'"
else
    echo "  (SIF not found at $SIF — run the metric pre-cache manually)" >&2
fi

echo "done: $DEST"
