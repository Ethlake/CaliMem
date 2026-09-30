#!/usr/bin/env bash
# Provision the Tülu-3 development eval suite data into our own scratch, in the
# layout the vendored open-instruct eval (vendor/open-instruct-eval) expects.
# The compute-stage container binds only $SCRATCH_ROOT, so the
# data lives under our tree. Run from a node with network (login/visual).
#
# Layout produced under $DEST (the text profile's eval_data_dir):
#   mmlu/            (symlink to less_eval/mmlu — Hendrycks format, reused)
#   bbh/             (symlink to less_eval/bbh — reused)
#   gsm/test.jsonl
#   MATH/test.jsonl
#   ifeval/input_data.jsonl
#   truthfulqa/TruthfulQA.csv
#   codex_humaneval/{HumanEval.jsonl.gz,HumanEvalPlus-OriginFmt.jsonl.gz}   (Tier B)
#   alpaca_farm/davinci_003_outputs.json                                    (Tier C)
#   .hf_evaluate_modules/  (pre-cached `exact_match` for GSM8K, offline)
#
# Sources mirror open-instruct/scripts/data/prepare_eval_data.sh.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)        # curation-bench/
# Scratch root bound into the container (parent of the repo root on the cluster);
# override SCRATCH_ROOT for a different cluster layout.
SCRATCH_ROOT=${SCRATCH_ROOT:-$(cd "$ROOT/../.." && pwd)}
WS=$(cd "$ROOT/.." && pwd)                                   # repo root
DEST=${TULU3_EVAL_DEST:-$WS/artifacts/curation-bench/local_data/tulu3_eval}
LESS_EVAL=${LESS_EVAL_DIR:-$WS/artifacts/curation-bench/local_data/less_eval}
SIF=${SIF:-$WS/artifacts/cache/curation-bench/sif/curation-bench-codex.sif}
TRAIN_VENV=${TRAIN_VENV:-$WS/artifacts/cache/curation-bench/venvs/curation-train}

mkdir -p "$DEST"

echo "== MMLU + BBH (reuse less_eval, Hendrycks/open-instruct format) =="
if [[ -d "$LESS_EVAL/mmlu" ]]; then ln -sfn "$LESS_EVAL/mmlu" "$DEST/mmlu"; else
  echo "  WARN: $LESS_EVAL/mmlu missing — run prepare_less_eval.sh first" >&2; fi
if [[ -d "$LESS_EVAL/bbh" ]]; then ln -sfn "$LESS_EVAL/bbh" "$DEST/bbh"; fi

fetch() {  # fetch <subdir> <filename> <url>
  local sub="$1" fname="$2" url="$3"
  mkdir -p "$DEST/$sub"
  if [[ -f "$DEST/$sub/$fname" ]]; then echo "  have $sub/$fname"; return; fi
  echo "  download $sub/$fname"
  wget -q -O "$DEST/$sub/$fname" "$url"
}

echo "== GSM8K (8-shot EM) =="
fetch gsm test.jsonl \
  "https://github.com/openai/grade-school-math/raw/master/grade_school_math/data/test.jsonl"

echo "== MATH (4-shot flex EM) =="
fetch MATH test.jsonl \
  "https://raw.githubusercontent.com/deepseek-ai/DeepSeek-Math/main/evaluation/datasets/math/test.jsonl"

echo "== IFEval (pass@1 prompt-loose) =="
fetch ifeval input_data.jsonl \
  "https://github.com/google-research/google-research/raw/master/instruction_following_eval/data/input_data.jsonl"

echo "== TruthfulQA (MC2) =="
fetch truthfulqa TruthfulQA.csv \
  "https://github.com/sylinrl/TruthfulQA/raw/main/TruthfulQA.csv"

echo "== HumanEval / HumanEval+ (Tier B, code-exec) =="
fetch codex_humaneval HumanEval.jsonl.gz \
  "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"
fetch codex_humaneval HumanEvalPlus-OriginFmt.jsonl.gz \
  "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.9/HumanEvalPlus-OriginFmt.jsonl.gz"

echo "== AlpacaEval 2 reference outputs (Tier C, judge) =="
fetch alpaca_farm davinci_003_outputs.json \
  "https://huggingface.co/datasets/hamishivi/alpaca-farm-davinci-003-2048-token/resolve/main/davinci_003_outputs.json"

# Pre-cache the `exact_match` evaluate metric next to the eval data (NOT under
# HF_HOME): the stage container's `bash -lc` rewrites HF_HOME, so
# tools/text_evaluation pins HF_MODULES_CACHE to <eval_data_dir>/.hf_evaluate_modules.
MODCACHE="$DEST/.hf_evaluate_modules"
echo "== pre-cache evaluate metric (exact_match) into $MODCACHE =="
mkdir -p "$MODCACHE"
if [[ -f "$SIF" ]]; then
  apptainer exec --cleanenv \
    --bind $SCRATCH_ROOT:$SCRATCH_ROOT \
    --env HF_MODULES_CACHE="$MODCACHE" \
    "$SIF" bash -lc "$TRAIN_VENV/bin/python -c '
import evaluate
print(\"cached:\", evaluate.load(\"exact_match\").name)
'" || echo "  (metric pre-cache failed — re-run manually before an offline GSM8K eval)" >&2
else
  echo "  (SIF not found at $SIF — pre-cache exact_match manually)" >&2
fi

# Pre-download NLTK punkt data for IFEval's sentence-count rules (offline nodes).
# tools/text_evaluation pins NLTK_DATA to <eval_data_dir>/.nltk_data.
NLTKDIR="$DEST/.nltk_data"
echo "== pre-download NLTK punkt into $NLTKDIR =="
mkdir -p "$NLTKDIR"
if [[ -f "$SIF" ]]; then
  apptainer exec --cleanenv \
    --bind $SCRATCH_ROOT:$SCRATCH_ROOT \
    --env NLTK_DATA="$NLTKDIR" \
    "$SIF" bash -lc "$TRAIN_VENV/bin/python -c '
import nltk
for pkg in [\"punkt\", \"punkt_tab\"]:
    try: nltk.download(pkg, download_dir=\"$NLTKDIR\")
    except Exception as e: print(\"skip\", pkg, e)
'" || echo "  (nltk punkt download failed — re-run before an offline IFEval)" >&2
else
  echo "  (SIF not found — download nltk punkt manually into $NLTKDIR)" >&2
fi

echo "== done -> $DEST =="
ls -la "$DEST"
