#!/usr/bin/env bash
# Provision the code-domain eval data into our scratch, in the layout the
# vendored code eval modules (vendor/open-instruct-eval/eval) expect. The
# compute-stage container binds only $SCRATCH_ROOT, so the data
# lives under our tree. Run from a node with network (login/visual).
#
# Layout produced under $DEST (the code profile's eval_data_dir):
#   codex_humaneval/{HumanEval.jsonl.gz,HumanEvalPlus-OriginFmt.jsonl.gz}  (Tier A)
#   mbpp/            (save_to_disk of evalplus/mbppplus test split)         (Tier A)
#   livecodebench/   (Tier B — package + problem cache; see note)
#   bigcodebench/    (Tier B — package + dataset cache; see note)
#
# Tier A (HumanEval/MBPP) runs offline, in-process functional-correctness on the
# standard eval stage. Tier B (LiveCodeBench/BigCodeBench) ships its own harness
# and is validated on a code-exec-capable node — this script lays out the dirs
# and documents the install; it does not download those heavy packages.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)        # curation-bench/
# Scratch root bound into the container (parent of the repo root on the cluster);
# override SCRATCH_ROOT for a different cluster layout.
SCRATCH_ROOT=${SCRATCH_ROOT:-$(cd "$ROOT/../.." && pwd)}
WS=$(cd "$ROOT/.." && pwd)                                   # repo root
DEST=${CODE_EVAL_DEST:-$WS/artifacts/curation-bench/local_data/code_eval}
SIF=${SIF:-$WS/artifacts/cache/curation-bench/sif/curation-bench-codex.sif}
TRAIN_VENV=${TRAIN_VENV:-$WS/artifacts/cache/curation-bench/venvs/curation-train}

mkdir -p "$DEST"

fetch() {  # fetch <subdir> <filename> <url>
  local sub="$1" fname="$2" url="$3"
  mkdir -p "$DEST/$sub"
  if [[ -f "$DEST/$sub/$fname" ]]; then echo "  have $sub/$fname"; return; fi
  echo "  download $sub/$fname"
  wget -q -O "$DEST/$sub/$fname" "$url"
}

echo "== HumanEval / HumanEval+ (Tier A, in-process code-exec) =="
fetch codex_humaneval HumanEval.jsonl.gz \
  "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"
fetch codex_humaneval HumanEvalPlus-OriginFmt.jsonl.gz \
  "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.9/HumanEvalPlus-OriginFmt.jsonl.gz"

echo "== MBPP (Tier A) — save evalplus/mbppplus test split to disk =="
MBPP_DIR="$DEST/mbpp"
if [[ -d "$MBPP_DIR/dataset_info.json" || -f "$MBPP_DIR/dataset_info.json" ]]; then
  echo "  have mbpp save_to_disk"
elif [[ -f "$SIF" ]]; then
  apptainer exec --cleanenv \
    --bind $SCRATCH_ROOT:$SCRATCH_ROOT \
    "$SIF" bash -lc "$TRAIN_VENV/bin/python -c '
from datasets import load_dataset
ds = load_dataset(\"evalplus/mbppplus\", split=\"test\")
ds.save_to_disk(\"$MBPP_DIR\")
print(\"saved mbppplus test:\", len(ds), \"->\", \"$MBPP_DIR\")
'" || echo "  (mbpp save failed — re-run before an offline MBPP eval)" >&2
else
  echo "  (SIF not found at $SIF — save evalplus/mbppplus test to $MBPP_DIR manually)" >&2
fi

echo "== LiveCodeBench / BigCodeBench (Tier B — execution deferred) =="
mkdir -p "$DEST/livecodebench" "$DEST/bigcodebench"
cat > "$DEST/livecodebench/README.txt" <<'EOF'
LiveCodeBench (Tier B). Validated on a code-exec-capable node, not the offline
Tier-A smoke. To enable:
  pip install livecodebench            # provides the lcb_runner package
  # cache the v4 problem set (HF: livecodebench/code_generation_lite) offline.
Then `eval.livecodebench.run_eval` drives `lcb_runner` and writes metrics.json.
EOF
cat > "$DEST/bigcodebench/README.txt" <<'EOF'
BigCodeBench (Tier B). Validated on a code-exec-capable node. Docker is
unavailable on the cluster — use the package's `--execution local` only inside the
Apptainer sandbox, or run the sandboxed backend on a capable node. To enable:
  pip install bigcodebench
  # cache the dataset (HF: bigcode/bigcodebench) offline.
Then `eval.bigcodebench.run_eval` drives `bigcodebench.evaluate` and writes
metrics.json.
EOF

echo "== done -> $DEST =="
ls -la "$DEST"
