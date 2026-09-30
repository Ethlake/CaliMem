#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
ARTIFACT_ROOT=${ARTIFACT_ROOT:-$(cd "$ROOT/.." && pwd)/artifacts}
LMUDATA_DIR=${LMUDATA_DIR:-$ARTIFACT_ROOT/cache/curation-bench/LMUData}
mkdir -p "$LMUDATA_DIR"

curl_args=(-fL)
if [[ "${ALLOW_INSECURE_SSL:-0}" == "1" ]]; then
    curl_args+=(-k)
fi

benchmarks=(
  HallusionBench
  LLaVABench
  MMBench
  MMMU_DEV_VAL
  MMStar
  MMVet
  MathVista_MINI
  OCRBench
)

for benchmark in "${benchmarks[@]}"; do
    out="$LMUDATA_DIR/${benchmark}.tsv"
    if [[ -s "$out" ]]; then
        printf 'exists: %s\n' "$out"
        continue
    fi
    tmp="${out}.part"
    rm -f "$tmp"
    printf 'download: %s\n' "$out"
    curl "${curl_args[@]}" -o "$tmp" "https://opencompass.openxlab.space/utils/VLMEval/${benchmark}.tsv" || \
      curl "${curl_args[@]}" -o "$tmp" "https://opencompass.openxlab.space/utils/benchmarks/MMBench/${benchmark}.tsv"
    mv "$tmp" "$out"
done

printf 'LMUData ready: %s\n' "$LMUDATA_DIR"
