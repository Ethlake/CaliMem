"""curate.py — bucketed OCR/numeric/spatial selection seed (v2).

This is the *initial* curation script the agent starts iter1 from when a suite is
launched with `--initial-curate curate-v2.py`. It is a faithful port of the
strategy discovered at iter002 of run 20260615T200510_472962_codex, which beat
both the pre-init baseline and a random 10k seed on the 8-benchmark judged task.

Strategy in one line: pick rows whose conversations exercise capabilities the
eval suite rewards — OCR reading, exact numeric answers, and spatial/diagram
reasoning — filling fixed per-capability quotas before topping up with
otherwise information-dense ("general") rows.

Contract (do not change — the harness calls this verbatim):
    python curate.py <dataset_path> <output_path> <target_n>
  - <dataset_path>: a `datasets.load_from_disk` directory with columns `texts`
    (list of {"user", "assistant"} turns) and, optionally, `original_id`.
  - Writes the curated subset to <output_path> via `save_to_disk`.
  - Prints a JSON summary dict to stdout.

Determinism: fixed SEED + stable sort keys (ties broken by `original_id`, else
row index) make selection reproducible across runs.

Tuning hints for the agent: the regexes and QUOTAS below are the main levers.
Quotas currently assume target_n == 10000 (asserted); rebalance them, refine the
feature regexes, or add buckets to adapt the capability mix.
"""

from __future__ import annotations

import json
import re
import sys
import time
from typing import Dict, Iterable, List, Tuple

from datasets import load_from_disk


SEED = 123
BATCH_SIZE = 2048

# --- Feature detectors (matched per conversation turn) ------------------------
# OCR_TOKEN_MARKER: dataset-injected marker on turns grounded in OCR text.
OCR_TOKEN_MARKER = "Reference OCR token:"
# OCR_EXACT_RE: questions that ask to read text verbatim from the image.
OCR_EXACT_RE = re.compile(
    r"(what is written|what does .* say|what word(?:s)?|what letters|what number is on|what is the text|read the)",
    re.IGNORECASE,
)
# NUMERIC_Q_RE + NUMERIC_ANS_RE: a question asking for a quantity whose answer is
# a bare number/quantity — a proxy for exact-answer math/counting items.
NUMERIC_Q_RE = re.compile(
    r"\b(how many|what number|what is the number|how much|what is the total|what is the price|what time|"
    r"what is the cost|what is the score|what is the measurement|what is the value|what is the temperature)\b",
    re.IGNORECASE,
)
NUMERIC_ANS_RE = re.compile(r"^\s*[$+-]?(?:\d+(?:[.,/]\d+)?|\d+(?:\.\d+)?)\s*%?\s*$")
# SPATIAL_RE / DIAGRAM_RE: relational-reasoning and chart/diagram cues, used to
# qualify rows for the "general" (information-dense) bucket.
SPATIAL_RE = re.compile(
    r"\b(left|right|top|bottom|above|below|behind|in front of|next to|between|under|over|inside|outside|"
    r"position|location|where is|where are)\b",
    re.IGNORECASE,
)
DIAGRAM_RE = re.compile(r"\b(chart|graph|plot|diagram|map|blueprint|schematic|equation|formula)\b", re.IGNORECASE)

# Per-bucket budget. Sum of the first three is 7000; "general" fills the rest.
# These values assume target_n == 10000 (asserted in curate()).
QUOTAS = {
    "ocr_token": 1000,
    "ocr_exact": 2500,
    "numeric_exact": 3500,
    "general": 3000,
}


# (n_turns, ocr_token, ocr_exact, numeric_exact, spatial, diagram) counts per row.
Feature = Tuple[int, int, int, int, int, int]
# (sort_key_tuple, row_index) — sorted ascending, so negate counts to rank desc.
Candidate = Tuple[Tuple[int, ...], int]


def analyze_row(texts: List[Dict[str, str]]) -> Feature:
    """Count capability-relevant turns in one conversation."""
    n_turns = len(texts)
    ocr_token_turns = 0
    ocr_exact_turns = 0
    numeric_exact_turns = 0
    spatial_turns = 0
    diagram_turns = 0

    for turn in texts:
        question = turn.get("user", "")
        answer = turn.get("assistant", "").strip()

        if OCR_TOKEN_MARKER in question:
            ocr_token_turns += 1
        if OCR_EXACT_RE.search(question):
            ocr_exact_turns += 1
        if NUMERIC_Q_RE.search(question) and NUMERIC_ANS_RE.match(answer):
            numeric_exact_turns += 1
        if SPATIAL_RE.search(question):
            spatial_turns += 1
        if DIAGRAM_RE.search(question):
            diagram_turns += 1

    return (
        n_turns,
        ocr_token_turns,
        ocr_exact_turns,
        numeric_exact_turns,
        spatial_turns,
        diagram_turns,
    )


def progress(processed: int, total: int, started_at: float) -> None:
    elapsed = time.time() - started_at
    rate = processed / elapsed if elapsed > 0 else 0.0
    remaining = total - processed
    eta = remaining / rate if rate > 0 else 0.0
    print(
        f"Scanned {processed}/{total} rows "
        f"({processed / total:.1%}) in {elapsed:.1f}s, ETA {eta:.1f}s"
    )


def stable_id(raw_id: object, fallback: int) -> int:
    """Tie-break key: the dataset's original_id when integer-castable, else index."""
    try:
        return int(raw_id)
    except (TypeError, ValueError):
        return fallback


def add_candidates(
    idx: int,
    sort_id: int,
    feat: Feature,
    ocr_token_rows: List[Candidate],
    ocr_exact_rows: List[Candidate],
    numeric_exact_rows: List[Candidate],
    general_rows: List[Candidate],
    feature_by_index: Dict[int, Feature],
) -> None:
    """Route a row into every bucket it qualifies for, with a bucket-specific
    sort key (most relevant first). A row may land in multiple buckets;
    de-duplication happens at selection time."""
    n_turns, ocr_token_turns, ocr_exact_turns, numeric_exact_turns, spatial_turns, diagram_turns = feat

    is_candidate = False
    if ocr_token_turns > 0:
        ocr_token_rows.append(
            ((-n_turns, -ocr_exact_turns, -numeric_exact_turns, -spatial_turns, -diagram_turns, sort_id), idx)
        )
        is_candidate = True
    if ocr_exact_turns > 0:
        ocr_exact_rows.append(
            ((-ocr_exact_turns, -n_turns, -numeric_exact_turns, -spatial_turns, -diagram_turns, sort_id), idx)
        )
        is_candidate = True
    if numeric_exact_turns > 0:
        numeric_exact_rows.append(
            ((-numeric_exact_turns, -n_turns, -ocr_exact_turns, -diagram_turns, -spatial_turns, sort_id), idx)
        )
        is_candidate = True
    # "general" = information-dense rows: long conversations, multi-spatial, or
    # any diagram/chart turn.
    if n_turns >= 10 or spatial_turns >= 2 or diagram_turns > 0:
        general_rows.append(
            ((-diagram_turns, -spatial_turns, -n_turns, -numeric_exact_turns, -ocr_exact_turns, sort_id), idx)
        )
        is_candidate = True

    if is_candidate:
        feature_by_index[idx] = feat


def take_rows(
    label: str,
    quota: int,
    ranked_rows: Iterable[Candidate],
    selected: List[int],
    selected_set: set[int],
) -> int:
    """Take up to `quota` highest-ranked rows from a bucket, skipping any row
    already selected by an earlier (higher-priority) bucket."""
    taken = 0
    for _, idx in sorted(ranked_rows):
        if idx in selected_set:
            continue
        selected.append(idx)
        selected_set.add(idx)
        taken += 1
        if taken >= quota:
            break
    print(f"Bucket {label}: requested {quota}, took {taken}")
    return taken


def curate(dataset_path: str, output_path: str, target_n: int) -> dict:
    # Quotas are tuned for the 10k-row task; fail loudly rather than mis-budget.
    assert target_n == 10000, (
        f"curate-v2 quotas assume target_n == 10000, got {target_n}; "
        "rescale QUOTAS before using a different budget."
    )

    t0 = time.time()
    ds = load_from_disk(dataset_path)
    total = ds.num_rows
    print(f"Loaded dataset with {total} rows and columns {ds.column_names}")

    ocr_token_rows: List[Candidate] = []
    ocr_exact_rows: List[Candidate] = []
    numeric_exact_rows: List[Candidate] = []
    general_rows: List[Candidate] = []
    feature_by_index: Dict[int, Feature] = {}

    # Single batched pass over the dataset; features are derived from raw `texts`.
    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        batch = ds[start:end]
        texts_batch = batch["texts"]
        original_ids = batch.get("original_id", [None] * len(texts_batch))
        for offset, texts in enumerate(texts_batch):
            idx = start + offset
            sort_id = stable_id(original_ids[offset], idx)
            feat = analyze_row(texts)
            add_candidates(
                idx,
                sort_id,
                feat,
                ocr_token_rows,
                ocr_exact_rows,
                numeric_exact_rows,
                general_rows,
                feature_by_index,
            )
        processed = end
        if processed % 50000 == 0 or processed == total:
            progress(processed, total, t0)

    print(
        "Candidate rows:",
        json.dumps(
            {
                "ocr_token": len(ocr_token_rows),
                "ocr_exact": len(ocr_exact_rows),
                "numeric_exact": len(numeric_exact_rows),
                "general": len(general_rows),
            },
            indent=2,
        ),
    )

    # Fill buckets in priority order; "general" absorbs whatever budget remains.
    selected: List[int] = []
    selected_set: set[int] = set()
    take_rows("ocr_token", QUOTAS["ocr_token"], ocr_token_rows, selected, selected_set)
    take_rows("ocr_exact", QUOTAS["ocr_exact"], ocr_exact_rows, selected, selected_set)
    take_rows("numeric_exact", QUOTAS["numeric_exact"], numeric_exact_rows, selected, selected_set)
    remaining = target_n - len(selected)
    take_rows("general", remaining, general_rows, selected, selected_set)

    if len(selected) < target_n:
        raise RuntimeError(f"Could not fill target rows: selected {len(selected)} / {target_n}")

    selected = sorted(selected[:target_n])
    selected_turns = sum(feature_by_index[idx][0] for idx in selected if idx in feature_by_index)
    selected_ocr_token = sum(1 for idx in selected if idx in feature_by_index and feature_by_index[idx][1] > 0)
    selected_ocr_exact = sum(1 for idx in selected if idx in feature_by_index and feature_by_index[idx][2] > 0)
    selected_numeric = sum(1 for idx in selected if idx in feature_by_index and feature_by_index[idx][3] > 0)
    selected_spatial = sum(1 for idx in selected if idx in feature_by_index and feature_by_index[idx][4] >= 2)
    print(
        f"Selected {len(selected)} rows with approx {selected_turns} QA pairs; "
        f"ocr_token_rows={selected_ocr_token}, ocr_exact_rows={selected_ocr_exact}, "
        f"numeric_exact_rows={selected_numeric}, spatial_rich_rows={selected_spatial}"
    )

    t1 = time.time()
    curated = ds.select(selected)
    curated.save_to_disk(output_path)
    print(f"Dataset saved in {time.time() - t1:.1f}s")

    return {
        "strategy": "v2 bucketed ocr+numeric exact, high-turn spatial fill (from 20260615T200510 iter002)",
        "total_rows": total,
        "selected_rows": len(curated),
        "approx_selected_qa_pairs": selected_turns,
        "selected_ocr_token_rows": selected_ocr_token,
        "selected_ocr_exact_rows": selected_ocr_exact,
        "selected_numeric_exact_rows": selected_numeric,
        "selected_spatial_rich_rows": selected_spatial,
        "seed": SEED,
    }


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python curate.py <dataset_path> <output_path> <target_n>", file=sys.stderr)
        sys.exit(1)
    result = curate(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    print(json.dumps(result, indent=2))
