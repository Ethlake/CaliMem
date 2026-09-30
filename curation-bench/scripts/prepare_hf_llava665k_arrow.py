#!/usr/bin/env python3
"""Prepare a benchmark-ready LLaVA-665K Arrow dataset from Hugging Face."""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from datasets import Features, Image, List, Value, load_dataset


IMAGE_TOKEN_RE = re.compile(r"(^|\n)\s*<image>\s*(\n|$)?")
BBOX_RE = re.compile(r"\[\s*\d*\.?\d+\s*(?:,\s*\d*\.?\d+\s*){3}\]")
OCR_REF_RE = re.compile(r"reference ocr token", re.IGNORECASE)
SINGLE_WORD_RE = re.compile(r"single word or phrase", re.IGNORECASE)


def _joined_text(texts: list[dict[str, str]]) -> str:
    return "\n".join(f"{t.get('user', '')}\n{t.get('assistant', '')}" for t in texts)


# name -> (datasets feature, fn(texts) -> value). Order is the column order.
FEATURE_SPECS: dict[str, tuple[Any, Any]] = {
    "num_turns": (Value("int32"), lambda texts: len(texts)),
    "answer_chars": (Value("int32"), lambda texts: sum(len(t.get("assistant", "")) for t in texts)),
    "has_bbox": (Value("bool"), lambda texts: bool(BBOX_RE.search(_joined_text(texts)))),
    "has_ocr_ref": (Value("bool"), lambda texts: bool(OCR_REF_RE.search(_joined_text(texts)))),
    "is_single_word": (Value("bool"), lambda texts: bool(SINGLE_WORD_RE.search(_joined_text(texts)))),
}


def parse_features(spec: str) -> list[str]:
    spec = (spec or "none").strip().lower()
    if spec in {"", "none"}:
        return []
    if spec == "all":
        return list(FEATURE_SPECS)
    selected = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [s for s in selected if s not in FEATURE_SPECS]
    if unknown:
        raise SystemExit(f"unknown feature(s): {unknown}; choices: {sorted(FEATURE_SPECS)} or all/none")
    return selected


def load_source_map(path: Path) -> dict[str, str]:
    table = pq.read_table(path, columns=["id", "source"])
    return dict(zip(table.column("id").to_pylist(), table.column("source").to_pylist()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="csuhan/LLaVA-SFT-665K")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--num-proc", type=int, default=1)
    parser.add_argument("--from-existing-arrow", type=Path, default=None,
                        help="enrich an already-converted arrow (images/texts/original_id) "
                             "in place of re-downloading from HF; only appends new columns")
    parser.add_argument("--source-map", type=Path, default=None,
                        help="parquet id->source map; when set, adds a `source` column")
    parser.add_argument("--features", default="none",
                        help="feature columns to add: 'none', 'all', or comma list "
                             f"of {sorted(FEATURE_SPECS)} (requires --source-map)")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def clean_text(value: Any) -> str:
    text = str(value or "")
    text = IMAGE_TOKEN_RE.sub("\n", text)
    return text.strip()


def normalize_conversation(conversations: Any) -> list[dict[str, str]]:
    if not isinstance(conversations, list):
        return [{"user": clean_text(conversations), "assistant": ""}]

    turns: list[dict[str, str]] = []
    pending_user: str | None = None
    for message in conversations:
        if not isinstance(message, dict):
            if pending_user is None:
                pending_user = clean_text(message)
            continue

        role = str(message.get("from", message.get("role", ""))).lower()
        value = clean_text(message.get("value", message.get("content", "")))
        if role in {"human", "user"}:
            if pending_user is not None:
                turns.append({"user": pending_user, "assistant": ""})
            pending_user = value
        elif role in {"gpt", "assistant"}:
            turns.append({"user": pending_user or "", "assistant": value})
            pending_user = None
        else:
            if pending_user is None:
                pending_user = value
            else:
                turns.append({"user": pending_user, "assistant": value})
                pending_user = None

    if pending_user is not None:
        turns.append({"user": pending_user, "assistant": ""})
    return turns or [{"user": "", "assistant": ""}]


def convert_example(
    example: dict[str, Any],
    *,
    source_map: dict[str, str] | None,
    features: list[str],
) -> dict[str, Any]:
    texts = normalize_conversation(example.get("conversations"))
    out: dict[str, Any] = {
        "images": example["image"],
        "texts": texts,
        "original_id": str(example.get("id", "")),
    }
    if source_map is not None:
        rid = str(example.get("id", ""))
        try:
            out["source"] = source_map[rid]
        except KeyError as exc:
            raise SystemExit(f"id {rid!r} not found in source map; data drift?") from exc
    for name in features:
        out[name] = FEATURE_SPECS[name][1](texts)
    return out


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve() if args.cache_dir else None

    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"output exists, pass --overwrite to replace: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(cache_dir.parent / "hf_home"))
        os.environ.setdefault("HF_DATASETS_CACHE", str(cache_dir))

    selected_features = parse_features(args.features)
    if selected_features and args.source_map is None:
        raise SystemExit("--features requires --source-map")
    source_map = load_source_map(args.source_map.expanduser().resolve()) if args.source_map else None

    if args.from_existing_arrow is not None:
        # Append-only enrichment of a prior 3-column build. Avoids the 29 GB HF
        # re-download and re-encoding images; `source`/features are deterministic
        # functions of `original_id`/`texts`, which the existing arrow already has.
        from datasets import load_from_disk

        existing = load_from_disk(str(args.from_existing_arrow.expanduser().resolve()))
        required = {"images", "texts", "original_id"}
        missing = sorted(required - set(existing.column_names))
        if missing:
            raise SystemExit(f"existing arrow missing required columns: {missing}")
        rows_available = len(existing)
        converted = existing.select(range(min(args.max_rows, rows_available))) if args.max_rows else existing
        texts_col = converted["texts"]
        if source_map is not None:
            sources = []
            for rid in converted["original_id"]:
                try:
                    sources.append(source_map[str(rid)])
                except KeyError as exc:
                    raise SystemExit(f"id {rid!r} not found in source map; data drift?") from exc
            converted = converted.add_column("source", sources)
        for name in selected_features:
            fn = FEATURE_SPECS[name][1]
            converted = converted.add_column(name, [fn(t) for t in texts_col])
    else:
        ds = load_dataset(args.repo_id, split=args.split, cache_dir=str(cache_dir) if cache_dir else None)
        ds = ds.cast_column("image", Image(decode=False))
        rows_available = len(ds)
        if args.max_rows is not None:
            ds = ds.select(range(min(args.max_rows, rows_available)))

        feature_dict: dict[str, Any] = {
            "images": Image(decode=False),
            "texts": List({"user": Value("string"), "assistant": Value("string")}),
            "original_id": Value("string"),
        }
        if source_map is not None:
            feature_dict["source"] = Value("string")
        for name in selected_features:
            feature_dict[name] = FEATURE_SPECS[name][0]
        features = Features(feature_dict)

        converted = ds.map(
            functools.partial(convert_example, source_map=source_map, features=selected_features),
            remove_columns=ds.column_names,
            features=features,
            num_proc=max(1, args.num_proc),
            desc="Converting LLaVA rows",
        )

    converted.save_to_disk(str(output_dir))

    manifest = {
        "repo_id": args.repo_id,
        "split": args.split,
        "output_dir": str(output_dir),
        "cache_dir": str(cache_dir) if cache_dir else None,
        "from_existing_arrow": str(args.from_existing_arrow) if args.from_existing_arrow else None,
        "source_map": str(args.source_map) if args.source_map else None,
        "features": selected_features,
        "rows_available": rows_available,
        "rows_written": len(converted),
        "max_rows": args.max_rows,
        "columns": converted.column_names,
    }
    manifest_path = output_dir.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
