#!/usr/bin/env python3
"""Convert LLaVA v1.5 mix665k JSON into the Arrow layout Curation-Bench expects."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import Dataset, Features, List, Value


IMAGE_TOKEN_RE = re.compile(r"(^|\n)\s*<image>\s*(\n|$)?")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-path", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--missing-image-policy",
        choices=("error", "skip", "text-only"),
        default="error",
        help=(
            "How to handle examples whose JSON image path is absent under "
            "--image-root. The default is to fail."
        ),
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap for small smoke datasets.",
    )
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


def source_subset(image_rel: str | None) -> str:
    if not image_rel:
        return "text_only"
    return image_rel.split("/", 1)[0]


def build_records(
    rows: list[dict[str, Any]],
    *,
    image_root: Path,
    missing_image_policy: str,
    max_rows: int | None,
    stats: Counter[str],
) -> list[dict[str, Any]]:
    emitted = 0
    missing: list[str] = []
    records: list[dict[str, Any]] = []

    for row in rows:
        image_rel = row.get("image")
        image_cell = None
        image_path = ""
        subset = source_subset(image_rel)

        if image_rel:
            candidate = image_root / str(image_rel)
            if candidate.exists():
                image_path = str(candidate)
                image_cell = {"path": image_path, "bytes": None}
                stats[f"kept_{subset}"] += 1
            elif missing_image_policy == "skip":
                stats[f"skipped_missing_{subset}"] += 1
                if len(missing) < 20:
                    missing.append(str(candidate))
                continue
            elif missing_image_policy == "text-only":
                stats[f"text_only_missing_{subset}"] += 1
                if len(missing) < 20:
                    missing.append(str(candidate))
            else:
                stats[f"missing_{subset}"] += 1
                if len(missing) < 20:
                    missing.append(str(candidate))
                continue
        else:
            stats["kept_text_only"] += 1

        records.append(
            {
                "images": image_cell,
                "texts": normalize_conversation(row.get("conversations")),
                "source_subset": subset,
                "original_id": str(row.get("id", "")),
                "image_path": image_path,
            }
        )
        emitted += 1
        if max_rows is not None and emitted >= max_rows:
            break

    if missing_image_policy == "error" and any(k.startswith("missing_") for k in stats):
        preview = "\n".join(missing)
        raise SystemExit(
            "missing image files; rerun after downloading all image pools or "
            "choose --missing-image-policy skip/text-only.\n"
            f"First missing paths:\n{preview}"
        )
    return records


def main() -> None:
    args = parse_args()
    json_path = args.json_path.expanduser().resolve()
    image_root = args.image_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"output exists, pass --overwrite to replace: {output_dir}")
        shutil.rmtree(output_dir)

    with json_path.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise SystemExit(f"expected top-level JSON list in {json_path}")

    stats: Counter[str] = Counter()
    features = Features(
        {
            "images": {"path": Value("string"), "bytes": Value("binary")},
            "texts": List({"user": Value("string"), "assistant": Value("string")}),
            "source_subset": Value("string"),
            "original_id": Value("string"),
            "image_path": Value("string"),
        }
    )
    records = build_records(
        rows,
        image_root=image_root,
        missing_image_policy=args.missing_image_policy,
        max_rows=args.max_rows,
        stats=stats,
    )
    dataset = Dataset.from_list(records, features=features)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_dir))

    manifest = {
        "json_path": str(json_path),
        "image_root": str(image_root),
        "output_dir": str(output_dir),
        "missing_image_policy": args.missing_image_policy,
        "max_rows": args.max_rows,
        "rows_in_json": len(rows),
        "rows_written": len(dataset),
        "stats": dict(sorted(stats.items())),
    }
    manifest_path = output_dir.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
