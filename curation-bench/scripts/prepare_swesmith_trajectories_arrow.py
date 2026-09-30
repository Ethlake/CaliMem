#!/usr/bin/env python
"""Build SWE-bench/SWE-smith-trajectories (`ticks` split) into an HF Arrow pool.

Source: ``SWE-bench/SWE-smith-trajectories``, split **``ticks``** (~25.8k rows).
Each row is one full SWE-agent *rollout*: ``messages`` is a JSON **string** of a
``system``/``user``/``assistant`` chat log whose assistant turns embed bash
actions as triple-backtick fenced blocks (the format mini-SWE-agent parses).
Other columns: ``instance_id``, ``resolved`` (bool), ``model``, ``traj_id``,
``patch`` (unified diff).

We parse ``messages`` into the swe domain's required ``messages`` column (an
actual list of ``{role, content}``, self-describing like the text/code pools) and
keep ``instance_id / resolved / model / traj_id`` provenance so a future
non-random baseline (resolved-only, per-repo balance, …) is a drop-in. ``patch``
is dropped from the pool (large, unused by SFT; recover from HF if needed).

The curation budget is 5K, and the full ticks split is small (~1.4 GB), so the
default builds the **full** split; ``--max-rows N`` caps it and ``--smoke-rows N``
builds a tiny shuffled smoke pool (streamed, so it pulls only what it needs).

Run INSIDE the SIF (the vendor venvs' python is the container interpreter):
  apptainer exec --nv --bind "$SCRATCH_ROOT:$SCRATCH_ROOT" \\
    "$SIF" bash -lc "$TRAIN_VENV/bin/python prepare_swesmith_trajectories_arrow.py [...]"
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path

from datasets import Dataset, load_dataset

# Repo root; override with DATA_AGENT_ROOT. Anchors the on-disk output default.
_REPO_ROOT = Path(os.environ.get("DATA_AGENT_ROOT") or Path(__file__).resolve().parents[2])

HF_DATASET = "SWE-bench/SWE-smith-trajectories"
SPLIT = "ticks"
KEEP_PROVENANCE = ["instance_id", "resolved", "model", "traj_id"]

DEFAULT_OUT = _REPO_ROOT / "artifacts/curation-bench/local_data/swesmith_trajectories_ticks_arrow"


def _to_row(ex: dict) -> dict:
    raw = ex.get("messages")
    msgs = json.loads(raw) if isinstance(raw, str) else (raw or [])
    out = {
        "messages": [
            {"role": str(m["role"]), "content": str(m["content"])} for m in msgs
        ]
    }
    for col in KEEP_PROVENANCE:
        out[col] = ex.get(col)
    return out


def _open(source: str, streaming: bool):
    """Open the split from a local snapshot dir (data/ticks-*.parquet) or the Hub id."""
    local = Path(source)
    shards = sorted(str(q) for q in (local / "data").glob(f"{SPLIT}-*.parquet")) if local.is_dir() else []
    if shards:
        return load_dataset("parquet", data_files=shards, split="train", streaming=streaming)
    return load_dataset(source, split=SPLIT, streaming=streaming)


def build(out_dir: Path, max_rows: int, smoke_rows: int | None,
          source: str = HF_DATASET) -> None:
    cap = smoke_rows if smoke_rows is not None else (max_rows if max_rows > 0 else None)

    if smoke_rows is not None:
        print(f"streaming {source}:{SPLIT}, shuffled take {smoke_rows} rows")
        stream = _open(source, streaming=True)
        stream = stream.shuffle(seed=123, buffer_size=5_000)
        rows = [_to_row(ex) for ex in itertools.islice(stream, smoke_rows)]
        ds = Dataset.from_list(rows)
    else:
        print(f"loading {source}:{SPLIT}" + (f" (cap {cap})" if cap else " (full)"))
        raw = _open(source, streaming=False)
        if cap:
            raw = raw.select(range(min(cap, len(raw))))
        ds = raw.map(_to_row, remove_columns=raw.column_names, desc="parse messages")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_dir))

    n_resolved = sum(1 for r in ds["resolved"] if r)
    manifest = {
        "hf_dataset": HF_DATASET,
        "source": source,
        "split": SPLIT,
        "total_rows": len(ds),
        "columns": ds.column_names,
        "max_rows": max_rows,
        "smoke_rows": smoke_rows,
        "n_resolved": n_resolved,
        "messages_format": "list of {role, content}; assistant turns embed "
                           "triple-backtick bash actions (mini-SWE-agent `ticks`)",
    }
    manifest_path = out_dir.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"saved {len(ds)} rows ({n_resolved} resolved) -> {out_dir}")
    print(f"manifest -> {manifest_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--max-rows", type=int, default=0,
        help="Cap the pool at N rows (0 = full ticks split, ~25.8k). Default 0.",
    )
    ap.add_argument(
        "--smoke-rows", type=int, default=None,
        help="If set, build a tiny shuffled smoke pool of N rows instead.",
    )
    ap.add_argument(
        "--source", default=HF_DATASET,
        help="Local snapshot dir (with data/ticks-*.parquet) or a Hub id. "
             "Default: the Hub id (downloads).",
    )
    args = ap.parse_args()
    build(args.out, args.max_rows, args.smoke_rows, args.source)


if __name__ == "__main__":
    main()
