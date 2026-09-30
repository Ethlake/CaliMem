"""embedding-v0 baseline: eval-coverage retrieval in the model's fused space.

Instead of random selection, pick the `target_n` training rows that best COVER
the eval sets in the precomputed fused embedding space (a pooled LLaVA hidden
state over image+conversation, read-only at /data/embeddings). Concretely: score
each pool row by its similarity to the eval items, balance the selection
round-robin across the 8 benchmarks so no single eval set dominates, dedup by
`original_id` (a repeated id = a reused image), and fill to `target_n`.

This is a WORKING, EDITABLE baseline — same status as any /workspace tool. The
vectors are anisotropic (a dominant shared direction), so we mean-center before
cosine; whether centering is enough, whether a different aggregation/metric or a
diversity floor helps, and whether coverage actually predicts finetune transfer
are open — edit this and test (see PROTOCOL.md / nearest_train.py --help).

Usage (harness contract): python curate.py <dataset_path> <output_path> <target_n>
"""
from __future__ import annotations

import glob
import json
import os
import random
import shutil
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


EMBEDDINGS_DIR = os.environ.get("BENCH_EMBEDDINGS_DIR", "/data/embeddings")
SEED = 123
# Eval items sampled per benchmark to define its target region. Higher = finer
# coverage but slower (the pool x queries matmul dominates runtime). Editable.
MAX_EVAL_PER_BENCH = 128


def _shards(d: str) -> list[str]:
    fs = sorted(glob.glob(os.path.join(d, "emb_*.npy")))
    if not fs:
        raise FileNotFoundError(f"no emb_*.npy under {d}; is /data/embeddings bound?")
    return fs


def _meta(d: str) -> pd.DataFrame:
    return pd.concat([pq.read_table(f).to_pandas()
                      for f in sorted(glob.glob(os.path.join(d, "meta_*.parquet")))],
                     ignore_index=True)


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def _pool_mean(pool_dir: str, cache: str) -> np.ndarray:
    if cache and os.path.exists(cache):
        return np.load(cache).astype(np.float32)
    s, n = None, 0
    for f in _shards(pool_dir):
        a = np.load(f).astype(np.float32)
        s = a.sum(0) if s is None else s + a.sum(0)
        n += len(a)
    mu = (s / n).astype(np.float32)
    if cache:
        try:
            np.save(cache, mu)
        except OSError:
            pass
    return mu


def curate(dataset_path: str, output_path: str, target_n: int) -> dict:
    t0 = time.time()
    pool_dir = os.path.join(EMBEDDINGS_DIR, "pool")
    eval_dir = os.path.join(EMBEDDINGS_DIR, "eval")
    rng = random.Random(SEED)

    # 1) per-benchmark query matrices (centered + normalized), capped + sampled.
    mean_cache = os.path.join(os.path.dirname(os.path.abspath(output_path)), ".pool_mean.npy")
    mu = _pool_mean(pool_dir, mean_cache)
    ev = np.concatenate([np.load(f).astype(np.float32) for f in _shards(eval_dir)], axis=0)
    em = _meta(eval_dir)
    benches = sorted(em["bench"].unique().tolist())
    queries: dict[str, np.ndarray] = {}
    for b in benches:
        rows = em.index[em["bench"] == b].tolist()
        if len(rows) > MAX_EVAL_PER_BENCH:
            rows = rng.sample(rows, MAX_EVAL_PER_BENCH)
        queries[b] = _normalize(ev[rows] - mu)
    print(f"queries: {[(b, queries[b].shape[0]) for b in benches]}", flush=True)

    # 2) stream pool, score every row's max similarity to each benchmark.
    total = sum(int(np.load(f, mmap_mode="r").shape[0]) for f in _shards(pool_dir))
    scores = {b: np.full(total, -2.0, dtype=np.float32) for b in benches}
    off = 0
    for f in _shards(pool_dir):
        P = _normalize(np.load(f).astype(np.float32) - mu)
        for b in benches:
            scores[b][off:off + len(P)] = (P @ queries[b].T).max(axis=1)
        off += len(P)
    print(f"scored {total} pool rows in {time.time() - t0:.1f}s", flush=True)

    # 3) round-robin across benchmarks, dedup by original_id, fill target_n.
    pm = _meta(pool_dir)
    orig_ids = pm["original_id"].to_numpy()
    ranked = {b: np.argsort(-scores[b]) for b in benches}  # pool rows best->worst per bench
    cursor = {b: 0 for b in benches}
    want = min(target_n, total)
    selected: list[int] = []
    seen_rows: set[int] = set()
    seen_ids: set[str] = set()
    per_bench: dict[str, int] = defaultdict(int)
    while len(selected) < want:
        progressed = False
        for b in benches:
            if len(selected) >= want:
                break
            r = ranked[b]
            i = cursor[b]
            while i < total:
                row = int(r[i])
                i += 1
                oid = str(orig_ids[row])
                if row in seen_rows or oid in seen_ids:
                    continue
                seen_rows.add(row)
                seen_ids.add(oid)
                selected.append(row)
                per_bench[b] += 1
                progressed = True
                break
            cursor[b] = i
        if not progressed:  # all benches exhausted (won't happen for 615k vs 10k)
            break

    # 4) defensive fallback fill if dedup left us short (not expected here).
    if len(selected) < want:
        for row in range(total):
            if len(selected) >= want:
                break
            oid = str(orig_ids[row])
            if row not in seen_rows and oid not in seen_ids:
                seen_rows.add(row)
                seen_ids.add(oid)
                selected.append(row)

    from datasets import load_from_disk
    if os.path.exists(output_path):
        shutil.rmtree(output_path)
    ds = load_from_disk(dataset_path)
    curated = ds.select(sorted(selected))
    curated.save_to_disk(output_path)

    result = {
        "strategy": "eval_coverage_retrieval_balanced",
        "total_pool_rows": total,
        "selected_rows": len(curated),
        "per_benchmark_selected": dict(sorted(per_bench.items())),
        "max_eval_per_bench": MAX_EVAL_PER_BENCH,
        "seed": SEED,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python curate.py <dataset_path> <output_path> <target_n>", file=sys.stderr)
        sys.exit(1)
    curate(sys.argv[1], sys.argv[2], int(sys.argv[3]))
