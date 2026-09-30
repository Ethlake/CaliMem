"""embedding-mmmu-v0 seed: MMMU-targeted retrieval in the model's fused space.

Tiny MMMU-dev variant of `embedding-v0`. Instead of round-robin coverage across 8
benchmarks, pick the `target_n` training rows whose precomputed fused LLaVA
embedding is most similar to the **MMMU_DEV_VAL** eval items — the one benchmark
this run is scored on. Score each pool row by its max centered-cosine similarity
to the MMMU query set, dedup by `original_id` (a repeated id = a reused image),
and keep the top `target_n`.

This is a WORKING, EDITABLE baseline (iter1's control) — same status as any
/workspace tool. The intended loop is to go further than whole-benchmark
coverage: read the per-question predictions, find the eval `index` values the
model gets WRONG, and retrieve pool rows near *those* with `nearest_train.py`
(`--bench MMMU_DEV_VAL --targets-file wrong_idx.txt`), then fold them in. The
vectors are anisotropic (a dominant shared direction), so we mean-center before
cosine; whether centering is enough, whether a different metric/aggregation or a
lexical similarity over the question text helps, and whether nearness predicts
finetune transfer are all OPEN — edit this and test (see PROTOCOL.md).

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

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


EMBEDDINGS_DIR = os.environ.get("BENCH_EMBEDDINGS_DIR", "/data/embeddings")
# The benchmark this run is scored on. Retrieval targets its eval embeddings.
TARGET_BENCH = "MMMU_DEV_VAL"
SEED = 123
# Eval items sampled to define the target region. MMMU_DEV_VAL has ~1050 embedded
# rows; cap for speed (the pool x queries matmul dominates runtime). Editable.
MAX_EVAL = 256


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

    # 1) MMMU query matrix (centered + normalized), capped + sampled.
    mean_cache = os.path.join(os.path.dirname(os.path.abspath(output_path)), ".pool_mean.npy")
    mu = _pool_mean(pool_dir, mean_cache)
    ev = np.concatenate([np.load(f).astype(np.float32) for f in _shards(eval_dir)], axis=0)
    em = _meta(eval_dir)
    rows = em.index[em["bench"] == TARGET_BENCH].tolist()
    if not rows:
        raise SystemExit(f"no {TARGET_BENCH} rows in eval embeddings meta")
    if len(rows) > MAX_EVAL:
        rows = rng.sample(rows, MAX_EVAL)
    Q = _normalize(ev[rows] - mu)
    print(f"query: {len(rows)} {TARGET_BENCH} eval items", flush=True)

    # 2) stream pool, score every row's max similarity to the MMMU query set.
    total = sum(int(np.load(f, mmap_mode="r").shape[0]) for f in _shards(pool_dir))
    scores = np.full(total, -2.0, dtype=np.float32)
    off = 0
    for f in _shards(pool_dir):
        P = _normalize(np.load(f).astype(np.float32) - mu)
        scores[off:off + len(P)] = (P @ Q.T).max(axis=1)
        off += len(P)
    print(f"scored {total} pool rows in {time.time() - t0:.1f}s", flush=True)

    # 3) rank best->worst, dedup by original_id, take top target_n.
    pm = _meta(pool_dir)
    orig_ids = pm["original_id"].to_numpy()
    order = np.argsort(-scores)
    want = min(target_n, total)
    selected: list[int] = []
    seen_ids: set[str] = set()
    for row in order:
        if len(selected) >= want:
            break
        oid = str(orig_ids[row])
        if oid in seen_ids:
            continue
        seen_ids.add(oid)
        selected.append(int(row))

    if len(selected) != want:
        raise RuntimeError(
            f"selected {len(selected)} rows after dedup, expected {want} "
            f"(pool {total}); cannot satisfy target_n"
        )

    from datasets import load_from_disk
    if os.path.exists(output_path):
        shutil.rmtree(output_path)
    ds = load_from_disk(dataset_path)
    curated = ds.select(sorted(selected))
    curated.save_to_disk(output_path)

    result = {
        "strategy": "mmmu_eval_retrieval",
        "target_bench": TARGET_BENCH,
        "total_pool_rows": total,
        "selected_rows": len(curated),
        "max_eval": MAX_EVAL,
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
