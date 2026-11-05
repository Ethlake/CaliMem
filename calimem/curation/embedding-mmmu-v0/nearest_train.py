#!/usr/bin/env python3
"""Retrieve training-pool rows nearest to chosen eval items, in the model's own
fused embedding space. A WORKING BASELINE you are meant to read and EDIT.

The harness precomputed one fused vector per example (a pooled LLaVA hidden state
over image+conversation) for the whole 615K pool and for all 8 eval sets, exposed
read-only at /data/embeddings/{pool,eval}/ as shards:
    emb_NNNNN.npy      float16 [n, 4096]   (row-aligned with...)
    meta_NNNNN.parquet  pool: row_index, original_id, source
                        eval: bench, row_index, eval_index

Idea: the rows the model gets WRONG point at a region of this space; training rows
near that region are the supervision most likely to help. So: pick target eval
items (a whole benchmark, and/or the specific failing items you found in the
prediction files), then return the pool rows closest to them.

These vectors are strongly anisotropic (a dominant shared direction makes raw
cosine pile up near 1.0), so we MEAN-CENTER before cosine. Whether centering is
enough, whether to whiten / standardize, which similarity/aggregation to use, and
whether nearness here actually predicts finetune transfer are all OPEN — edit
this script and test. It is yours.

Example:
    # 2000 pool rows nearest ALL of MMVet, OCR-ish sources only, deduped by image
    python nearest_train.py --bench MMVet --k 2000 --source ocr_vqa,textvqa --out sel.tsv
    # nearest to specific failing items (eval `index` values, one per line)
    python nearest_train.py --bench MathVista_MINI --targets-file wrong_idx.txt --k 1500

Output (--out, TSV): row_index<TAB>original_id<TAB>source<TAB>score, best first.
Your curate.py can read row_index (ds.select) or original_id.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embeddings-dir", default="/data/embeddings",
                   help="dir with pool/ and eval/ shard subdirs")
    p.add_argument("--bench", default=None, help="target eval benchmark (e.g. MMVet)")
    p.add_argument("--targets-file", default=None,
                   help="optional file of eval `index` values (one per line) to "
                        "restrict targets to specific (failing) items")
    p.add_argument("--k", type=int, default=2000, help="number of pool rows to return")
    p.add_argument("--source", default=None, help="comma list of sources to keep (e.g. coco,vg)")
    p.add_argument("--exclude-source", default=None, help="comma list of sources to drop")
    p.add_argument("--agg", choices=["max", "mean"], default="max",
                   help="score a pool row by max (default) or mean similarity to the targets")
    p.add_argument("--no-dedup", dest="dedup", default=True, action="store_false",
                   help="keep all rows per original_id (default: dedup, best row per image)")
    p.add_argument("--mean-cache", default="./.pool_mean.npy",
                   help="where to cache the pool mean (writable; default cwd)")
    p.add_argument("--out", default="nearest_train.tsv")
    return p.parse_args()


def shard_files(d: str) -> list[str]:
    fs = sorted(glob.glob(os.path.join(d, "emb_*.npy")))
    if not fs:
        raise SystemExit(f"no emb_*.npy shards under {d}")
    return fs


def load_meta(d: str) -> pd.DataFrame:
    return pd.concat([pq.read_table(f).to_pandas()
                      for f in sorted(glob.glob(os.path.join(d, "meta_*.parquet")))],
                     ignore_index=True)


def normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def pool_mean(pool_dir: str, cache: str) -> np.ndarray:
    if cache and os.path.exists(cache):
        return np.load(cache).astype(np.float32)
    s, n = None, 0
    for f in shard_files(pool_dir):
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


def main() -> None:
    args = parse_args()
    pool_dir = os.path.join(args.embeddings_dir, "pool")
    eval_dir = os.path.join(args.embeddings_dir, "eval")

    # 1) target eval rows -> query matrix
    ev = np.concatenate([np.load(f).astype(np.float32) for f in shard_files(eval_dir)], axis=0)
    em = load_meta(eval_dir)
    mask = np.ones(len(em), dtype=bool)
    if args.bench:
        mask &= (em["bench"] == args.bench).to_numpy()
    if args.targets_file:
        want = {ln.strip() for ln in open(args.targets_file) if ln.strip()}
        mask &= em["eval_index"].astype(str).isin(want).to_numpy()
    qrows = np.where(mask)[0]
    if len(qrows) == 0:
        raise SystemExit("no eval targets matched --bench/--targets-file")
    print(f"targets: {len(qrows)} eval items"
          + (f" from {args.bench}" if args.bench else ""), file=sys.stderr)

    mu = pool_mean(pool_dir, args.mean_cache)
    Q = normalize(ev[qrows] - mu)                       # [q, H], centered+normalized

    # 2) stream pool shards, score every pool row by agg similarity to the targets
    total = sum(int(np.load(f, mmap_mode="r").shape[0]) for f in shard_files(pool_dir))
    scores = np.full(total, -2.0, dtype=np.float32)
    off = 0
    for f in shard_files(pool_dir):
        P = np.load(f).astype(np.float32)
        Pn = normalize(P - mu)
        sims = Pn @ Q.T                                 # [n, q]
        agg = sims.max(1) if args.agg == "max" else sims.mean(1)
        scores[off:off + len(P)] = agg
        off += len(P)

    # 3) rank: source filter -> dedup by original_id (keep best row per id) -> top-k
    pm = load_meta(pool_dir)
    pm["score"] = scores
    if args.source:
        keep = set(args.source.split(","))
        pm = pm[pm["source"].isin(keep)]
    if args.exclude_source:
        drop = set(args.exclude_source.split(","))
        pm = pm[~pm["source"].isin(drop)]
    pm = pm.sort_values("score", ascending=False)
    if args.dedup:
        pm = pm.drop_duplicates("original_id", keep="first")
    sel = pm.head(args.k)

    sel[["row_index", "original_id", "source", "score"]].to_csv(args.out, sep="\t", index=False)
    print(f"wrote {len(sel)} rows -> {args.out}", file=sys.stderr)
    print("source breakdown:\n" + sel["source"].value_counts().to_string(), file=sys.stderr)
    print("score range: %.3f .. %.3f" % (float(sel["score"].min()), float(sel["score"].max())),
          file=sys.stderr)


if __name__ == "__main__":
    main()
