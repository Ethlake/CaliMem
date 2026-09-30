#!/usr/bin/env python
"""ncvar eval / validate entry — runs in the bio venv (pandas + sklearn + torch + transformers).

The curation-bench side (root venv) shells this script:

  validate --submission <dir> [--target-rows N]
      -> prints JSON {"ok": bool, "n_rows": int, "error": str|null}

  eval --model-path <dir> --data-dir <dir> --dataset <name> [--out <dir>]
      -> prints JSON {"results": {<metric>: float, ..., "reported_metric": str,
                                  "reported_metric_value": float, "score_valid": bool},
                      "error": str|null}

``eval`` reads <model-path>/model.pkl (a POINTER written by train_ncvar.py) and calls the
package's own ``run_baseline.run`` with ``data_dir`` pointing at --data-dir (the canonical
parquet WITH the hidden val split). The frozen model fits on the curated rows and scores the
``val`` split; we flatten the nested metric scalars and name the headline.

The package's own ``validate_curated`` (dtypes, immutable columns, composition floors) runs
inside ``run``; this script's ``validate`` adds only the harness-level checks that must fail
fast at submit time: readable, train-only, and the EXACT row budget.
"""
import argparse
import glob
import json
import math
import os
import pickle
import sys
from pathlib import Path

# CPU-only and thread cap -- MUST stay above the pandas/numpy/torch imports: BLAS, OpenMP,
# torch and CUDA all read these when the libraries load, and a later change is ignored.
#
# GPU: ncvar is a CPU-only domain (profiles/ncvar.yaml sets CUDA_VISIBLE_DEVICES: ""), but
# run_bench_stage_srun.sh treats that empty value as unset and falls back to GPU 4, so the
# compute container arrives with CUDA_VISIBLE_DEVICES=4 (seen in a live proteinvar request,
# 2026-09-13). On a shared box that card belongs to someone else. Assigned, not setdefault,
# because the container already carries the wrong value.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# Threads: the profile sets no cap and a profile env would not reach this container anyway
# (--cleanenv). Uncapped, every eval opens one BLAS thread per core on a 255-core box.
# setdefault, so an explicit env from the caller still wins.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS"):
    os.environ.setdefault(_v, "16")

# The vendored ncvar package (data/, models/, metrics/, configs/, run_baseline.py) lives next
# to this script under ncvar/; add it to the path so its top-level imports resolve.
_PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ncvar")
sys.path.insert(0, _PKG)

import pandas as pd  # noqa: E402

_REQUIRED = ("variant_id", "label", "split")


def _find_parquet(path, name=None):
    if os.path.isfile(path) and path.endswith(".parquet"):
        return path
    patterns = ([f"{name}.parquet"] if name else []) + ["*.parquet"]
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(path, pat)))
        if hits:
            return hits[0]
    sys.exit("ncvar_eval_entry: no .parquet found under " + str(path))


def _scalars(d):
    """Keep only JSON-safe scalar entries; coerce non-finite floats to None."""
    out = {}
    for k, v in dict(d).items():
        if isinstance(v, bool) or v is None or isinstance(v, str):
            out[k] = v
        elif isinstance(v, (int, float)):
            f = float(v)
            out[k] = f if math.isfinite(f) else None
    return out


def cmd_validate(args):
    out = {"ok": False, "n_rows": 0, "error": None}
    try:
        frame = pd.read_parquet(_find_parquet(args.submission))
        n = int(len(frame))
        out["n_rows"] = n
        missing = [c for c in _REQUIRED if c not in frame.columns]
        if missing:
            out["error"] = f"missing required column(s): {missing}"
        elif list(frame.index.names) != [None]:
            out["error"] = "curated parquet must have an unnamed index (write with index=False)"
        elif "split" in frame.columns and sorted(set(frame["split"].astype(str)) - {"train"}):
            out["error"] = "submission contains non-train rows (contamination boundary)"
        elif str(frame["variant_id"].dtype) == "category":
            out["error"] = "variant_id must not be a CategoricalDtype (category order survives the parquet round-trip)"
        elif args.target_rows and n != args.target_rows:
            out["error"] = f"submission has {n} rows, must equal target_rows={args.target_rows} (exact budget)"
        else:
            out["ok"] = True
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    print(json.dumps(out))


def cmd_eval(args):
    out = {"results": None, "error": None}
    try:
        with open(os.path.join(args.model_path, "model.pkl"), "rb") as f:
            ptr = pickle.load(f)
        from run_baseline import run

        result = run(
            args.dataset,
            ptr["model_name"],
            split="val",
            final=False,
            curated_path=Path(ptr["curated_path"]),
            seed=int(ptr.get("seed", 0)),
            device=None,
            data_dir=Path(args.data_dir),  # canonical parquet WITH the hidden val split
        )
        # Metric scalars are nested under result["metrics"]; lift them to the top level
        # alongside the top-level provenance scalars so the agent + backend read one flat dict.
        flat = _scalars(result)
        flat.update(_scalars(result.get("metrics") or {}))
        # The package reports curation accounting under result["curated"]; surface it flat too.
        flat.update({f"curated_{k}": v for k, v in _scalars(result.get("curated") or {}).items()})
        # Embedding-cache accounting — a non-zero cache_misses means the read-only mount lost
        # the pre-warmed cache and the run recomputed embeddings (see plan risk R1).
        emb = _scalars(result.get("embedding") or {})
        for k in ("cache_hits", "cache_misses"):
            if k in emb:
                flat[f"embedding_{k}"] = emb[k]
        reported = result.get("reported_metric")
        flat["reported_metric"] = reported
        flat["reported_metric_value"] = (result.get("metrics") or {}).get(reported)
        # ncvar also ships a scale-free companion metric; surface it by name.
        comparable = result.get("comparable_metric")
        if comparable:
            flat["comparable_metric"] = comparable
            flat["comparable_metric_value"] = (result.get("metrics") or {}).get(comparable)
        flat.setdefault("score_valid", bool(result.get("score_valid", True)))
        out["results"] = flat
    except Exception as e:  # noqa: BLE001
        import traceback
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-1500:]
    print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    pv = sub.add_parser("validate")
    pv.add_argument("--submission", required=True)
    pv.add_argument("--target-rows", type=int, default=0)  # 0 = no budget cap
    pe = sub.add_parser("eval")
    pe.add_argument("--model-path", required=True)
    pe.add_argument("--data-dir", required=True)
    pe.add_argument("--dataset", required=True)
    pe.add_argument("--out", default=None)
    args = ap.parse_args()
    (cmd_validate if args.mode == "validate" else cmd_eval)(args)


if __name__ == "__main__":
    main()
