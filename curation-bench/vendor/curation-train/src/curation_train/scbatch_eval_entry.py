#!/usr/bin/env python
"""scbatch eval / validate entry — runs in the scpert-native venv (anndata + sklearn + torch).

The curation-bench side (root venv, no anndata) shells this script:

  validate --submission <dir>
      -> prints JSON {"ok": bool, "n_obs": int, "error": str|null}

  eval --model-path <dir> --data-dir <dir> --dataset <name> [--out <dir>]
      -> prints JSON {"results": {<metric>: float, ..., "reported_metric": str,
                                  "reported_metric_value": float, "score_valid": bool},
                      "error": str|null}

`eval` reads <model-path>/model.pkl (a POINTER written by train_scbatch.py: the curated
train pool path + dataset/model/features/seed), points the vendored package's data loader at
--data-dir (the canonical file WITH the hidden val split), and calls the package's own
``run_baseline.run_one`` inductively on the ``val`` split. The frozen integrator fits on the
curated cells and scores val; we flatten the scalar metrics and name the headline.
"""
import argparse
import glob
import json
import math
import os
import pickle
import sys
from pathlib import Path

# Thread cap -- MUST stay above the anndata/numpy import, since the BLAS and OpenMP pools
# are sized when those libraries load and an env set afterwards is ignored.
#
# The scIB scorer otherwise opens one thread per core (255 here). On a shared box a heavy
# cell (cvae, mmd) then makes no progress at all: ~200 of its threads spin in userspace at
# OpenMP barriers while the one thread doing work is starved. Measured 2026-09-09 on
# mmd/pancreas, same box, same moment:
#     unlimited + OMP_WAIT_POLICY=PASSIVE -> did not finish in 1500 s
#     OMP_NUM_THREADS=32                  -> finished, 1442 s and 1358 s
# PASSIVE alone does NOT rescue it: the thread COUNT is the problem, not the wait policy.
#
# Safe for the score because this eval is bit-deterministic at a fixed thread count --
# overall_score 0.803602246545 reproduced to 12 decimals across three runs on two days
# under very different load. But the count IS an input to the score (randomized-SVD PCA
# and k-means reduce in thread-dependent float order; 8 vs 32 moves overall_score by
# +0.0023, the size of a real plain-vs-calimem effect), so it must never change mid-cell:
# both arms of a cell have to run under one setting. setdefault, so an explicit env
# from the caller still wins.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS"):
    os.environ.setdefault(_v, "32")
# GPU: the profile sets CUDA_VISIBLE_DEVICES: "", but run_bench_stage_srun.sh treats that empty
# value as unset and falls back to GPU 4 (seen 2026-09-13). Assigned, not setdefault, because
# the container already carries the wrong value.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# The vendored scbatch package (data/, models/, metrics/, run_baseline.py) lives next to this
# script under scbatch/; add it to the path so its top-level imports resolve, as scpert does.
_PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scbatch")
sys.path.insert(0, _PKG)

import anndata as ad  # noqa: E402

HEADLINE = "overall_score"


def _find_h5ad(path, name=None):
    if os.path.isfile(path) and path.endswith(".h5ad"):
        return path
    patterns = ([f"{name}.h5ad"] if name else []) + ["*.h5ad"]
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(path, pat)))
        if hits:
            return hits[0]
    sys.exit(f"scbatch_eval_entry: no .h5ad found under {path}")


def _scalars(d):
    """Keep only JSON-safe scalar entries (drop arrays / nested dicts / lists); coerce
    non-finite floats to None so the metric table is clean for the agent."""
    out = {}
    for k, v in dict(d).items():
        if isinstance(v, bool) or v is None or isinstance(v, str):
            out[k] = v
        elif isinstance(v, (int, float)):
            f = float(v)
            out[k] = f if math.isfinite(f) else None
    return out


def cmd_validate(args):
    out = {"ok": False, "n_obs": 0, "error": None}
    try:
        adata = ad.read_h5ad(_find_h5ad(args.submission))
        n = int(adata.n_obs)
        out["n_obs"] = n
        missing = [c for c in ("batch", "cell_type") if c not in adata.obs]
        if missing:
            out["error"] = f"missing required obs column(s): {missing}"
        elif "split" in adata.obs and set(adata.obs["split"].astype(str)) - {"train"}:
            out["error"] = "submission contains non-train cells (contamination boundary)"
        elif args.target_rows and n != args.target_rows:
            out["error"] = f"submission has {n} cells, must equal target_rows={args.target_rows} (exact budget)"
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
        # Point the vendored loader at the canonical file WITH the hidden val split.
        import data.load as dl
        dl.DATA_DIR = Path(args.data_dir)
        from run_baseline import run_one

        scores = run_one(
            args.dataset,
            ptr["model_name"],
            split="val",
            curated_path=Path(ptr["curated_path"]),
            features=ptr.get("features", "default"),
            seed=int(ptr.get("seed", 0)),
            final=False,
            mode="inductive",
            device=None,
        )
        flat = _scalars(scores)
        flat["reported_metric"] = HEADLINE
        flat["reported_metric_value"] = flat.get(HEADLINE)
        flat.setdefault("score_valid", True)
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
