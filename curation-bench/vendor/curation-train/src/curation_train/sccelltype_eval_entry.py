#!/usr/bin/env python
"""sccelltype eval / validate entry — runs in the scpert-native venv (anndata + sklearn + torch).

The curation-bench side (root venv, no anndata) shells this script:

  validate --submission <dir>
      -> prints JSON {"ok": bool, "n_obs": int, "error": str|null}

  eval --model-path <dir> --data-dir <dir> --dataset <name> [--out <dir>]
      -> prints JSON {"results": {<metric>: float, ..., "reported_metric": str,
                                  "reported_metric_value": float, "score_valid": bool},
                      "error": str|null}

`eval` reads <model-path>/model.pkl (a POINTER written by train_sccelltype.py: the curated
train pool path + dataset/model/features/seed) and calls the package's own
``run_baseline.run`` with ``data_dir`` pointing at --data-dir (the canonical file WITH the
hidden val split). The frozen classifier trains on the curated cells and scores the ``val``
split; we flatten the nested metric scalars and name the headline (``reported_metric`` is
``macro_f1`` for the closed-set tasks, ``known_macro_f1`` for the open-set task on val).
"""
import argparse
import glob
import json
import math
import os
import pickle
import sys
from pathlib import Path

# CPU-only and thread cap -- MUST stay above the anndata/numpy/torch imports: BLAS, OpenMP,
# torch and CUDA all read these when the libraries load, and a later change is ignored.
#
# GPU: the profile sets CUDA_VISIBLE_DEVICES: "", but run_bench_stage_srun.sh treats that empty
# value as unset and falls back to GPU 4 (seen 2026-09-13). Assigned, not setdefault, because
# the container already carries the wrong value.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# Threads: 8, the setting every sonnet-5 sccelltype run used (THREADS=8 in batch_sonnet5.sh),
# so later runs stay comparable. Uncapped, the ACTINN fit (4274x2000) opens 383 threads and is
# ~80x slower; macro_f1 is identical to 10 decimals at 8 vs 32 threads (measured 2026-09-08).
# Wired here because a profile/launcher env does not reliably reach this container (--cleanenv).
# setdefault, so an explicit env from the caller still wins.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

# The vendored sccelltype package (data/, models/, metrics/, run_baseline.py) lives next to
# this script under sccelltype/; add it to the path so its top-level imports resolve.
_PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sccelltype")
sys.path.insert(0, _PKG)

import anndata as ad  # noqa: E402


def _find_h5ad(path, name=None):
    if os.path.isfile(path) and path.endswith(".h5ad"):
        return path
    patterns = ([f"{name}.h5ad"] if name else []) + ["*.h5ad"]
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(path, pat)))
        if hits:
            return hits[0]
    sys.exit(f"sccelltype_eval_entry: no .h5ad found under {path}")


def _scalars(d):
    """Keep only JSON-safe scalar entries (drop arrays / nested dicts / lists); coerce
    non-finite floats to None."""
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
        missing = [c for c in ("cell_type", "source_index") if c not in adata.obs]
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
        from run_baseline import run

        result = run(
            args.dataset,
            ptr["model_name"],
            split="val",
            final=False,
            curated_path=Path(ptr["curated_path"]),
            features=ptr.get("features", "hvg"),
            seed=int(ptr.get("seed", 0)),
            device=None,
            data_dir=Path(args.data_dir),  # canonical file WITH the hidden val split
        )
        # The metric scalars are nested under result["metrics"]; lift them to the top level
        # alongside the top-level provenance scalars so the agent + backend read one flat dict.
        flat = _scalars(result)
        flat.update(_scalars(result.get("metrics") or {}))
        guard = result.get("coverage_guard") or {}
        if guard:
            flat["coverage_guard_metric"] = guard.get("metric")
            flat["coverage_guard_observed"] = guard.get("observed")
            flat["coverage_guard_passed"] = guard.get("passed")
        reported = result.get("reported_metric")
        flat["reported_metric"] = reported
        flat["reported_metric_value"] = (result.get("metrics") or {}).get(reported)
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
