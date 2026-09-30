#!/usr/bin/env python
"""scpert eval / validate entry — runs in the curation-train venv (anndata).

The curation-bench side (root venv, no anndata) shells this script:

  validate --submission <dir>
      -> prints JSON {"ok": bool, "n_obs": int, "error": str|null}

  eval --model-path <dir> --data-dir <dir> --dataset <name> [--out <dir>]
      -> prints JSON {"results": {<metric>: float, ...}, "error": str|null}

`eval` unpickles <model-path>/model.pkl, loads the held-out TEST split from
<data-dir>/<dataset>.h5ad, runs the frozen PerturbationTask.evaluate, and emits
the full metric dict (headline cosine_logfc + the rank_rmse guard + the rest).
"""
import argparse
import glob
import json
import math
import os
import pickle
import sys

_SCPERT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scpert")
sys.path.insert(0, _SCPERT)

# Deterministic GPU pinning for the native torch model unpickled below (must precede any torch import;
# the unpickle triggers it). On this box `apptainer --nv` remaps GPUs so a shell-inherited
# CUDA_VISIBLE_DEVICES (evaluation.py sets it from the profile's BENCHMARK_EVAL_GPUS) resolves to the wrong
# physical GPU; RE-ASSIGNING it in-process before CUDA initializes fixes the mapping, and PCI_BUS_ID makes
# the index == physical GPU.
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# apptainer --nv mangles the inherited CUDA_VISIBLE_DEVICES to "4"; the profile's BENCHMARK_EVAL_GPUS
# (a plain var, not mangled) carries the true target GPU. Set CVD from it in-process before torch.
_gpu = os.environ.get("BENCHMARK_EVAL_GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES")
if _gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = _gpu

# Import torch now (after the CUDA_VISIBLE_DEVICES pinning above) and enable TF32 exactly like the repo's
# run_baseline default: TF32 tensor-core GEMM on Ampere/Hopper (A100/H100) for a ~2-4x fp32 speedup
# (~1e-3 rel error, immaterial for these metrics). No-op on Blackwell (bf16) and CPU.
import torch  # noqa: E402
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import anndata as ad  # noqa: E402


def _find_h5ad(path, name=None):
    if os.path.isfile(path) and path.endswith(".h5ad"):
        return path
    patterns = ([f"{name}.h5ad"] if name else []) + ["*.h5ad"]
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(path, pat)))
        if hits:
            return hits[0]
    sys.exit(f"scpert_eval_entry: no .h5ad found under {path}")


def _coerce(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return v if isinstance(v, (str, int, bool)) else str(v)


def cmd_validate(args):
    out = {"ok": False, "n_obs": 0, "error": None}
    try:
        adata = ad.read_h5ad(_find_h5ad(args.submission))
        n = int(adata.n_obs)
        out["n_obs"] = n
        if "perturbation" not in adata.obs:
            out["error"] = "missing required obs column: perturbation"
        elif "split" in adata.obs and (adata.obs["split"].astype(str) == "test").any():
            out["error"] = "submission contains TEST cells (contamination boundary)"
        elif args.target_rows and n != args.target_rows:
            out["error"] = f"submission has {n} cells, must equal target_rows={args.target_rows} (exact budget, like the text/vlm domains)"
        else:
            out["ok"] = True
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    print(json.dumps(out))


def cmd_eval(args):
    from data.load import task_config
    from models import PerturbationTask

    out = {"results": None, "error": None}
    try:
        with open(os.path.join(args.model_path, "model.pkl"), "rb") as f:
            saved = pickle.load(f)
        model = saved["model"]
        tcfg = saved.get("task_config") or task_config(args.dataset)
        adata = ad.read_h5ad(_find_h5ad(args.data_dir, args.dataset))
        test = adata[adata.obs["split"].astype(str) == "test"].copy()
        task = PerturbationTask(
            group_key=tcfg["group_key"], covariate_keys=tcfg["covariate_keys"]
        )
        res, _ = task.evaluate(model, test, control_source="test")
        out["results"] = {k: _coerce(v) for k, v in dict(res).items()}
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
