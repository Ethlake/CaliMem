#!/usr/bin/env python
"""scpert-linear trainer — fit the frozen LinearAdditiveModel on the curated
TRAIN AnnData and pickle it. CPU/NumPy only (no torch, no accelerate).

Invoked by curation_train.runner._run_scpert_linear via this interpreter (the
curation-train venv, which carries anndata):

    python train_scpert_linear.py --config_json <train_config.json> --output_dir <dir>

train_config.json contract (written by the runner): {data_path, extra:{dataset_name}}.
`data_path` is the curated submission dir (containing adata.h5ad). Writes
`<output_dir>/model.pkl` = {"model": <fitted>, "task_config": <cfg>, "dataset_name": <name>}
so the eval backend can reload the model + its task config.
"""
import argparse
import glob
import json
import os
import pickle
import sys

# The vendored frozen biotask code (models/, metrics/, data/) lives next to this
# script under scpert/; add it to the path so its top-level imports resolve,
# exactly as biotask's own run_baseline.py does (script dir on sys.path).
_SCPERT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scpert")
sys.path.insert(0, _SCPERT)

import anndata as ad  # noqa: E402
from data.load import task_config  # noqa: E402
from models import (  # noqa: E402
    LinearAdditiveModel,
    MeanAcrossTrainingBaseline,
    MeanBaseline,
    PerturbationTask,
)


def _find_h5ad(data_path):
    if os.path.isfile(data_path) and data_path.endswith(".h5ad"):
        return data_path
    hits = sorted(glob.glob(os.path.join(data_path, "*.h5ad")))
    if not hits:
        sys.exit(f"train_scpert_linear: no .h5ad found under {data_path}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_json", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    with open(args.config_json) as f:
        cfg = json.load(f)
    data_path = cfg["data_path"]
    name = (cfg.get("extra") or {}).get("dataset_name")
    if not name:
        sys.exit("train_scpert_linear: extra.dataset_name is required")

    tcfg = task_config(name)  # {task, group_key, covariate_keys}
    adata = ad.read_h5ad(_find_h5ad(data_path))

    # Frozen model per method (all CPU/NumPy). LinearAdditive picks its mode from
    # the task: combination -> additive; covariate_transfer -> auto.
    method = cfg.get("method", "scpert-linear")
    if method == "scpert-mean":
        model, desc = MeanBaseline(), "MeanBaseline"
    elif method == "scpert-mean-across":
        model, desc = MeanAcrossTrainingBaseline(), "MeanAcrossTrainingBaseline"
    else:
        mode = "additive" if tcfg["task"] == "combination" else "auto"
        model, desc = LinearAdditiveModel(mode=mode), f"LinearAdditiveModel(mode={mode})"
    task = PerturbationTask(
        group_key=tcfg["group_key"], covariate_keys=tcfg["covariate_keys"]
    )
    task.fit(model, adata)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "model.pkl"), "wb") as f:
        pickle.dump({"model": model, "task_config": tcfg, "dataset_name": name}, f)
    print(
        f"train_scpert_linear: fit {desc} on "
        f"{adata.n_obs} cells x {adata.n_vars} genes -> model.pkl"
    )


if __name__ == "__main__":
    main()
