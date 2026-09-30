#!/usr/bin/env python
"""sccelltype trainer — stage the curated TRAIN pool for the frozen cell-type classifier.

The sccelltype package fits AND scores in a single call (``run_baseline.run``), and that
call needs the canonical file (with the hidden val split) which only the EVAL stage is given
(profile.eval_data_dir). So this "trainer" does no fitting: it validates the curated
submission is loadable + train-only, then pickles a small POINTER that the eval entry reads.

Runs under the scpert-native venv (anndata + numpy + sklearn + torch), invoked by
``curation_train.runner._run_biotask`` via BENCHMARK_SCPERT_VENV:

    python train_sccelltype.py --config_json <train_config.json> --output_dir <dir>

Config-json contract (same shape as the scpert trainers):
``{data_path, extra:{dataset_name, model_name, features?, seed?}}``. ``data_path`` is the
curated submission dir (the agent's train-only coreset). Writes ``<output_dir>/model.pkl`` =
{"curated_path", "dataset_name", "model_name", "features", "seed"} — the model-agnostic eval
backend (``sccelltype_eval_entry.py``) reads it, trains the classifier on the curated cells, and
scores the canonical val split.
"""
import argparse
import glob
import json
import os
import pickle
import sys

import anndata as ad

_VALID_MODELS = ("majority", "svm", "logistic", "actinn", "ssvae")


def _find_h5ad(data_path):
    if os.path.isfile(data_path) and data_path.endswith(".h5ad"):
        return data_path
    hits = sorted(glob.glob(os.path.join(data_path, "*.h5ad")))
    if not hits:
        sys.exit(f"train_sccelltype: no .h5ad found under {data_path}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_json", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    with open(args.config_json) as f:
        cfg = json.load(f)
    extra = cfg.get("extra") or {}
    name = extra.get("dataset_name")
    model_name = str(extra.get("model_name", "")).lower()
    if not name:
        sys.exit("train_sccelltype: extra.dataset_name is required")
    if model_name not in _VALID_MODELS:
        sys.exit(f"train_sccelltype: extra.model_name must be one of {_VALID_MODELS} (got {model_name!r})")

    curated_file = _find_h5ad(cfg["data_path"])
    # Light staging check: loadable, and train-only (never carries val/test). The full
    # byte-for-byte curated-artifact contract needs the canonical file and is enforced in eval.
    adata = ad.read_h5ad(curated_file)
    if "split" in adata.obs:
        stray = set(adata.obs["split"].astype(str)) - {"train"}
        if stray:
            sys.exit(f"train_sccelltype: curated submission contains non-train cells {sorted(stray)}")

    os.makedirs(args.output_dir, exist_ok=True)
    pointer = {
        "curated_path": os.path.abspath(curated_file),
        "dataset_name": name,
        "model_name": model_name,
        "features": str(extra.get("features", "hvg")),
        "seed": int(extra.get("seed", 0)),
    }
    with open(os.path.join(args.output_dir, "model.pkl"), "wb") as f:
        pickle.dump(pointer, f)
    print(f"train_sccelltype: staged {adata.n_obs} curated train cells ({name}, model={model_name}) -> model.pkl")


if __name__ == "__main__":
    main()
