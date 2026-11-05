#!/usr/bin/env python
"""proteinvar trainer — stage the curated TRAIN pool for the frozen protein variant-effect model.

The proteinvar package fits AND scores in a single call (``run_baseline.run``), and that call
needs the canonical parquet (with the hidden val split) which only the EVAL stage is given
(profile.eval_data_dir). So this "trainer" does no fitting: it validates the curated
submission is loadable + train-only, then pickles a small POINTER that the eval entry reads.

Runs under the bio venv, invoked by ``curation_train.runner._run_biotask``:

    python train_proteinvar.py --config_json <train_config.json> --output_dir <dir>

Config-json contract: ``{data_path, extra:{dataset_name, model_name, seed?}}``.
``data_path`` is the curated submission dir. Writes ``<output_dir>/model.pkl`` =
{"curated_path", "dataset_name", "model_name", "seed"}.

NOTE vs sccelltype: this domain's action space is ONE axis (which training rows to keep).
There is no gene/feature mask, so no ``features`` key.
"""
import argparse
import glob
import json
import os
import pickle
import sys

import pandas as pd

_VALID_MODELS = ("mean", "aa_property_ridge", "seq_cnn", "esm2_ridge", "esm2_mlp")


def _find_parquet(data_path):
    if os.path.isfile(data_path) and data_path.endswith(".parquet"):
        return data_path
    hits = sorted(glob.glob(os.path.join(data_path, "*.parquet")))
    if not hits:
        sys.exit("train_proteinvar: no .parquet found under " + str(data_path))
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
        sys.exit("train_proteinvar: extra.dataset_name is required")
    if model_name not in _VALID_MODELS:
        sys.exit(f"train_proteinvar: extra.model_name must be one of {_VALID_MODELS} (got {model_name!r})")

    curated_file = _find_parquet(cfg["data_path"])
    # Light staging check: loadable, and train-only. The full curated-artifact contract
    # (dtypes, immutable columns, composition floors) needs the canonical file and is
    # enforced by the package's validate_curated at eval time.
    frame = pd.read_parquet(curated_file)
    if "split" in frame.columns:
        stray = sorted(set(frame["split"].astype(str)) - {"train"})
        if stray:
            sys.exit(f"train_proteinvar: curated submission contains non-train rows {stray}")

    os.makedirs(args.output_dir, exist_ok=True)
    pointer = {
        "curated_path": os.path.abspath(curated_file),
        "dataset_name": name,
        "model_name": model_name,
        "seed": int(extra.get("seed", 0)),
    }
    with open(os.path.join(args.output_dir, "model.pkl"), "wb") as f:
        pickle.dump(pointer, f)
    print(json.dumps({"staged_rows": int(len(frame)), "dataset": name, "model": model_name}))


if __name__ == "__main__":
    main()
