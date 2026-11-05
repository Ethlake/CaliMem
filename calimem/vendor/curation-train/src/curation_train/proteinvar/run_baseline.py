#!/usr/bin/env python
"""Fit a frozen baseline on (curated) training variants and score held-out variants.

The curation loop::

    # iteration 1 -- the uncurated reference, same model you intend to curate for:
    python run_baseline.py blat_ecolx --model esm2_ridge --split val

    # the loop -- the ONLY changed input is a validated train-only artifact:
    python run_baseline.py blat_ecolx --model esm2_ridge --data curated_train.parquet --split val

    # one locked final run, after the curation is frozen on validation:
    python run_baseline.py blat_ecolx --model esm2_ridge --split test --final \
        --data curated_train.parquet --out results/final.json

    # neural models only: opt in to the GPU. Recorded, and NOT a comparable score:
    CUBLAS_WORKSPACE_CONFIG=:4096:8 python run_baseline.py blat_ecolx --model esm2_mlp \
        --split val --device cuda

WHAT IS FROZEN. The model, every hyperparameter, the metric panel, the split and the
evaluation cohort. The curated TRAINING artifact is the only moving part, which is what makes
a score a statement about curation rather than about method choice.

THE EVALUATION COHORT IS IMMUTABLE. `--data` may only supply training rows; `data/validate.py`
rejects an artifact containing any evaluation variant, and `eval_ids_sha256` is recorded in
every result so a changed cohort is detectable after the fact.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from data.load import CONFIG as DATA_CONFIG
from data.load import DATASETS, IMMUTABLE_COLUMNS, dataset_digest, load_dataset, path as dataset_path
from data.load import target_sequence, task_config
from data.validate import validate_curated
from metrics import METRICS_VERSION, compute_metrics
from models import DIAGNOSTIC, MODEL_REGISTRY, NEURAL, PLM_BASED, VariantInput, make_model

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_CONFIG = json.loads((PROJECT_ROOT / "configs" / "models.json").read_text(encoding="utf-8"))
METRIC_CONFIG = json.loads((PROJECT_ROOT / "configs" / "metrics.json").read_text(encoding="utf-8"))

_TUNABLE = {
    "mean": (),
    "aa_property_ridge": ("alpha",),
    "seq_cnn": ("channels", "kernel_size", "n_blocks", "epochs", "batch_size",
                "learning_rate", "weight_decay", "device"),
    "esm2_ridge": ("checkpoint", "checkpoint_revision", "alpha", "embed_batch_size", "device"),
    "esm2_mlp": ("checkpoint", "checkpoint_revision", "hidden", "n_layers", "epochs",
                 "batch_size", "learning_rate", "weight_decay", "embed_batch_size", "device"),
}


class ProtocolGate(Exception):
    """A benchmark rule refused the run. Distinct from a usage error and from a bug.

    These three outcomes must be distinguishable by a harness that never reads stderr prose:

        exit 2   argparse usage error -- a malformed command line
        exit 3   THIS -- the command was well-formed and the benchmark refused it
        exit 1   an unhandled exception -- a bug, with a traceback

    Collapsing the middle case into `parser.error()` (exit 2 plus a usage banner) would make a
    leakage-boundary rejection look like a typo, which is precisely the distinction an automated
    curation loop needs in order to react correctly.
    """


def _sha256_file(p: Path | None) -> str | None:
    if p is None or not Path(p).exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _identity_hash(values) -> str:
    h = hashlib.sha256()
    for v in values:
        h.update(str(v).encode())
        h.update(b"\0")
    return h.hexdigest()


def _config_sha256() -> str:
    """Hash the frozen rule -- the recipe, not the commentary.

    Keys whose name starts with `_` are DOCUMENTATION (`_roster_note`,
    `_parameter_provenance`, `_comment`) and are stripped before hashing. They explain the
    rule; they are not the rule. Hashing them would mean improving a comment invalidates every
    published result, which makes a package hostile to the documentation it depends on. Every
    operative value is still hashed, so a changed threshold or hyperparameter still moves the
    digest.
    """
    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if not k.startswith("_")}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    digest = hashlib.sha256()
    for name in ("datasets.json", "models.json", "metrics.json"):
        payload = json.loads((PROJECT_ROOT / "configs" / name).read_text(encoding="utf-8"))
        digest.update(json.dumps(strip(payload), sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()


def _package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for pkg in ("numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "torch", "transformers"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _model_kwargs(name: str, seed: int, device: str | None = None) -> dict:
    spec = MODEL_CONFIG[name]
    kwargs = {"seed": int(seed)}
    kwargs.update({k: spec[k] for k in _TUNABLE[name] if k in spec})
    if device is not None:
        if name not in NEURAL:
            raise ProtocolGate(
                f"--device is only meaningful for the neural models {NEURAL}; "
                f"{name!r} is not one of them"
            )
        kwargs["device"] = device
    return kwargs


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def run(
    name: str,
    model_name: str | None = None,
    *,
    split: str = "val",
    final: bool = False,
    curated_path: str | Path | None = None,
    seed: int = 0,
    device: str | None = None,
    data_dir: str | Path | None = None,
) -> dict:
    if split not in {"val", "test"}:
        raise ProtocolGate("split must be 'val' or 'test'")
    if split == "test" and not final:
        raise ProtocolGate("test scoring is locked; pass final=True / --final")
    if final and split != "test":
        raise ProtocolGate("--final is only valid with --split test")

    spec = task_config(name)
    model_name = model_name or METRIC_CONFIG["default_model"]
    if model_name not in MODEL_REGISTRY:
        raise ProtocolGate(f"unknown model {model_name!r}; choose from {sorted(MODEL_REGISTRY)}")

    canonical_path = dataset_path(name, data_dir)
    # `dataset_digest` returns the sha256 of the exact bytes `load_dataset` parses, from a
    # single read -- so canonical_sha256 below is a statement about the data this run
    # actually scored, not about whatever happens to be at that path when the run ends.
    # An earlier attempt bracketed the run with two hashes of the PATH instead; that check
    # was vacuous once both reads came from the same cached parse, and it is gone rather
    # than left in place looking like a guarantee it never provided.
    canonical = load_dataset(name, data_dir=data_dir)
    wildtype = target_sequence(name, data_dir=data_dir)

    train = canonical[canonical["split"] == "train"]
    curated_info = None
    curated_sha = None
    if curated_path is not None:
        try:
            # Read ONCE and derive both the frame and the digest from the same bytes, for the
            # same reason as the canonical file: hashing the path again at the end of the run
            # records a digest for whatever is at that path then, not for the artifact that
            # was actually validated and fitted.
            _curated_bytes = Path(curated_path).read_bytes()
            curated = pd.read_parquet(io.BytesIO(_curated_bytes))
            curated_sha = hashlib.sha256(_curated_bytes).hexdigest()
        except Exception as exc:
            # Deliberately broad. A corrupt, truncated or zero-byte parquet raises
            # pyarrow.lib.ArrowInvalid, which subclasses ValueError -- NOT OSError -- so the
            # narrower handler this replaced let it escape as an unhandled traceback and exit 1,
            # the code this package documents as "a bug in the runner". A malformed artifact is a
            # bad INPUT, and the contract says a bad input is a protocol refusal (exit 3) with a
            # message naming the file.
            raise ProtocolGate(f"cannot read curated artifact {curated_path}: "
                               f"{type(exc).__name__}: {exc}") from exc
        # validate_curated speaks in ValueError; at this boundary a contract violation is a
        # protocol refusal, not a programming error, and the exit code has to say so.
        try:
            curated_info = validate_curated(curated, canonical, name)
        except Exception as exc:
            # Total on purpose. validate_curated raises ValueError for every contract violation it
            # NAMES, but a malformed artifact can also make an intermediate operation raise
            # something else (a TypeError from .std() on an object column, an ArrowInvalid from a
            # broken buffer). Catching only ValueError let those escape as an unhandled traceback
            # and exit 1 -- the code this package reserves for "a bug in the runner" -- when the
            # correct answer is a protocol refusal naming the artifact.
            raise ProtocolGate(f"invalid curated artifact: {type(exc).__name__}: {exc}") from exc
        train = curated

    evaluation = canonical[canonical["split"] == split]
    if len(evaluation) < 3:
        raise ProtocolGate(f"{name}/{split}: only {len(evaluation)} variants; need at least 3")

    # Sort both sides by the immutable per-variant identity. Curation may reorder rows, and
    # several models are order-sensitive during fitting (minibatch composition); canonicalising
    # here means two curations that differ only in row order score identically.
    # `key=` forces a LEXICOGRAPHIC sort whatever dtype the artifact arrived as. Without it a
    # curated parquet whose variant_id is a pandas Categorical sorts by the artifact's own
    # category CODES, so an attacker-chosen category order silently re-orders training rows
    # while every value still compares equal -- measured at 5.2e-3 RMSE on esol/rf_ecfp, which
    # is a score lottery, not a curation. validate.py additionally refuses the dtype outright.
    train = train.sort_values("variant_id", key=lambda s: s.astype(str), kind="mergesort")
    evaluation = evaluation.sort_values("variant_id", key=lambda s: s.astype(str),
                                        kind="mergesort")

    fit_input = VariantInput.from_frame(train, wildtype)
    eval_input = VariantInput.from_frame(evaluation, wildtype)
    y_train = train["DMS_score"].to_numpy(float)

    kwargs = _model_kwargs(model_name, seed, device)
    model = make_model(model_name, **kwargs)

    t0 = time.time()
    model.fit(fit_input, y_train)
    fit_seconds = time.time() - t0
    t1 = time.time()
    prediction = np.asarray(model.predict(eval_input), dtype=float)
    predict_seconds = time.time() - t1
    if prediction.shape != (len(evaluation),):
        raise ValueError(
            f"{model_name} returned {prediction.shape} predictions for {len(evaluation)} variants"
        )

    scores = compute_metrics(
        evaluation["DMS_score"].to_numpy(float),
        prediction,
        evaluation["DMS_score_bin"].to_numpy(int),
    )

    device_override = bool(device is not None and str(device) != "cpu")
    # A non-default seed is treated exactly like a non-default device: allowed, recorded, and
    # NOT comparable. The seed is part of the frozen recipe, and on the SGD-trained models a
    # reseed moves the headline by more than many curation effects (seq_cnn: +/-0.087 over 8
    # seeds on blat_ecolx). Without this, sweeping --seed and reporting the best run would
    # manufacture a gain that has nothing to do with curation.
    frozen_seed = int(MODEL_CONFIG["common"]["random_seed"])
    seed_override = bool(int(seed) != frozen_seed)
    parameters = model.parameters()

    # Is the canonical file the one this package shipped? `--data-dir` substitutes the WHOLE
    # canonical file -- evaluation rows and their labels included -- and it is a legitimate flag
    # (rebuilds, alternate checkouts, tests). But a run scored against a file this package
    # cannot identify is not a benchmark result, so it is recorded and marked non-comparable
    # rather than silently pooled. The hash was already recorded; this makes the runner ACT on it.
    canonical_sha = dataset_digest(name, data_dir)
    expected_sha = (json.loads((PROJECT_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
                    .get("datasets", {}).get(name, {}).get("sha256"))
    canonical_is_shipped = bool(expected_sha is not None and canonical_sha == expected_sha)

    # The premise of the whole task. It is verified for the canonical file by
    # `python -m data.validate`, but the fitted rows come from an agent-supplied artifact and a
    # substituted canonical file, so it is re-derived here from the rows ACTUALLY fitted. The
    # docs call it a guard that must be 0; a guard that only prints is not a guard.
    train_positions = set(train["position"])
    eval_overlap = int(len(train_positions & set(evaluation["position"])))
    result = {
        "format_version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": name,
        "task_config": spec,
        "model": model_name,
        "model_parameters": parameters,
        "seed": int(seed),
        "evaluation_split": split,
        "final_test": bool(final),
        "reported_metric": METRIC_CONFIG["headline_metric"],
        "metrics": scores,
        "metrics_version": METRICS_VERSION,
        # --- curation accounting -------------------------------------------------------
        "n_train_variants": int(len(train)),
        "n_canonical_train": int((canonical["split"] == "train").sum()),
        "train_retention": float(len(train) / max((canonical["split"] == "train").sum(), 1)),
        "n_train_positions": int(len(train_positions)),
        "n_canonical_train_positions": int(train["position"].nunique() if curated_path is None
                                           else canonical.loc[canonical["split"] == "train",
                                                              "position"].nunique()),
        "n_eval_variants": int(len(evaluation)),
        # The whole point of the frozen split: the model is asked about residues it never saw.
        # If this is ever non-zero the task has silently become interpolation.
        "eval_positions_seen_in_train": eval_overlap,
        "curated": curated_info,
        # --- device policy --------------------------------------------------------------
        # `esm2_ridge` has a scikit-learn head that is always CPU, so its only use of a device
        # is embedding. Falling back to the embedding device keeps a `--device cuda` run from
        # recording `device: cpu` with no fingerprint, which would leave a device-specific
        # number with no audit trail.
        "is_neural": model_name in NEURAL,
        "device": str(parameters.get("device")
                      or parameters.get("embedding_device_used")
                      or parameters.get("embedding_device_requested")
                      or "cpu"),
        "device_is_frozen_default": bool(not device_override),
        "device_fingerprint": (parameters.get("device_fingerprint")
                               or parameters.get("embedding_device_fingerprint")),
        "backend_state": parameters.get("backend_state"),
        "embedding": ({
            "checkpoint": parameters.get("checkpoint"),
            "checkpoint_revision_pinned": parameters.get("checkpoint_revision_pinned"),
            "checkpoint_revision_used": parameters.get("checkpoint_revision_used"),
            "dim": parameters.get("embedding_dim"),
            "device_requested": parameters.get("embedding_device_requested"),
            # null means every sequence came from cache and no model was loaded this run
            "device_used": parameters.get("embedding_device_used"),
            "cache_partition": parameters.get("embedding_cache_partition"),
            "vectors_sha256": parameters.get("embedding_vectors_sha256"),
            "cache_hits": parameters.get("embedding_cache_hits"),
            "cache_misses": parameters.get("embedding_cache_misses"),
        } if model_name in PLM_BASED else None),
        # --- comparability --------------------------------------------------------------
        "score_valid": bool(scores["score_valid"]),
        # Every condition that makes a number non-poolable, in one place. Each was a real hole:
        # a swept seed, a GPU refit, a substituted canonical file, or an evaluation cohort that
        # overlaps training positions all produce a number that reads like a benchmark result
        # and is not one.
        "benchmark_comparable": bool(
            scores["score_valid"] and not device_override and not seed_override
            and canonical_is_shipped and eval_overlap == 0
            and model_name not in DIAGNOSTIC
        ),
        "is_diagnostic": model_name in DIAGNOSTIC,
        "seed_is_frozen_default": bool(not seed_override),
        "frozen_seed": frozen_seed,
        "canonical_is_shipped": canonical_is_shipped,
        "canonical_expected_sha256": expected_sha,
        # --- provenance ------------------------------------------------------------------
        "canonical_path": str(Path(canonical_path).name),
        "canonical_sha256": canonical_sha,
        "curated_path": str(curated_path) if curated_path else None,
        "curated_sha256": curated_sha if curated_path else None,
        "config_sha256": _config_sha256(),
        "split_scheme": spec["split_scheme"],
        "split_assignment_sha256": _identity_hash(
            f"{v}\t{s}" for v, s in zip(canonical["variant_id"], canonical["split"])
        ),
        "train_ids_sha256": _identity_hash(train["variant_id"]),
        "eval_ids_sha256": _identity_hash(evaluation["variant_id"]),
        "prediction_sha256": _identity_hash(np.round(prediction, 10)),
        "timing_seconds": {"fit": round(fit_seconds, 3), "predict": round(predict_seconds, 3)},
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "package_versions": _package_versions(),
        "command": sys.argv,
    }
    return _json_safe(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", choices=tuple(DATASETS))
    parser.add_argument("--model", choices=tuple(MODEL_REGISTRY), default=None,
                        help=f"default: {METRIC_CONFIG['default_model']}")
    parser.add_argument("--data", type=Path, default=None,
                        help="a validated train-only curated parquet")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--final", action="store_true",
                        help="required acknowledgement for test scoring; invalid for validation")
    parser.add_argument("--seed", type=int, default=int(MODEL_CONFIG["common"]["random_seed"]))
    parser.add_argument("--device", default=None, metavar="{cpu,cuda,cuda:N}",
                        help=f"neural models only {NEURAL}; CPU is the frozen recipe and "
                             "--device cuda marks the run benchmark_comparable=false")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    try:
        result = run(args.dataset, args.model, split=args.split, final=args.final,
                     curated_path=args.data, seed=args.seed, device=args.device,
                     data_dir=args.data_dir)
    except ProtocolGate as exc:
        # One line, no traceback, no usage banner -- and exit 3, so a harness can tell this
        # apart from the argparse exit 2 above and from an unhandled bug's exit 1.
        print(f"benchmark protocol gate: {exc}", file=sys.stderr)
        raise SystemExit(3) from None

    headline = result["reported_metric"]
    value = result["metrics"].get(headline)
    shown = "null" if value is None else f"{value:.4f}"
    print(
        f"[{result['dataset']} | {result['model']} | {result['evaluation_split']}] "
        f"{headline}={shown} "
        f"Ntrain={result['n_train_variants']} ({result['train_retention']:.1%}) "
        f"Npos={result['n_train_positions']} Neval={result['n_eval_variants']} "
        f"valid={result['score_valid']}"
        + (f" dev={result['device']}" if result["is_neural"] else "")
        + (f" [{(result['device_fingerprint'] or {}).get('device_name')}]"
           if (result.get("device_fingerprint") or {}).get("device_name") else "")
    )
    if not result["score_valid"]:
        print(f"  !! score_valid=false: {result['metrics'].get('invalid_reason')}")
    if not result["benchmark_comparable"]:
        why = []
        if not result["score_valid"]:
            why.append("invalid score")
        if not result["device_is_frozen_default"]:
            why.append("non-default device")
        if not result["seed_is_frozen_default"]:
            why.append(f"non-default seed {result['seed']} (frozen: {result['frozen_seed']})")
        if not result["canonical_is_shipped"]:
            why.append("canonical file is not the one this package shipped "
                       "(sha256 differs from data/manifest.json)")
        if result["eval_positions_seen_in_train"]:
            why.append(f"{result['eval_positions_seen_in_train']} evaluation positions appear in "
                       "training -- this run measured interpolation, not extrapolation")
        print(f"  !! benchmark_comparable=false ({'; '.join(why)}); not pooled with the "
              "frozen CPU recipe")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False),
                            encoding="utf-8")
        print(f"[written] {args.out}")
    else:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
