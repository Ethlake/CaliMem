#!/usr/bin/env python
"""Train a frozen annotation baseline and score a protected held-out split.

The model is fit on the curated TRAINING rows only; canonical validation/test expression
and labels never reach `model.fit`. Cell-type labels are read by the scorer alone.

Examples
--------
Iteration 1 -- the uncurated reference, on the model you intend to curate for::

    python run_baseline.py pancreas_crosstech --model svm --split val

The curation loop -- the only changed input is a validated train-only artifact::

    python run_baseline.py pancreas_crosstech --model svm --split val \\
        --data curated_train.h5ad --features curated --out results/iter02.json

One final locked test run, after the curation is frozen on validation::

    python run_baseline.py pancreas_crosstech --model svm --split test --final \\
        --data curated_train.h5ad --features curated --out results/final.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any

import anndata as ad
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from data.configs import DATASETS, get_config
from data.curated import validate_curated_train
from data.load import dataset_path, load_dataset, task_config
from data.validate import validate_adata
from metrics import evaluate_predictions
from models import MODEL_REGISTRY, NEURAL, BaseCellTypeModel, Prediction, make_model


PROJECT_ROOT = Path(__file__).resolve().parent
CANONICAL_MANIFEST = PROJECT_ROOT / "data" / "MANIFEST.sha256"


def _portable_path(path: str | Path) -> str:
    """Use task-relative POSIX paths for internal artifacts, absolute paths otherwise."""

    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _manifest_sha256(name: str) -> str | None:
    """Return the registered canonical artifact hash, if present."""

    target = f"data/{get_config(name).filename}"
    for raw_line in CANONICAL_MANIFEST.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        expected, relative = line.split(maxsplit=1)
        if relative.replace("\\", "/") == target:
            return expected.lower()
    return None


def _environment() -> dict[str, str]:
    distributions = {
        "anndata": "anndata",
        "numpy": "numpy",
        "pandas": "pandas",
        "scipy": "scipy",
        "scikit_learn": "scikit-learn",
        "torch": "torch",
    }
    versions = {}
    for key, distribution in distributions.items():
        try:
            versions[key] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = "not-installed"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        **versions,
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _stratified_subset(
    labels: np.ndarray,
    limit: int | None,
    seed: int,
    ids: np.ndarray | None = None,
) -> np.ndarray:
    labels = np.asarray(labels, dtype=str)
    stable_order = (
        np.argsort(np.asarray(ids, dtype=str), kind="stable")
        if ids is not None
        else np.arange(len(labels))
    )
    if limit is None or limit >= len(labels):
        return stable_order
    n_classes = len(np.unique(labels))
    if limit < n_classes:
        raise ValueError(f"subsample limit {limit} is smaller than {n_classes} classes")
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=limit, random_state=seed)
    try:
        selected, _ = next(
            splitter.split(np.zeros(len(labels)), labels[stable_order])
        )
        positions = stable_order[selected]
    except ValueError:
        # Extremely rare singleton labels cannot be stratified by sklearn.
        rng = np.random.default_rng(seed)
        stable_labels = labels[stable_order]
        mandatory = [
            rng.choice(np.flatnonzero(stable_labels == label))
            for label in np.unique(stable_labels)
        ]
        remaining = np.setdiff1d(np.arange(len(labels)), mandatory, assume_unique=False)
        selected = np.asarray(
            [*mandatory, *rng.choice(remaining, limit - len(mandatory), replace=False)]
        )
        positions = stable_order[selected]
    return positions[np.argsort(np.asarray(ids, dtype=str)[positions], kind="stable")] if ids is not None else np.sort(positions)


def _stable_id_subset(ids: np.ndarray, limit: int | None, salt: str) -> np.ndarray:
    """Label-blind diagnostic sampling by immutable observation identity."""

    ids = np.asarray(ids, dtype=str)
    if limit is None or limit >= len(ids):
        return np.arange(len(ids))
    if limit <= 0:
        raise ValueError("subsample limits must be positive")
    keys = np.asarray(
        [hashlib.sha256(f"{salt}\0{value}".encode()).digest() for value in ids],
        dtype="|S32",
    )
    return np.sort(np.argsort(keys, kind="stable")[:limit])


def _identity_hash(values: list[str] | np.ndarray) -> str:
    return hashlib.sha256("\n".join(map(str, values)).encode("utf-8")).hexdigest()


def _prediction_tuple_hash(
    ids: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    confidence: np.ndarray,
    probabilities: np.ndarray,
    classes: np.ndarray,
) -> str:
    """Hash aligned score inputs without inflating result JSON with cell rows."""

    digest = hashlib.sha256()
    digest.update(json.dumps(list(map(str, classes)), separators=(",", ":")).encode())
    digest.update(b"\n")
    probabilities = np.asarray(probabilities, dtype="<f8")
    confidence = np.asarray(confidence, dtype="<f8")
    for row, (source_id, true_label, predicted_label) in enumerate(
        zip(ids, truth, prediction)
    ):
        digest.update(str(source_id).encode())
        digest.update(b"\0")
        digest.update(str(true_label).encode())
        digest.update(b"\0")
        digest.update(str(predicted_label).encode())
        digest.update(b"\0")
        digest.update(confidence[row].tobytes())
        digest.update(probabilities[row].tobytes())
        digest.update(b"\n")
    return digest.hexdigest()


def _compose_open_prediction(
    raw_prediction: Prediction,
    threshold: float,
    unknown_label: str,
) -> tuple[Prediction, np.ndarray, np.ndarray]:
    prediction = raw_prediction.reject(threshold, unknown_label)
    labels = prediction.labels.astype(object, copy=True)
    labels[raw_prediction.labels == "unassigned"] = unknown_label
    prediction = Prediction(
        labels=np.asarray(labels, dtype=str),
        confidence=prediction.confidence,
        probabilities=prediction.probabilities,
        classes=prediction.classes,
    )
    known_confidence = raw_prediction.confidence
    call_confidence = np.where(
        prediction.labels == unknown_label,
        1.0 - known_confidence,
        known_confidence,
    )
    return prediction, known_confidence, call_confidence


def _feature_mask(
    canonical: ad.AnnData,
    curated: ad.AnnData | None,
    mode: str,
) -> np.ndarray:
    if mode == "all":
        mask = np.ones(canonical.n_vars, dtype=bool)
    elif mode == "hvg":
        if "highly_variable" not in canonical.var:
            raise ValueError("canonical dataset lacks var['highly_variable']")
        mask = canonical.var["highly_variable"].astype(bool).to_numpy()
    elif mode == "curated":
        if curated is None or "curation_selected" not in curated.var:
            raise ValueError("--features curated requires var['curation_selected'] in --data")
        mask = curated.var["curation_selected"].astype(bool).to_numpy()
    else:
        raise ValueError(f"unknown feature mode: {mode}")
    if not mask.any():
        raise ValueError("feature selection produced an empty matrix")
    return mask


def _assert_finite_json(value: Any, path: str = "result") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _assert_finite_json(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_finite_json(child, f"{path}[{index}]")
    elif isinstance(value, (float, np.floating)) and not np.isfinite(value):
        raise ValueError(f"non-finite JSON value at {path}: {value}")


def _write_json(result: dict[str, Any], output: Path) -> None:
    _assert_finite_json(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    temporary.write_text(payload + "\n", encoding="utf-8")
    os.replace(temporary, output)


def run(
    name: str,
    model_name: str | None = None,
    *,
    split: str = "val",
    final: bool = False,
    curated_path: str | Path | None = None,
    features: str = "hvg",
    rejection_threshold: float | None = None,
    seed: int = 0,
    max_train_cells: int | None = None,
    max_eval_cells: int | None = None,
    model: BaseCellTypeModel | None = None,
    model_kwargs: dict[str, Any] | None = None,
    device: str | None = None,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one deterministic baseline run and return JSON-safe results."""

    if split not in {"val", "test"}:
        raise ValueError("split must be 'val' or 'test'")
    if split == "test" and not final:
        raise PermissionError("test scoring is locked; pass final=True / --final")
    if final and split != "test":
        raise ValueError("--final is only valid with --split test")
    if final and (max_train_cells is not None or max_eval_cells is not None):
        raise ValueError("diagnostic subsampling is forbidden for final test scores")
    config = get_config(name)
    model_name = config.default_model if model_name is None else model_name
    threshold = config.rejection_threshold if rejection_threshold is None else rejection_threshold
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("rejection threshold must lie in [0, 1]")
    threshold_override = float(threshold) != float(config.rejection_threshold)
    model_kwargs = dict(model_kwargs or {})
    if device is not None:
        if model_name not in NEURAL:
            raise ValueError(
                f"--device is only meaningful for the neural models {NEURAL}; "
                f"{model_name!r} is not one of them"
            )
        model_kwargs["device"] = device
    # A device override is not a "custom model configuration": the recipe is unchanged and
    # every other hyperparameter is still frozen. It gets its own comparability rule.
    device_override = bool(device is not None and str(device) != "cpu")
    custom_model_configuration = model is not None or bool(
        {k: v for k, v in model_kwargs.items() if k != "device"}
    )
    if final and threshold_override:
        raise ValueError("a noncanonical rejection threshold is forbidden for final test scoring")
    canonical_path = dataset_path(name, data_dir)
    if not canonical_path.exists():
        raise FileNotFoundError(
            f"missing {canonical_path}; run `python -m data.prepare --dataset {name}`"
        )
    canonical_sha256 = _sha256(canonical_path)
    expected_canonical_sha256 = _manifest_sha256(name)
    canonical_manifest_verified = (
        expected_canonical_sha256 is not None
        and canonical_sha256 == expected_canonical_sha256
    )
    if final and not canonical_manifest_verified:
        raise ValueError("final scoring requires the manifest-verified canonical artifact")
    if final and custom_model_configuration:
        raise ValueError("final scoring forbids injected models or custom model parameters")
    _seed_everything(seed)
    canonical = load_dataset(name, data_dir=data_dir)
    validate_adata(canonical, config)
    standard_train = canonical[canonical.obs["split"].astype(str).eq("train")]
    curated = None
    curated_report = None
    curated_file: Path | None = None
    if curated_path is not None:
        curated_file = Path(curated_path).resolve()
        curated = ad.read_h5ad(curated_file)
        curated_report = validate_curated_train(curated, canonical)
        train = curated
    else:
        train = standard_train
    evaluation = canonical[canonical.obs["split"].astype(str).eq(split)]
    feature_mask = _feature_mask(canonical, curated, features)

    train_labels_all = train.obs[config.label_key].astype(str).to_numpy()
    eval_labels_all = evaluation.obs[config.evaluation_label_key].astype(str).to_numpy()
    train_ids_all = train.obs["source_index"].astype(str).to_numpy()
    train_positions = _stratified_subset(
        train_labels_all, max_train_cells, seed, train_ids_all
    )
    eval_ids_all = evaluation.obs["source_index"].astype(str).to_numpy()
    eval_positions = _stable_id_subset(eval_ids_all, max_eval_cells, f"eval:{seed}")
    train_labels = train_labels_all[train_positions]
    eval_labels = eval_labels_all[eval_positions]
    X_train = train.X[train_positions][:, feature_mask]
    X_eval = evaluation.X[eval_positions][:, feature_mask]

    if model is None:
        frozen_kwargs = dict(model_kwargs or {})
        model = make_model(model_name, seed=seed, **frozen_kwargs)
    elif model_name != getattr(model, "name", model_name):
        model_name = getattr(model, "name", model_name)
    started = time.perf_counter()
    # Critical isolation boundary: canonical validation/test matrices and labels
    # are never passed to fit. Neural early stopping is internal to X_train.
    model.fit(X_train, train_labels)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    raw_prediction = model.predict(X_eval)
    predict_seconds = time.perf_counter() - started

    if config.is_open_set:
        prediction, known_confidence, call_confidence = _compose_open_prediction(
            raw_prediction, float(threshold), config.unknown_label
        )
    elif threshold > 0:
        prediction = raw_prediction.reject(float(threshold), "unassigned")
        known_confidence = None
        call_confidence = raw_prediction.confidence
    else:
        prediction = raw_prediction
        known_confidence = None
        call_confidence = raw_prediction.confidence

    groups = evaluation.obs[config.group_key].astype(str).to_numpy()[eval_positions]
    metrics = evaluate_predictions(
        eval_labels,
        prediction.labels,
        confidence=call_confidence,
        known_confidence=known_confidence,
        probabilities=raw_prediction.probabilities,
        classes=raw_prediction.classes,
        groups=groups,
        open_set=config.is_open_set,
        unknown_label=config.unknown_label,
    )
    guard_metric = "known_call_rate" if config.is_open_set else "coverage"
    coverage_pass = float(metrics[guard_metric]) >= config.minimum_coverage
    selected_genes = canonical.var_names[feature_mask].astype(str).tolist()
    selected_train_ids = train.obs["source_index"].astype(str).to_numpy()[train_positions]
    selected_eval_ids = eval_ids_all[eval_positions]
    split_pairs = [
        f"{source_index}\t{split_value}"
        for source_index, split_value in zip(
            canonical.obs["source_index"].astype(str),
            canonical.obs["split"].astype(str),
        )
    ]
    diagnostic_subsample = bool(max_train_cells is not None or max_eval_cells is not None)
    model_parameters = model.parameters()
    result: dict[str, Any] = {
        "format_version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": name,
        "task_config": task_config(name),
        "model": model_name,
        "model_parameters": model_parameters,
        "seed": int(seed),
        "evaluation_split": split,
        "reported_metric": (
            config.development_metric if split == "val" else config.headline_metric
        ),
        "final_test": bool(final),
        "diagnostic_subsample": diagnostic_subsample,
        "diagnostic_threshold_override": bool(threshold_override),
        "diagnostic_custom_model_configuration": bool(custom_model_configuration),
        # CPU is the frozen, cross-machine-comparable recipe. cuDNN/cuBLAS kernel selection
        # and reduction order vary by card and driver, so a GPU run is reproducible on THAT
        # machine and not necessarily on another. It is fully supported and reported, and it
        # is marked device-specific rather than silently pooled with CPU numbers.
        "device": str(device or "cpu"),
        "device_is_frozen_default": not device_override,
        # WHICH card produced this, plus the numerical backend it ran under. A record that
        # says only "cuda" is not auditable across hosts.
        "device_fingerprint": model_parameters.get("device_fingerprint"),
        "backend_state": model_parameters.get("backend_state"),
        "score_valid": bool(coverage_pass),
        "benchmark_comparable": bool(
            not diagnostic_subsample
            and not threshold_override
            and not custom_model_configuration
            and not device_override
            and canonical_manifest_verified
            and coverage_pass
        ),
        "feature_mode": features,
        "n_features": int(feature_mask.sum()),
        "feature_names_sha256": hashlib.sha256("\n".join(selected_genes).encode()).hexdigest(),
        "canonical_split_assignment_sha256": _identity_hash(split_pairs),
        "selected_train_source_index_sha256": _identity_hash(selected_train_ids),
        "evaluation_source_index_sha256": _identity_hash(selected_eval_ids),
        "prediction_tuple_sha256": _prediction_tuple_hash(
            selected_eval_ids,
            eval_labels,
            prediction.labels,
            call_confidence,
            raw_prediction.probabilities,
            raw_prediction.classes,
        ),
        "n_train_cells": int(len(train_positions)),
        "n_eval_cells": int(len(eval_positions)),
        "rejection_threshold": float(threshold),
        "confidence_semantics": (
            "training-only sigmoid-calibrated SVM posterior; rejected-call confidence is 1-known_confidence"
            if model_name == "svm" and config.is_open_set
            else "rejected-call confidence is 1-known_confidence, not a learned unknown posterior"
            if config.is_open_set
            else "maximum predicted class probability or documented model surrogate"
        ),
        "coverage_guard": {
            "metric": guard_metric,
            "minimum": float(config.minimum_coverage),
            "observed": float(metrics[guard_metric]),
            "passed": bool(coverage_pass),
        },
        "timing_seconds": {
            "fit": float(fit_seconds),
            "predict": float(predict_seconds),
        },
        "prediction_counts": {
            str(label): int(count)
            for label, count in zip(*np.unique(prediction.labels, return_counts=True))
        },
        "metrics": metrics,
        "artifacts": {
            "path_semantics": "relative_to_task_root_when_internal_else_absolute",
            "canonical_path": _portable_path(canonical_path),
            "canonical_sha256": canonical_sha256,
            "expected_canonical_sha256": expected_canonical_sha256,
            "canonical_manifest_verified": bool(canonical_manifest_verified),
            "curated_path": _portable_path(curated_file) if curated_file else None,
            "curated_sha256": _sha256(curated_file) if curated_file else None,
            "curated_validation": curated_report,
        },
        "environment": _environment(),
    }
    _assert_finite_json(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(DATASETS))
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_REGISTRY),
        default=None,
        help="default: dataset registry (logistic for PBMC open-set, otherwise svm)",
    )
    parser.add_argument("--data", type=Path, default=None, help="curated training AnnData")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--final",
        action="store_true",
        help="required acknowledgement for test scoring; invalid for validation",
    )
    parser.add_argument("--features", choices=("hvg", "all", "curated"), default="hvg")
    parser.add_argument(
        "--reject-threshold",
        type=float,
        default=None,
        help=(
            "diagnostic override only; marks output non-comparable and is "
            "forbidden with --final (canonical open-set threshold is 0.70)"
        ),
    )
    parser.add_argument(
        "--device",
        default=None,
        metavar="{cpu,cuda,cuda:N}",
        help=(
            f"device for the neural models {NEURAL}; CPU is the frozen recipe. --device cuda "
            "(or cuda:N to pick a card on a multi-GPU host) is supported but marks the run "
            "benchmark_comparable=false. CUDA_VISIBLE_DEVICES=N is the more robust way to "
            "pin a card when several runs share a host"
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-train-cells", type=int, default=None, help="diagnostic only")
    parser.add_argument("--max-eval-cells", type=int, default=None, help="diagnostic only")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    try:
        result = run(
            args.dataset,
            args.model,
            split=args.split,
            final=args.final,
            curated_path=args.data,
            features=args.features,
            rejection_threshold=args.reject_threshold,
            seed=args.seed,
            max_train_cells=args.max_train_cells,
            max_eval_cells=args.max_eval_cells,
            device=args.device,
            data_dir=args.data_dir,
        )
    except (ValueError, PermissionError) as exc:
        parser.error(str(exc))
    headline = result["reported_metric"]
    score = result["metrics"][headline]
    print(
        f"[{result['dataset']} | {result['model']} | {result['evaluation_split']}] "
        f"{headline}={score:.4f} accuracy={result['metrics']['accuracy']:.4f} "
        f"coverage_guard={result['coverage_guard']['passed']}"
    )
    if args.out:
        _write_json(result, args.out)
        print(f"[written] {args.out}")
    else:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
