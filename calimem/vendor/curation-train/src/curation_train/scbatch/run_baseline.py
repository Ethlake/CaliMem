#!/usr/bin/env python
"""Train a frozen, label-blind integrator on (curated) training cells and score held-out cells.

The scored contract is **inductive reference mapping**: the integrator is fit on the
curated training cells alone and the evaluation cells are projected through the fitted map.
Cell-type labels reach the scorer and nothing else.

    # iteration 1 reference -- the uncurated training set, same model you will curate for:
    python run_baseline.py pancreas --model harmony --split val

    # the curation loop -- the only changed input is a validated train-only artifact:
    python run_baseline.py pancreas --model harmony --data curated_train.h5ad --split val

    # once, after the curation is locked on validation:
    python run_baseline.py pancreas --model harmony --data curated_train.h5ad \
        --split test --final --out final.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import threading
import time
import warnings
from functools import lru_cache
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse

from data.load import CURATED_ARTIFACT_RULES, DATASETS, ROOT, load_dataset, path as dataset_path
from data.validate import validate_curated, validate_standard
from metrics import METRICS_VERSION, compute_metrics
from models import CORRECTORS, MODELS, NEURAL, IntegrationInput, make_model
from models.pca import UnintegratedPCA

MODEL_CONFIG = json.loads((ROOT / "configs" / "models.json").read_text(encoding="utf-8"))
METRIC_CONFIG = json.loads((ROOT / "configs" / "metrics.json").read_text(encoding="utf-8"))


class RunnerGateError(RuntimeError):
    """A benchmark-protocol gate refused the run.

    Distinct from an argparse usage error and from an internal crash, so a leakage-boundary
    rejection is never rendered as `usage: run_baseline.py ...` with a full banner.
    """


def _portable_path(file_path: Path) -> str:
    """Use task-relative POSIX paths for internal artifacts, absolute paths otherwise."""

    resolved = file_path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _matrix(adata: ad.AnnData, feature_mask: np.ndarray, layer: str | None):
    source = adata.X if layer is None or layer == "X" else adata.layers[layer]
    value = source[:, feature_mask]
    return value.tocsr() if sparse.issparse(value) else np.asarray(value, dtype=np.float32)


_NEURAL_COMMON = ("latent_dim", "hidden", "n_layers", "epochs", "batch_size",
                  "learning_rate", "weight_decay", "device")


def _model_kwargs(name: str, seed: int, device: str | None = None) -> dict:
    common = MODEL_CONFIG["common"]
    result = {"n_components": int(common["n_components"]), "seed": int(seed)}
    tunable = {
        "harmony": ("max_iter", "n_clusters", "sigma", "theta", "ridge_lambda"),
        "cvae": _NEURAL_COMMON + ("kl_weight", "warmup_epochs"),
        "mmd": _NEURAL_COMMON + ("mmd_weight", "warmup_epochs"),
    }.get(name, ())
    result.update({key: MODEL_CONFIG[name][key] for key in tunable})
    if name in NEURAL and device is not None:
        # `--device` overrides the frozen CPU default. The override is recorded and the
        # run is marked device-specific rather than silently compared against CPU numbers.
        result["device"] = device
    return result


@lru_cache(maxsize=8)
def _file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sequence_sha256(values) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _config_sha256() -> str:
    """Hash the frozen scoring rule itself.

    `configs/` holds the 60/40 weights, the collapse-guard floor, the neighbour counts and
    every model hyperparameter. Hashing the data, split and feature mask while leaving the
    scoring rule unhashed would let an edit there change every score with no audit trail.

    Keys whose name starts with `_` are DOCUMENTATION -- `_roster_note`, `_tuning_note`,
    `_parameter_provenance`, `_comment` -- and are stripped before hashing. They explain the
    rule; they are not the rule. Hashing them would mean that improving a comment invalidates
    every committed result and every published comparison, which would make the package
    hostile to exactly the kind of documentation it depends on. Every operative value is
    still hashed, so a changed threshold, weight or hyperparameter still changes the digest.
    """

    def _strip_docs(value):
        if isinstance(value, dict):
            return {k: _strip_docs(v) for k, v in value.items() if not k.startswith("_")}
        if isinstance(value, list):
            return [_strip_docs(v) for v in value]
        return value

    digest = hashlib.sha256()
    for name in ("datasets.json", "metrics.json", "models.json"):
        payload = json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))
        digest.update(
            json.dumps(_strip_docs(payload), sort_keys=True, separators=(",", ":")).encode()
        )
    return digest.hexdigest()


def _package_versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    # `torch` belongs here even though only two models need it: a `--device cuda` number is
    # device- AND build-specific, so a result that records the card but not the torch/CUDA
    # build it was produced with cannot be reproduced on another host.
    for package in ("numpy", "scipy", "pandas", "anndata", "scanpy", "scikit-learn", "torch"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def _json_safe(value):
    """Recursively convert NumPy values and nonfinite floats to standards-valid JSON."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _memory_mb() -> float | None:
    try:
        import psutil

        return float(psutil.Process().memory_info().rss / (1024**2))
    except ImportError:
        return None


def _with_peak_memory(callable_):
    """Run one callable while sampling process RSS; return value, elapsed, peak MB."""
    stop = threading.Event()
    samples: list[float] = []

    def sample() -> None:
        while not stop.wait(0.05):
            value = _memory_mb()
            if value is not None:
                samples.append(value)

    initial = _memory_mb()
    if initial is not None:
        samples.append(initial)
    monitor = threading.Thread(target=sample, name="rss-monitor", daemon=True)
    monitor.start()
    started = time.perf_counter()
    try:
        result = callable_()
    finally:
        elapsed = time.perf_counter() - started
        stop.set()
        monitor.join(timeout=1.0)
        final = _memory_mb()
        if final is not None:
            samples.append(final)
    return result, elapsed, max(samples) if samples else None


def _resolve_feature_mask(canonical: ad.AnnData, feature_source, mode: str) -> tuple[np.ndarray, str]:
    """Resolve the gene mask EXPLICITLY.

    `--features` is a declared choice, never inferred from whether a curated file happened
    to carry a mask: silently switching the feature panel because an artifact contained an
    extra column made row-selection and feature-selection experiments indistinguishable in
    the result record.
    """
    rules = CURATED_ARTIFACT_RULES
    if mode == "default":
        mask = canonical.var["highly_variable"].astype(bool).to_numpy()
        key = "highly_variable"
    elif mode == "all":
        mask = np.ones(canonical.n_vars, dtype=bool)
        key = "all"
    elif mode == "curated":
        if "curation_selected" not in feature_source:
            raise RunnerGateError(
                "--features curated requires var['curation_selected'] in the --data artifact"
            )
        mask = feature_source["curation_selected"].astype(bool).to_numpy()
        key = "curation_selected"
    else:  # pragma: no cover - argparse constrains this
        raise RunnerGateError(f"unknown feature mode {mode!r}")
    selected = int(mask.sum())
    minimum = int(rules["min_selected_features"])
    maximum = int(rules["max_selected_features"])
    if selected < minimum:
        raise RunnerGateError(
            f"feature mask selects {selected} genes; the frozen recipe needs at least {minimum}"
        )
    if mode == "curated" and selected > maximum:
        # The uncurated baseline runs on `n_highly_variable` genes. A curated mask that
        # quietly widens the panel changes the frozen recipe, not the data, and the two
        # runs are then not comparable.
        raise RunnerGateError(
            f"curated feature mask selects {selected} genes; the frozen feature budget is "
            f"{maximum} (the canonical `highly_variable` panel size)"
        )
    return mask, key


def run_one(
    name: str,
    model_name: str,
    *,
    split: str = "val",
    curated_path: Path | None = None,
    features: str = "default",
    layer: str | None = None,
    seed: int = 0,
    final: bool = False,
    mode: str = "inductive",
    device: str | None = None,
) -> dict:
    if split == "test" and not final:
        raise RunnerGateError("test is locked during iteration; pass --final after freezing curation")
    if final and split != "test":
        raise RunnerGateError("--final acknowledges the single test evaluation; use it only with --split test")
    if split not in {"val", "test"}:
        raise RunnerGateError("split must be 'val' or 'test'")
    if mode not in {"inductive", "transductive"}:
        raise RunnerGateError("mode must be 'inductive' (scored) or 'transductive' (diagnostic)")
    if mode == "transductive" and final:
        raise RunnerGateError(
            "the transductive path is a diagnostic and is not a comparable benchmark score; "
            "the final test run must use the scored inductive contract"
        )

    canonical = load_dataset(name)
    validate_standard(canonical, name, deep=final)
    canonical_train = canonical[canonical.obs["split"].astype(str) == "train"]
    if curated_path is None:
        train = canonical_train.copy()
        curated_info = None
        feature_source = canonical.var
    else:
        curated = ad.read_h5ad(curated_path)
        curated_info = validate_curated(canonical, curated, name)
        train = curated
        feature_source = curated.var
    evaluation = canonical[canonical.obs["split"].astype(str) == split].copy()
    if evaluation.n_obs < 3:
        raise RunnerGateError(f"{name} {split} split has fewer than three cells")

    if layer not in (None, "X") and layer not in train.layers:
        raise RunnerGateError(f"layer {layer!r} not present in training data")
    if layer not in (None, "X") and layer not in evaluation.layers:
        raise RunnerGateError(f"layer {layer!r} not present in immutable evaluation data")
    if layer == "counts" and not bool(canonical.uns["schema"]["allow_count_models"]):
        raise RunnerGateError(f"{name} does not have a uniformly valid integer count layer")

    feature_mask, feature_key = _resolve_feature_mask(canonical, feature_source, features)

    reference = IntegrationInput(
        X=_matrix(train, feature_mask, layer),
        batch=train.obs["batch"].astype(str).to_numpy(),
        obs_names=train.obs_names.to_numpy().astype(str),
        var_names=canonical.var_names.to_numpy()[feature_mask].astype(str),
    )
    query = IntegrationInput(
        X=_matrix(evaluation, feature_mask, layer),
        batch=evaluation.obs["batch"].astype(str).to_numpy(),
        obs_names=evaluation.obs_names.to_numpy().astype(str),
        var_names=canonical.var_names.to_numpy()[feature_mask].astype(str),
    )
    # Cell-type labels are read here and handed only to the scorer. They are never present
    # in an IntegrationInput, so no model can reach them even by accident.
    hidden_eval_labels = evaluation.obs["cell_type"].astype(str).to_numpy()
    eval_batches = evaluation.obs["batch"].astype(str).to_numpy()

    with warnings.catch_warnings(record=True) as warning_log:
        warnings.simplefilter("always")
        # `pcr_comparison` needs an uncorrected reference for the SAME query rows. It is
        # computed through the canonical `highly_variable` panel and the canonical training
        # reference, NOT through the agent's mask and curated cells, so the denominator of
        # (before - after)/before is fixed and cannot be moved by curation.
        pcr_mask, _ = _resolve_feature_mask(canonical, canonical.var, "default")
        pcr_reference = IntegrationInput(
            X=_matrix(canonical_train, pcr_mask, layer),
            batch=canonical_train.obs["batch"].astype(str).to_numpy(),
            obs_names=canonical_train.obs_names.to_numpy().astype(str),
            var_names=canonical.var_names.to_numpy()[pcr_mask].astype(str),
        )
        pcr_query = IntegrationInput(
            X=_matrix(evaluation, pcr_mask, layer),
            batch=eval_batches,
            obs_names=evaluation.obs_names.to_numpy().astype(str),
            var_names=canonical.var_names.to_numpy()[pcr_mask].astype(str),
        )
        before = (
            UnintegratedPCA(**_model_kwargs("pca", int(METRIC_CONFIG["random_seed"])))
            .fit(pcr_reference)
            .transform(pcr_query)
            .embedding
        )

        model = make_model(model_name, **_model_kwargs(model_name, seed, device))
        if mode == "inductive":
            def _run():
                return model.fit(reference).transform(query)
        else:
            # Diagnostic only: fit on the union, then keep the evaluation rows.
            union = IntegrationInput(
                X=(
                    sparse.vstack([reference.X, query.X], format="csr")
                    if sparse.issparse(reference.X) and sparse.issparse(query.X)
                    else np.vstack([
                        reference.X.toarray() if sparse.issparse(reference.X) else reference.X,
                        query.X.toarray() if sparse.issparse(query.X) else query.X,
                    ])
                ),
                batch=np.concatenate([reference.batch, query.batch]),
                obs_names=np.concatenate([reference.obs_names, query.obs_names]),
                var_names=reference.var_names,
            )
            start = reference.X.shape[0]

            def _run():
                joint = model.fit_transform(union)
                from models.base import IntegrationResult

                return IntegrationResult(
                    joint.embedding[start:], joint.metadata, query.obs_names.copy()
                )

        integrated, elapsed, peak_rss = _with_peak_memory(_run)
        integrated.validate(query.X.shape[0], query.obs_names)
        eval_embedding = integrated.embedding

        scores = compute_metrics(
            eval_embedding,
            eval_batches,
            hidden_eval_labels,
            embedding_before=before,
            neighbor_k=int(METRIC_CONFIG["neighbor_k"]),
            lisi_k=int(METRIC_CONFIG["lisi_k"]),
            silhouette_sample_size=int(METRIC_CONFIG["silhouette_sample_size"]),
            minimum_collapse_guard=float(METRIC_CONFIG["minimum_collapse_guard"]),
            # The scorer's seed is FROZEN in configs/metrics.json and is deliberately not
            # the CLI --seed: --seed selects the model recipe's randomness, and letting it
            # also reseed the evaluator would make the evaluator part of the search space.
            seed=int(METRIC_CONFIG["random_seed"]),
            dataset=name,
        )
    # Warnings are DEDUPLICATED with a count, not listed one per occurrence.
    #
    # This is not cosmetic. torch emits one `UserWarning` per non-deterministic op when
    # `CUBLAS_WORKSPACE_CONFIG` is unset, which on a `--device cuda` pancreas run is tens of
    # thousands of copies of the same sentence: measured, the verbatim list produced a
    # **104 MB result file** for a run whose scores are a few kilobytes. A result record that
    # large is unusable as evidence -- it will not fit in a diff, a review, or most JSON
    # viewers -- and the information content of the 40,000th copy is zero. The distinct
    # message and how many times it fired is the whole signal, and `n_warnings` preserves
    # the total so nothing is silently lost.
    _counts: dict[tuple[str, str], int] = {}
    for item in warning_log:
        key = (item.category.__name__, str(item.message))
        _counts[key] = _counts.get(key, 0) + 1
    runtime_warnings = [
        {"category": category, "message": message, "count": count}
        for (category, message), count in sorted(_counts.items(), key=lambda kv: -kv[1])
    ]
    train_retention = float(train.n_obs / max(canonical_train.n_obs, 1))
    scores.update(
        {
            "dataset": name,
            "model": model_name,
            "model_backend": integrated.metadata.get("backend"),
            "is_negative_control": model_name not in CORRECTORS,
            "mode": mode,
            # `pca` applies no batch correction: its score measures the raw feature
            # geometry, so "curating for pca" optimizes a control rather than an
            # integration result. Measured on pancreas/val, shrinking the reference to 1%
            # RAISES the pca score by +0.09 while it costs combat -0.08 and harmony -0.20.
            # The run still executes and is still reported -- it is simply not a
            # comparable curation result.
            "benchmark_comparable": bool(
                mode == "inductive"
                and not (model_name not in CORRECTORS and curated_path is not None)
                # A GPU run is reproducible on that machine but not necessarily on another,
                # so it is not pooled with the frozen CPU recipe's numbers.
                and integrated.metadata.get("device_is_frozen_default", True)
            ),
            "split": split,
            "final": bool(final),
            "n_train_cells": int(train.n_obs),
            "n_canonical_train_cells": int(canonical_train.n_obs),
            "train_retention": train_retention,
            "n_eval_cells": int(evaluation.n_obs),
            "n_features": int(feature_mask.sum()),
            "features": features,
            "feature_mask": feature_key,
            "feature_mask_hash": _sequence_sha256(canonical.var_names.to_numpy()[feature_mask]),
            "feature_overlap_with_canonical_hvg": float(
                np.mean(feature_mask & canonical.var["highly_variable"].astype(bool).to_numpy())
                / max(float(np.mean(feature_mask)), 1e-12)
            ),
            "split_hash": _sequence_sha256(
                f"{cell_id}={split_value}"
                for cell_id, split_value in zip(canonical.obs_names, canonical.obs["split"].astype(str))
            ),
            "eval_ids_hash": _sequence_sha256(evaluation.obs_names),
            "layer": "X" if layer in (None, "X") else layer,
            "row_coverage": float(len(eval_embedding) / max(evaluation.n_obs, 1)),
            "seed": int(seed),
            "metric_seed": int(METRIC_CONFIG["random_seed"]),
            "is_neural": model_name in NEURAL,
            "device": integrated.metadata.get("device", "cpu"),
            "device_fingerprint": integrated.metadata.get("device_fingerprint"),
            "device_name": (integrated.metadata.get("device_fingerprint") or {}).get("device_name"),
            "backend_state": integrated.metadata.get("backend_state"),
            "device_is_frozen_default": bool(
                integrated.metadata.get("device_is_frozen_default", True)
            ),
            "metrics_version": METRICS_VERSION,
            "config_sha256": _config_sha256(),
            "elapsed_seconds": float(elapsed),
            "peak_rss_mb": peak_rss,
            "runtime_warnings": runtime_warnings,
            "n_warnings": int(sum(entry["count"] for entry in runtime_warnings)),
            "model_metadata": integrated.metadata,
            "curated": curated_info,
            "path_semantics": "relative_to_task_root_when_internal_else_absolute",
            "canonical_path": _portable_path(dataset_path(name)),
            "canonical_sha256": _file_sha256(dataset_path(name)),
            "curated_path": _portable_path(curated_path) if curated_path is not None else None,
            "curated_sha256": _file_sha256(curated_path) if curated_path is not None else None,
        }
    )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=tuple(DATASETS), help="exactly one dataset")
    parser.add_argument("--model", nargs="+", choices=tuple(MODELS), default=["harmony"])
    parser.add_argument("--data", type=Path, help="one train-only curated H5AD")
    parser.add_argument("--features", choices=("default", "all", "curated"), default="default",
                        help="gene panel: 'default' = the canonical 2,000 train-derived HVGs")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--final", action="store_true",
                        help="required acknowledgement for the single test evaluation")
    parser.add_argument("--mode", choices=("inductive", "transductive"), default="inductive",
                        help="'inductive' (scored) fits on curated train and projects eval; "
                             "'transductive' fits on their union and is a NON-COMPARABLE diagnostic")
    parser.add_argument("--layer", default=None, help="X (default) or a named layer")
    parser.add_argument("--seed", type=int, default=int(MODEL_CONFIG["common"]["random_seed"]),
                        help="model recipe seed; the scorer's seed is frozen in configs/metrics.json")
    parser.add_argument("--device", default=None, metavar="{cpu,cuda,cuda:N}",
                        help="neural models only. The frozen recipe pins cpu; --device cuda (or "
                             "cuda:N to pick a card on a multi-GPU host) runs on the GPU and marks "
                             "the result device-specific (benchmark_comparable=false) because kernel "
                             "selection varies by card and driver. CUDA_VISIBLE_DEVICES=N is the "
                             "more robust way to pin a card when several runs share a host")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.features == "curated" and args.data is None:
        parser.error("--features curated requires --data")

    results: dict[str, dict] = {args.dataset: {}}
    try:
        for model_name in args.model:
            score = run_one(
                args.dataset,
                model_name,
                split=args.split,
                curated_path=args.data,
                features=args.features,
                layer=args.layer,
                seed=args.seed,
                final=args.final,
                mode=args.mode,
                device=args.device,
            )
            results[args.dataset][model_name] = score
            print(
                f"[{args.dataset:8s} | {model_name:7s} | {args.mode[:5]} | {args.split}] "
                f"overall={score['overall_score']:.3f} bio={score['bio_score']:.3f} "
                f"batch={score['batch_score']:.3f} guard={score['collapse_guard']:.3f} "
                f"pass={score['collapse_guard_pass']} "
                f"Ntrain={score['n_train_cells']} ({score['train_retention']:.1%}) "
                f"Neval={score['n_eval_cells']} time={score['elapsed_seconds']:.1f}s "
                f"[{score['model_backend']}]"
                + (f" dev={score['device']}" if score["is_neural"] else "")
                + (f" [{score.get('device_name')}]"
                   if score["is_neural"] and score.get("device_name") else "")
            )
            if not score["benchmark_comparable"]:
                if args.mode != "inductive":
                    reason = "the transductive path is a diagnostic"
                elif not score["device_is_frozen_default"]:
                    reason = (f"this ran on {score['device']}; the frozen recipe pins cpu and GPU "
                              f"numbers are device-specific")
                else:
                    reason = f"'{model_name}' is the unintegrated negative control, not a curation target"
                print(f"  ! NOT a comparable benchmark score: {reason}.", file=sys.stderr)
    except RunnerGateError as error:
        # A protocol gate, not a usage error and not a crash: no argparse banner, no
        # traceback, and a distinct exit code so a harness can tell the three apart.
        print(f"benchmark gate refused this run: {error}", file=sys.stderr)
        raise SystemExit(3)

    payload = {
        "schema_version": "2.0.0",
        "task": "sc_batch_integration",
        "contract": "inductive reference mapping",
        "platform": platform.platform(),
        "python": sys.version,
        "package_versions": _package_versions(),
        "command": sys.argv,
        "results": results,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.out.with_suffix(args.out.suffix + ".tmp")
        temporary.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporary, args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
