"""Non-coding variant-effect (ncvar) evaluation backend + submission validation.

Mirrors ``sccelltype_evaluation``: the curation-bench root venv lacks the package's deps, so
both entry points SHELL the bio venv's python to run ``curation_train/ncvar_eval_entry.py``
(the same venv the trainer uses).

- ``validate_submission`` — runs in the agent container (submit is unguarded); a light check
  that the curated **parquet** is a TRAIN subset with the required columns, an unnamed index,
  a non-categorical ``variant_id``, and — under a fixed budget — EXACTLY ``target_rows`` rows.
  The full byte-level contract (dtypes, immutable columns, composition floors) needs the
  canonical file and is enforced by the package's own ``validate_curated`` in the eval stage.
- ``run_evaluation`` — runs in the compute stage; fits the frozen model on the curated train
  rows and scores the ``val`` split, returning the canonical eval contract.

Headline: ``auprc``.
The package also reports a scale-free companion, ``auprc_lift`` (auPRC / positive rate),
surfaced by the entry as ``comparable_metric_value``.

Two guards force the tracked score to 0 (raw values stay in ``results`` for diagnosis):
``score_valid == false``, and a non-zero ``train_eval_chromosome_overlap`` — the splits are chromosome-disjoint; a non-zero overlap means train and eval share
a chromosome and the score is not a transfer measurement.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

HEADLINE = "auprc"


def _train_python() -> str:
    """The interpreter with anndata: prefer the explicit scpert override, else the
    stage-exported curation-train venv, else this interpreter."""
    for var in ("BENCHMARK_SCPERT_VENV", "BENCHMARK_TRAIN_VENV"):
        venv = os.environ.get(var)
        if venv:
            py = Path(venv).expanduser() / "bin" / "python"
            if py.exists():
                return str(py)
    return sys.executable


def _entry_script() -> str:
    # tools/ncvar_evaluation.py -> src/benchmark -> src -> curation-bench
    root = Path(__file__).resolve().parents[3]
    return str(
        root / "vendor" / "curation-train" / "src" / "curation_train" / "ncvar_eval_entry.py"
    )


def _run_entry(args: list[str]) -> dict[str, Any]:
    cmd = [_train_python(), _entry_script(), *args]
    proc = subprocess.run(cmd, text=True, capture_output=True, env=os.environ.copy())
    out = (proc.stdout or "").strip()
    last = out.splitlines()[-1] if out else ""
    try:
        return json.loads(last)
    except (ValueError, IndexError):
        return {
            "error": f"ncvar entry failed (returncode={proc.returncode}): "
            f"{(proc.stderr or '')[-800:]}"
        }


def validate_submission(
    path: str | Path, *, target_rows: int | None = None, required_columns=None
) -> dict[str, Any]:
    """Parquet submission check (train subset, required columns, unnamed index,
    non-categorical variant_id, and — under a fixed budget — n_rows == target_rows EXACT)."""
    args = ["validate", "--submission", str(path)]
    if target_rows:
        args += ["--target-rows", str(int(target_rows))]
    res = _run_entry(args)
    if res.get("ok"):
        return {
            "status": "submitted",
            "n_rows": res.get("n_rows"),
            "submission_path": str(path),
        }
    return {"status": "failed", "error": res.get("error") or "ncvar submission validation failed"}


def run_evaluation(
    model_path: str,
    model_key: str,
    eval_config: Any,
    output_dir: str | Path,
    *,
    eval_data_dir: str | None = None,
) -> dict[str, Any]:
    results_dir = Path(output_dir) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    opts = getattr(eval_config, "eval_options", None) or {}
    dataset = opts.get("dataset_name")
    if not dataset:
        return _failed(results_dir, "ncvar eval requires eval_config.eval_options.dataset_name")
    if not eval_data_dir:
        return _failed(results_dir, "ncvar eval requires eval_data_dir (the dir holding <dataset>.parquet)")

    res = _run_entry(
        [
            "eval",
            "--model-path", str(model_path),
            "--data-dir", str(eval_data_dir),
            "--dataset", str(dataset),
            "--out", str(results_dir),
        ]
    )
    metrics = res.get("results")
    if not metrics or res.get("error"):
        return _failed(results_dir, res.get("error") or "sccelltype eval produced no metrics",
                       results=metrics or {})

    # The entry names its own headline (`reported_metric`, e.g. overall_score) and its value
    # (`reported_metric_value`), so this backend need not hardcode the key.
    metric_name = metrics.get("reported_metric") or HEADLINE
    headline = metrics.get("reported_metric_value", metrics.get(HEADLINE))
    score_valid = bool(metrics.get("score_valid", True))
    leak = metrics.get("train_eval_chromosome_overlap")
    leaked = leak is not None and int(leak) != 0
    # Three ways the tracked score is forced to 0 (raw values stay in `results` for the agent
    # to diagnose): a missing headline (null from a NaN score), the package's own
    # `score_valid` guard, and the leakage guard — a curation that puts evaluation
    # chromosomes into training measured the wrong thing and must not be bankable.
    if headline is None or not score_valid or leaked:
        accuracy = 0.0
        metrics.setdefault(
            "score_invalid_reason",
            "headline missing" if headline is None
            else ("score_valid is false" if not score_valid
                  else "train_eval_chromosome_overlap={} (expected 0)".format(leak)),
        )
    else:
        accuracy = float(headline)

    (results_dir / "results.json").write_text(json.dumps(metrics, indent=2))
    return {
        "status": "completed",
        "results_dir": str(results_dir),
        "results": metrics,  # all metrics for the agent
        "normalized": {metric_name: accuracy},  # headline only -> accuracy
        "accuracy": accuracy,
        "error": None,
    }


def _failed(results_dir: Path, error: str, results: dict | None = None) -> dict[str, Any]:
    return {
        "status": "failed",
        "results_dir": str(results_dir),
        "results": results or {},
        "normalized": {},
        "accuracy": 0.0,
        "error": error,
    }
