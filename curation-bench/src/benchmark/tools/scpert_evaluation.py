"""Single-cell perturbation (scpert) evaluation backend + submission validation.

The curation-bench root venv has no anndata; the curation-train vendor venv does.
So both entry points here SHELL the train venv's python to run
``curation_train/scpert_eval_entry.py`` (the same venv that fits the model),
mirroring how ``text_evaluation`` shells the eval venv.

- ``validate_submission`` — runs in the agent container (submit is unguarded);
  checks the curated ``.h5ad`` is a TRAIN subset with no ``test`` cells.
- ``run_evaluation`` — runs in the compute stage; unpickles the fitted model and
  scores the held-out TEST split, returning the canonical eval contract.

The suite's per-iteration score is ``accuracy = mean(normalized.values())``; we
put the **headline only** in ``normalized`` (``cosine_logfc``) so the agent
optimizes it, and report all metrics in ``results``. The six metrics point in
opposite directions (cosine/pearson/DES higher is better; rmse/rank_rmse lower),
so they must never be averaged into the headline.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

HEADLINE = "cosine_logfc"


def _train_python() -> str:
    """The interpreter with anndata: prefer an explicit scpert override, else the
    stage-exported curation-train venv, else this interpreter."""
    for var in ("BENCHMARK_SCPERT_VENV", "BENCHMARK_TRAIN_VENV"):
        venv = os.environ.get(var)
        if venv:
            py = Path(venv).expanduser() / "bin" / "python"
            if py.exists():
                return str(py)
    return sys.executable


def _entry_script() -> str:
    # tools/scpert_evaluation.py -> src/benchmark -> src -> curation-bench
    root = Path(__file__).resolve().parents[3]
    return str(
        root / "vendor" / "curation-train" / "src" / "curation_train" / "scpert_eval_entry.py"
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
            "error": f"scpert entry failed (returncode={proc.returncode}): "
            f"{(proc.stderr or '')[-800:]}"
        }


def validate_submission(
    path: str | Path, *, target_rows: int | None = None, required_columns=None
) -> dict[str, Any]:
    """AnnData submission check (train subset, no test cells, and — when the task
    sets a fixed budget — n_obs == target_rows, EXACT, matching the text/vlm
    domains' submission.py rule). The agent must submit exactly target_rows cells."""
    args = ["validate", "--submission", str(path)]
    if target_rows:
        args += ["--target-rows", str(int(target_rows))]
    res = _run_entry(args)
    if res.get("ok"):
        return {
            "status": "submitted",
            "n_rows": res.get("n_obs"),
            "submission_path": str(path),
        }
    return {"status": "failed", "error": res.get("error") or "scpert submission validation failed"}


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
        return {
            "status": "failed",
            "results_dir": str(results_dir),
            "results": {},
            "normalized": {},
            "accuracy": 0.0,
            "error": "scpert eval requires eval_config.eval_options.dataset_name",
        }
    if not eval_data_dir:
        return {
            "status": "failed",
            "results_dir": str(results_dir),
            "results": {},
            "normalized": {},
            "accuracy": 0.0,
            "error": "scpert eval requires eval_data_dir (the dir holding <dataset>.h5ad)",
        }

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
        return {
            "status": "failed",
            "results_dir": str(results_dir),
            "results": metrics or {},
            "normalized": {},
            "accuracy": 0.0,
            "error": res.get("error") or "scpert eval produced no metrics",
        }

    headline = metrics.get(HEADLINE)
    if headline is None:
        return {
            "status": "failed",
            "results_dir": str(results_dir),
            "results": metrics,
            "normalized": {},
            "accuracy": 0.0,
            "error": f"scpert eval missing headline metric {HEADLINE!r}",
        }

    (results_dir / "results.json").write_text(json.dumps(metrics, indent=2))
    return {
        "status": "completed",
        "results_dir": str(results_dir),
        "results": metrics,  # all metrics for the agent
        "normalized": {HEADLINE: float(headline)},  # headline only -> accuracy = cosine_logfc
        "accuracy": float(headline),
        "error": None,
    }
