from __future__ import annotations

import json
import logging
import math
from numbers import Number
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from ..core.model_registry import get_model
from ..core.task import EvalConfig
from ..core.uv_runtime import resolve_uv_command

logger = logging.getLogger(__name__)

_BENCHMARK_MAX = {
    "AI2D_TEST": 100.0,
    "ChartQA_TEST": 100.0,
    "HallusionBench": 100.0,
    "LLaVABench": 100.0,
    "MMBench": 100.0,
    "MMBench_DEV_EN": 100.0,
    "MMMU_DEV_VAL": 100.0,
    "MMStar": 100.0,
    "MMVet": 100.0,
    "MathVista_MINI": 100.0,
    "OCRBench": 1000.0,
    "POPE": 100.0,
}


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, Number):
        numeric = float(value)
    else:
        try:
            numeric = float(str(value))
        except (TypeError, ValueError):
            return None
    return numeric if math.isfinite(numeric) else None


def _extract_score(value: Any) -> float | None:
    direct = _finite_float(value)
    if direct is not None:
        return direct
    if not isinstance(value, dict):
        return None

    for key in ("score", "accuracy", "Overall", "overall", "Final Score"):
        score = _finite_float(value.get(key))
        if score is not None:
            return score

    hallusion_parts = [
        _finite_float(value.get(key))
        for key in ("aAcc", "fAcc", "qAcc")
    ]
    hallusion_parts = [score for score in hallusion_parts if score is not None]
    if hallusion_parts:
        return sum(hallusion_parts) / len(hallusion_parts)

    categories = value.get("Category")
    acc = value.get("acc")
    if isinstance(categories, dict) and isinstance(acc, dict):
        for idx, name in categories.items():
            if str(name).lower() == "overall":
                score = _finite_float(acc.get(idx))
                if score is not None:
                    return score

    score = _finite_float(acc)
    if score is not None:
        return score

    row_scores: list[float] = []
    for child in value.values():
        if not isinstance(child, dict):
            continue
        score = _extract_score(child)
        if score is None:
            continue
        split = str(child.get("split", "")).strip().lower()
        if split == "overall":
            return score
        row_scores.append(score)
    if row_scores:
        return row_scores[0]
    return None


# ── Benchmark-aware extraction ───────────────────────────────────────────────
#
# VLMEvalKit's `results.json` shapes vary by benchmark and by run size, because
# `run.py` transposes the result DataFrame when it has fewer rows than columns
# before `DataFrame.to_dict()` (which writes `{column -> {index -> value}}`).
# So the same benchmark can be serialized column-oriented OR row-oriented, and
# MCQ benchmarks emit multiple split rows. A generic "first score wins" parser
# silently drops HallusionBench, picks the wrong split, and mis-scales the MCQ
# fractions. We normalize orientation, then extract per-benchmark with the
# paper's Table 17 conventions.


def _is_index_key(key: Any) -> bool:
    """True if a dict key looks like a DataFrame row index (e.g. "0", "1")."""
    return str(key).lstrip("-").isdigit()


def _transpose_columns(columns: dict[str, Any]) -> list[dict[str, Any]]:
    """Column-oriented `{col: {idx: val}}` -> list of row dicts `[{col: val}]`."""
    indices: list[Any] = []
    for inner in columns.values():
        if isinstance(inner, dict):
            for idx in inner:
                if idx not in indices:
                    indices.append(idx)
    rows: list[dict[str, Any]] = []
    for idx in indices:
        row = {
            col: inner.get(idx)
            for col, inner in columns.items()
            if isinstance(inner, dict)
        }
        rows.append(row)
    return rows


def _rows(value: Any) -> list[dict[str, Any]]:
    """Normalize a benchmark result value into a list of row dicts.

    Handles the three shapes VLMEvalKit emits:
    - row-oriented   `{"0": {...}, "1": {...}}`         (outer keys are indices)
    - column-oriented`{"split": {"0": ..}, "aAcc": {..}}`(outer keys are fields)
    - flat scalar    `{"Final Score": 239, ...}`        (OCRBench)
    """
    if not isinstance(value, dict):
        return []
    vals = list(value.values())
    if vals and all(isinstance(v, dict) for v in vals):
        if all(_is_index_key(k) for k in value.keys()):
            return [v for v in vals]
        return _transpose_columns(value)
    return [value]


# VLMEvalKit labels the per-row split/category under different column names by
# benchmark: "split" (MCQ, Hallusion, LLaVABench), "Category" (MMVet),
# "Task&Skill" (MathVista).
_LABEL_KEYS = ("split", "Category", "Task&Skill")


def _row_label(row: dict[str, Any]) -> str:
    for key in _LABEL_KEYS:
        if key in row and row[key] is not None:
            return str(row[key]).strip().lower()
    return ""


def _select_row(rows: list[dict[str, Any]], label: str | None) -> dict[str, Any] | None:
    """Pick the row matching ``label`` (across known label columns).

    Falls back to an ``overall`` row, then the first row.
    """
    if not rows:
        return None
    if label:
        for row in rows:
            if _row_label(row) == label.lower():
                return row
    for row in rows:
        if _row_label(row) == "overall":
            return row
    return rows[0]


# kind: how to read the display-scale value (the same scale the agent ledger and
# paper Table 17 use); label: which row to select (matched across _LABEL_KEYS).
# Display value / _BENCHMARK_MAX gives the canonical [0,1] normalized value.
#
# MMVet / MathVista_MINI / LLaVABench shapes verified against VLMEvalKit
# evaluate() (column-oriented; "Overall"/"overall" row): MMVet/MathVista report
# `acc` (0-100); LLaVABench reports `Relative Score (main)` (~0-100, the Table 17
# "score reported by VLMEvalKit"; can exceed 100 when the model beats the GPT-4
# reference, so the normalized value may exceed 1.0 — fine for pre-init).
_BENCHMARK_SPEC: dict[str, dict[str, Any]] = {
    "HallusionBench": {"kind": "hallusion", "label": "Overall"},
    "MMBench": {"kind": "mcq", "label": "dev"},
    "MMBench_DEV_EN": {"kind": "mcq", "label": "dev"},
    "MMMU_DEV_VAL": {"kind": "mcq", "label": "validation"},
    "MMStar": {"kind": "mcq", "label": None},
    "OCRBench": {"kind": "ocrbench"},
    "MMVet": {"kind": "labeled", "label": "Overall", "value_keys": ("acc", "Overall", "score")},
    "MathVista_MINI": {"kind": "labeled", "label": "Overall", "value_keys": ("acc", "Overall", "score")},
    "LLaVABench": {"kind": "labeled", "label": "overall", "value_keys": ("Relative Score (main)",)},
}


def _extract_benchmark(name: str, value: Any) -> float | None:
    """Extract a benchmark's display-scale score (Table 17 conventions).

    Returns the value on the scale `_BENCHMARK_MAX[name]` normalizes (0-100 for
    most, 0-1000 for OCRBench), matching the agent `results.tsv` ledger.
    """
    spec = _BENCHMARK_SPEC.get(name)
    if spec is None:
        return _extract_score(value)  # generic fallback for unspecced benchmarks

    kind = spec["kind"]
    rows = _rows(value)

    if kind == "ocrbench":
        row = rows[0] if rows else {}
        for key in ("Final Score", "score", "accuracy"):
            score = _finite_float(row.get(key))
            if score is not None:
                return score
        return None

    if kind == "hallusion":
        row = _select_row(rows, spec.get("label"))
        if row is None:
            return None
        parts = [_finite_float(row.get(k)) for k in ("aAcc", "fAcc", "qAcc")]
        parts = [p for p in parts if p is not None]
        return sum(parts) / len(parts) if parts else None

    if kind == "mcq":
        row = _select_row(rows, spec.get("label"))
        if row is None:
            return None
        overall = _finite_float(row.get("Overall"))
        if overall is None:
            return None
        # VLMEvalKit MCQ `Overall` is an accuracy fraction in [0,1]; the ledger
        # and Table 17 report 100*accuracy.
        return overall * 100.0

    # kind == "labeled": judge metrics already on a 0-100 scale, read from a
    # benchmark-specific value column on the Overall row.
    row = _select_row(rows, spec.get("label"))
    if row is None:
        return None
    for key in spec.get("value_keys", ("Overall", "overall", "score", "acc")):
        score = _finite_float(row.get(key))
        if score is not None:
            return score
    return None


def _collect_scores(node: Any, benchmarks: list[str]) -> dict[str, float]:
    scores: dict[str, float] = {}
    if isinstance(node, dict):
        for benchmark in benchmarks:
            if benchmark in node:
                score = _extract_benchmark(benchmark, node[benchmark])
                if score is not None:
                    scores[benchmark] = score
        for value in node.values():
            if len(scores) == len(benchmarks):
                break
            nested = _collect_scores(value, benchmarks)
            scores.update({k: v for k, v in nested.items() if k not in scores})
    return scores


def _parse_results(results_dir: Path, benchmarks: list[str]) -> tuple[dict[str, float], dict[str, float], float]:
    results_file = results_dir / "results.json"
    if not results_file.exists():
        return {}, {}, 0.0

    payload = json.loads(results_file.read_text(encoding="utf-8"))
    results = _collect_scores(payload, benchmarks)
    normalized = {
        name: score / _BENCHMARK_MAX.get(name, 100.0)
        for name, score in results.items()
    }
    accuracy = sum(normalized.values()) / len(normalized) if normalized else 0.0
    return results, normalized, accuracy


def _query_gpus() -> list[dict[str, int]]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except Exception:
        logger.debug("Failed to query GPUs via nvidia-smi", exc_info=True)
        return []

    gpus: list[dict[str, int]] = []
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "total_mb": int(parts[1]),
                "free_mb": int(parts[2]),
            })
        except ValueError:
            continue
    return gpus


def _pick_eval_gpu(preferred_gpu: int) -> int | None:
    gpus = _query_gpus()
    if not gpus:
        return preferred_gpu

    # BENCHMARK_EVAL_GPUS takes priority, then CUDA_VISIBLE_DEVICES
    gpu_filter = os.environ.get("BENCHMARK_EVAL_GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpu_filter:
        allowed = {int(x.strip()) for x in gpu_filter.split(",") if x.strip().isdigit()}
        gpus = [g for g in gpus if g["index"] in allowed]
        if not gpus:
            return None

    by_index = {gpu["index"]: gpu for gpu in gpus}
    preferred = by_index.get(preferred_gpu)
    if preferred:
        return preferred_gpu

    gpus.sort(key=lambda item: (-item["free_mb"], item["index"]))
    return gpus[0]["index"]


def _vlmeval_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "vendor" / "VLMEvalKit"


def run_evaluation(
    model_path: str,
    model_key: str,
    eval_config: EvalConfig,
    output_dir: Path,
    *,
    eval_data_dir: str | None = None,
) -> dict[str, Any]:
    vlmeval_dir = _vlmeval_dir()
    if not vlmeval_dir.exists():
        return {"status": "failed", "error": f"VLMEvalKit not found at {vlmeval_dir}"}

    try:
        model_config = get_model(model_key)
    except ValueError:
        return {"status": "failed", "error": f"Unknown model_key: {model_key}"}
    model_name = model_config.vlmeval_model_name

    benchmarks = eval_config.benchmarks or []
    if not benchmarks:
        return {"status": "failed", "error": "No benchmarks specified in eval_config"}

    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    try:
        uv_cmd = resolve_uv_command()
    except RuntimeError as exc:
        return {"status": "failed", "error": str(exc)}

    cmd = [
        *uv_cmd, "run", "--no-sync", "--project", str(vlmeval_dir),
        "python", str(vlmeval_dir / "run.py"),
        "--model", model_name,
        "--model-path", model_path,
        "--data", *benchmarks,
        "--work-dir", str(results_dir),
        "--mode", eval_config.mode,
    ]
    if eval_config.use_vllm:
        cmd.append("--use-vllm")
    if eval_config.judge_model:
        cmd.extend(["--judge", eval_config.judge_model])
    if eval_config.api_nproc:
        cmd.extend(["--api-nproc", str(eval_config.api_nproc)])

    env = os.environ.copy()
    eval_venv_override = env.get("BENCHMARK_EVAL_VENV")
    if eval_venv_override:
        eval_venv = Path(eval_venv_override).expanduser()
        if not eval_venv.exists():
            return {"status": "failed", "error": f"BENCHMARK_EVAL_VENV does not exist: {eval_venv}"}
        env["UV_PROJECT_ENVIRONMENT"] = str(eval_venv)
    if eval_data_dir:
        env["LMUData"] = eval_data_dir
        env["BENCHMARK_VLMEVAL_TRUST_LOCAL_TSV"] = "1"
    if eval_config.offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
    selected_gpu = _pick_eval_gpu(eval_config.gpu_id)
    if selected_gpu is None:
        return {"status": "failed", "error": "No eligible GPU is currently available for evaluation."}
    env["CUDA_VISIBLE_DEVICES"] = str(selected_gpu)
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    if eval_config.judge_api_base:
        judge_api_base = eval_config.judge_api_base
        # The local-judge launcher (scripts/slurm/run_judge_eval_srun.sh) serves
        # the judge on a per-allocation loopback port (JUDGE_PORT) so concurrent
        # runs can share a node. Keep the client URL's port in sync with the
        # served port; otherwise the task's static :8001 points at a dead port.
        judge_port = os.environ.get("JUDGE_PORT")
        if judge_port and re.search(r"://(?:127\.0\.0\.1|localhost):\d+", judge_api_base):
            judge_api_base = re.sub(
                r"(://(?:127\.0\.0\.1|localhost):)\d+",
                rf"\g<1>{judge_port}",
                judge_api_base,
            )
        env["OPENAI_API_BASE"] = judge_api_base
        env.setdefault("OPENAI_API_KEY", "dummy")

    logger.info("Running VLMEvalKit: %s", " ".join(cmd))

    stdout_path = output_dir / "eval_stdout.txt"
    stderr_path = output_dir / "eval_stderr.txt"

    try:
        with open(stdout_path, "w", encoding="utf-8") as out_f, \
             open(stderr_path, "w", encoding="utf-8") as err_f:
            proc = subprocess.run(
                cmd,
                stdout=out_f,
                stderr=err_f,
                text=True,
                timeout=eval_config.timeout_seconds,
                env=env,
            )

        if proc.returncode != 0:
            return {
                "status": "failed",
                "error": f"VLMEvalKit exited with code {proc.returncode}",
                "results_dir": str(results_dir),
            }
        stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
        if "combination failed" in stderr_text:
            return {
                "status": "failed",
                "error": "VLMEvalKit reported a dataset/model combination failure",
                "results_dir": str(results_dir),
            }
    except FileNotFoundError as exc:
        return {"status": "failed", "error": f"Evaluation launcher not found: {exc.filename}"}
    except subprocess.TimeoutExpired:
        return {
            "status": "failed",
            "error": f"Evaluation timed out after {eval_config.timeout_seconds}s",
        }

    results, normalized, accuracy = _parse_results(results_dir, benchmarks)
    if not results:
        return {
            "status": "failed",
            "results_dir": str(results_dir),
            "results": {},
            "normalized": {},
            "accuracy": 0.0,
            "error": "VLMEvalKit completed but no benchmark scores could be extracted.",
        }

    return {
        "status": "completed",
        "results_dir": str(results_dir),
        "results": results,
        "normalized": normalized,
        "accuracy": accuracy,
        "error": None,
    }
