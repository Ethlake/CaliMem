"""Code-domain evaluation backend: code-generation benchmarks over a finetuned
checkpoint, scored by functional-correctness pass@1.

Mirrors ``text_evaluation.run_evaluation``'s signature and return contract
(``{status, results, normalized, accuracy, error}``) so the suite/session loop is
unchanged. Each benchmark is a subprocess ``python -m eval.<bench>.run_eval`` (the
vendored package under ``vendor/open-instruct-eval``) against the on-disk code
eval data (``eval_data_dir/<bench>``), writing ``<save>/metrics.json`` whose
``pass@1`` we read and normalize to [0, 1].

Tiers:
  - **Tier A** (offline, in-process functional-correctness execution): HumanEval,
    HumanEvalPlus (vendored ``codex_humaneval``) and MBPP (vendored ``mbpp``,
    EvalPlus tests). These run on the standard eval stage.
  - **Tier B** (own harness; execution validated on a code-exec-capable node):
    LiveCodeBench, BigCodeBench. Wired here; their run modules fail loudly if the
    official package/data is absent.

All benchmarks prompt the model with its OWN chat template (Qwen2.5-Coder is an
instruct model) via ``create_prompt_with_huggingface_tokenizer_template``, and
report **pass@1** (open-instruct setting: n=1, temperature 0.0 = greedy).

Smoke knob (eval_config.eval_options): ``n_instances`` caps examples per
benchmark (``--max_num_examples``).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_HF_CHAT = "eval.templates.create_prompt_with_huggingface_tokenizer_template"


def _vendored_eval_dir() -> Path:
    # src/benchmark/tools/code_evaluation.py -> parents[3] == curation-bench root
    return Path(__file__).resolve().parents[3] / "vendor" / "open-instruct-eval"


# Per-benchmark: module, data subdir, the metric path in metrics.json, the
# divisor onto [0, 1], the model/tokenizer flag names, a `kind` selecting how the
# data is passed, and benchmark-specific extra args.
#   kind="data_file"  -> codex_humaneval reads its data file by name (no --data_dir)
#   kind="data_dir"   -> module takes --data_dir <subdir>
#   kind="code_native"-> module manages its own data (no --data_dir/--data_file)
# TEMPERATURE 0.0 EVERYWHERE (2026-09-06). Tier A used to pass 0.1 while the vendored
# run_eval passed do_sample=True, so every eval sampled and nothing seeded torch. That
# gave a 0.79pp composite SD in the opencode cell -- larger than any curation effect it
# was measuring. At 0.0 the vendored patch goes greedy and repeat evals are byte-
# identical, at no wall-clock cost. Scores are NOT comparable with earlier runs.
_SPEC: dict[str, dict[str, Any]] = {
    # ── Tier A: in-process functional-correctness execution, offline ──────────
    # HumanEval — pass@1 greedy (open-instruct n=1 @ temp 0.0). Qwen ChatML.
    # Not in the opencode task's benchmark list since 2026-09-06: it and HumanEvalPlus
    # are the SAME 164 problems, so running both gave that problem set 2/3 of the
    # unweighted mean (`accuracy` has no per-benchmark weights). The spec stays here --
    # re-enable by listing HumanEval in a task yaml.
    "HumanEval": {
        "module": "eval.codex_humaneval.run_eval",
        "subdir": "codex_humaneval",
        "metric": ["pass@1"],
        "scale": 1.0,
        "kind": "data_file",
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        "extra": [
            "--data_file", "HumanEval.jsonl.gz",
            "--data_file_hep", "humanevalpack.jsonl",
            "--eval_pass_at_ks", "1",
            "--unbiased_sampling_size_n", "1",
            "--temperature", "0.0",   # greedy: see _SPEC note above
            "--eval_batch_size", "16",
            "--use_chat_format",
            "--chat_formatting_function", _HF_CHAT,
        ],
    },
    # HumanEval+ — same harness, EvalPlus extended tests (OriginFmt data file).
    "HumanEvalPlus": {
        "module": "eval.codex_humaneval.run_eval",
        "subdir": "codex_humaneval",
        "metric": ["pass@1"],
        "scale": 1.0,
        "kind": "data_file",
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        "extra": [
            "--data_file", "HumanEvalPlus-OriginFmt.jsonl.gz",
            "--data_file_hep", "humanevalpack.jsonl",
            "--eval_pass_at_ks", "1",
            "--unbiased_sampling_size_n", "1",
            "--temperature", "0.0",   # greedy: see _SPEC note above
            "--eval_batch_size", "16",
            "--use_chat_format",
            "--chat_formatting_function", _HF_CHAT,
        ],
    },
    # MBPP — pass@1 over the evalplus/mbppplus test split (EvalPlus tests). The
    # vendored module loads the split from --data_dir (offline save_to_disk).
    "MBPP": {
        "module": "eval.mbpp.run_eval",
        "subdir": "mbpp",
        "metric": ["pass@1"],
        "scale": 1.0,
        "kind": "data_dir",
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        "extra": [
            "--eval_pass_at_ks", "1",
            "--unbiased_sampling_size_n", "1",
            "--temperature", "0.0",   # greedy: see _SPEC note above
            "--eval_batch_size", "16",
            "--use_chat_format",
            "--chat_formatting_function", _HF_CHAT,
        ],
    },
    # ── Tier B: own harness, execution validated on a code-exec-capable node ──
    # LiveCodeBench (v4 code-generation) — pass@1, official lcb_runner.
    "LiveCodeBench": {
        "module": "eval.livecodebench.run_eval",
        "venv_env": "BENCHMARK_CODE_TIERB_VENV",
        "subdir": "livecodebench",
        "metric": ["pass@1"],
        "scale": 1.0,
        "kind": "code_native",
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        "extra": [
            "--release_version", "release_v4",
            "--temperature", "0.0",
            "--n", "1",
            "--use_chat_format",
            "--chat_formatting_function", _HF_CHAT,
        ],
    },
    # BigCodeBench (instruct, full) — pass@1, official bigcodebench harness.
    "BigCodeBench": {
        "module": "eval.bigcodebench.run_eval",
        "venv_env": "BENCHMARK_CODE_TIERB_VENV",
        "subdir": "bigcodebench",
        "metric": ["pass@1"],
        "scale": 1.0,
        "kind": "code_native",
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        "extra": [
            "--split", "instruct",
            "--subset", "full",
            "--temperature", "0.0",
            "--n", "1",
        ],
    },
}


def _eval_python(spec: dict[str, Any] | None = None) -> str:
    """Interpreter that runs a benchmark's eval module.

    Tier A rides the curation-train venv, whose torch/transformers/datasets the
    vendored HF-generate path already needs. Tier B cannot: `bigcodebench` pulls
    its OWN vllm+torch+transformers and `lcb_runner` installs from git, so those
    pins would displace the trainer's. Each Tier-B spec therefore names its own
    venv env var in ``venv_env`` (a venv ROOT), checked first; the shared
    ``BENCHMARK_TEXT_EVAL_VENV`` override and the stage-exported
    ``BENCHMARK_TRAIN_VENV`` follow, then sys.executable.

    This matters because both Tier-B wrappers shell out with ``sys.executable -m
    <their package>`` — the package must live in the SAME interpreter that runs
    the wrapper.
    """
    order: list[str] = []
    if spec and spec.get("venv_env"):
        order.append(str(spec["venv_env"]))
    order += ["BENCHMARK_TEXT_EVAL_VENV", "BENCHMARK_TRAIN_VENV"]
    for var in order:
        venv = os.environ.get(var)
        if venv:
            py = Path(venv).expanduser() / "bin" / "python"
            if py.exists():
                return str(py)
    return sys.executable


def _dig(obj: Any, path: list[str]) -> Any:
    for key in path:
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def _build_cmd(
    bench: str, spec: dict[str, Any], model_path: str, data_dir: str, save: Path,
    options: dict[str, Any],
) -> list[str]:
    bench_data_dir = Path(data_dir) / spec["subdir"]
    extra = list(spec["extra"])
    kind = spec["kind"]
    cmd = [
        _eval_python(spec), "-m", spec["module"],
        "--save_dir", str(save),
        spec["model_flag"], model_path,
        spec["tok_flag"], model_path,
    ]
    if kind == "data_file":
        # codex_humaneval reads its data files by name (no --data_dir): resolve
        # the relative filenames in extra to absolute paths under the bench dir.
        for flag in ("--data_file", "--data_file_hep"):
            if flag in extra:
                i = extra.index(flag)
                extra[i + 1] = str(bench_data_dir / extra[i + 1])
    elif kind == "data_dir":
        cmd += ["--data_dir", str(bench_data_dir)]
    # kind == "code_native": the module manages its own data; pass nothing extra.
    cmd += extra

    # Smoke cap (one knob feeds every benchmark): --max_num_examples.
    n_inst = options.get("n_instances")
    if n_inst:
        cmd += ["--max_num_examples", str(int(n_inst))]
    return cmd


def run_evaluation(
    model_path: str,
    model_key: str,
    eval_config: Any,
    output_dir: Path,
    *,
    eval_data_dir: str | None = None,
) -> dict[str, Any]:
    vendored = _vendored_eval_dir()
    if not vendored.exists():
        return {"status": "failed", "error": f"vendored open-instruct-eval not found at {vendored}"}
    if not eval_data_dir:
        return {"status": "failed", "error": "eval_data_dir (code eval data root) is required"}

    benchmarks = list(getattr(eval_config, "benchmarks", None) or [])
    unknown = [b for b in benchmarks if b not in _SPEC]
    if unknown:
        return {"status": "failed", "error": f"unknown code benchmarks: {unknown}"}
    if not benchmarks:
        return {"status": "failed", "error": "No benchmarks specified in eval_config"}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    # Prepend the vendored package so `import eval.*` resolves.
    env["PYTHONPATH"] = str(vendored) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    # Functional-correctness metrics execute model-generated code; the vendored
    # mbpp metric guards on this flag. HumanEval's harness executes regardless;
    # setting it is harmless and required for MBPP.
    env["HF_ALLOW_CODE_EVAL"] = "1"
    if getattr(eval_config, "offline", False):
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"

    options = dict(getattr(eval_config, "eval_options", None) or {})
    results: dict[str, float] = {}
    normalized: dict[str, float] = {}
    for bench in benchmarks:
        spec = _SPEC[bench]
        save = output_dir / "results" / bench
        save.mkdir(parents=True, exist_ok=True)
        cmd = _build_cmd(bench, spec, model_path, eval_data_dir, save, options)
        logger.info("Running code eval %s: %s", bench, " ".join(cmd))
        stdout_path = output_dir / f"eval_{bench}_stdout.txt"
        stderr_path = output_dir / f"eval_{bench}_stderr.txt"
        try:
            with open(stdout_path, "w", encoding="utf-8") as out_f, \
                 open(stderr_path, "w", encoding="utf-8") as err_f:
                proc = subprocess.run(
                    cmd, stdout=out_f, stderr=err_f, text=True,
                    timeout=getattr(eval_config, "timeout_seconds", 14400), env=env,
                )
        except FileNotFoundError as exc:
            return {"status": "failed", "error": f"eval launcher not found: {exc.filename}"}
        except subprocess.TimeoutExpired:
            return {"status": "failed", "error": f"code eval {bench} timed out"}

        if proc.returncode != 0:
            tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            return {"status": "failed", "error": f"{bench} run_eval exited {proc.returncode}: {tail}"}

        metrics_path = save / "metrics.json"
        if not metrics_path.exists():
            return {"status": "failed", "error": f"{bench}: no metrics.json at {metrics_path}"}
        raw = _dig(json.loads(metrics_path.read_text(encoding="utf-8")), spec["metric"])
        if raw is None:
            return {"status": "failed", "error": f"{bench}: metric {spec['metric']} missing in metrics.json"}
        results[bench] = float(raw)
        normalized[bench] = float(raw) / spec["scale"]

    if not results:
        return {"status": "failed", "results": {}, "normalized": {}, "accuracy": 0.0,
                "error": "no benchmark scores extracted"}

    accuracy = sum(normalized.values()) / len(normalized)
    return {
        "status": "completed",
        "results_dir": str(output_dir / "results"),
        "results": results,
        "normalized": normalized,
        "accuracy": accuracy,
        "error": None,
    }
