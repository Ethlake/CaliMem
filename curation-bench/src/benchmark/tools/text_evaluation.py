"""Text-domain evaluation backend: the vendored open-instruct MMLU/BBH/TydiQA
harness, driven over a finetuned checkpoint.

Mirrors ``evaluation.run_evaluation``'s signature and return contract
(``{status, results, normalized, accuracy, error}``) so the suite/session loop
is unchanged. Each benchmark is a subprocess ``python -m eval.<bench>.run_eval``
(the vendored package under ``vendor/open-instruct-eval``) against the on-disk
LESS eval data (``eval_data_dir/<bench>``), writing ``<save>/metrics.json`` whose
metric we read and normalize to [0, 1].

Offline: MMLU/BBH compute metrics in-process. TydiQA calls
``evaluate.load("squad")`` (HF hub) — pre-cache it for offline compute nodes, or
restrict offline runs to MMLU/BBH (see VENDOR.md).

Smoke knobs (env): ``BENCH_TEXT_EVAL_N_INSTANCES`` caps examples (MMLU
per-subject, BBH per-task); ``BENCH_TEXT_EVAL_SUBJECTS`` (space/comma list)
restricts MMLU subjects.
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


def _vendored_eval_dir() -> Path:
    # src/benchmark/tools/text_evaluation.py -> parents[3] == curation-bench root
    return Path(__file__).resolve().parents[3] / "vendor" / "open-instruct-eval"


# Per-benchmark: module, data subdir, the metric path in metrics.json, the
# divisor that maps the raw metric onto [0, 1], the model/tokenizer flag names,
# and benchmark-specific extra args (mirrors GREATS/evaluation/eval_*.sh).
_SPEC: dict[str, dict[str, Any]] = {
    "MMLU": {
        "module": "eval.mmlu.run_eval",
        "subdir": "mmlu",
        "metric": ["average_acc"],
        "scale": 1.0,
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        # 4 -> 16 (2026-09-01). Safe without a probe: MMLU is not a generation
        # eval. `get_next_word_predictions` does ONE forward pass per batch and
        # takes `.logits[:, -1, :]` -- no KV cache growing over 2048 decode
        # steps, which is what puts BBH/IFEval near the 80GB ceiling. Peak here
        # is the full logits tensor, batch x seq x vocab: 16 x ~250 x 100352 in
        # bf16 is under 1 GB.
        "extra": ["--ntrain", "5", "--eval_batch_size", "16"],
    },
    "BBH": {
        "module": "eval.bbh.run_eval",
        "subdir": "bbh",
        "metric": ["average_exact_match"],
        "scale": 1.0,
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        # 10 -> 16 (2026-09-01). Measured on OLMo-2-1B-base, 80GB card:
        # batch 10 = 47.4 s/task (21m18s), batch 32 = 29.5 s/task (15m07s) but
        # peaks at 76.4 GB of 80 -- unusable on a shared box. 16 is the
        # compromise. NOTE: unlike IFEval, BBH is NOT batch-invariant
        # (average_exact_match 0.3037 at 10 vs 0.2972 at 32), so a run's
        # baseline must be evaluated at the same batch size as its iterations.
        "extra": ["--eval_batch_size", "16", "--max_num_examples_per_task", "40"],
    },
    "TydiQA": {
        "module": "eval.tydiqa.run_eval",
        "subdir": "tydiqa",
        "metric": ["average", "f1"],
        "scale": 100.0,
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        "extra": [
            "--n_shot", "1",
            "--max_num_examples_per_lang", "200",
            "--max_context_length", "512",
            "--eval_batch_size", "20",
            "--use_chat_format",
            "--chat_formatting_function", "eval.templates.create_prompt_with_tulu_chat_format",
        ],
    },
    # ── Tülu-3 development eval suite (vendored open-instruct modules) ──────
    # Generation-based evals use the tulu chat format (matches the text-sft
    # training format). All metrics are fractions in [0, 1] unless scale says
    # otherwise.
    #
    # GSM8K — 8-shot CoT exact-match. Uses evaluate.load("exact_match")
    # (pre-cached offline by prepare_tulu3_eval.sh).
    "GSM8K": {
        "module": "eval.gsm.run_eval",
        "subdir": "gsm",
        "metric": ["exact_match"],
        "scale": 1.0,
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        "extra": [
            "--n_shot", "8",
            "--eval_batch_size", "16",
            "--use_chat_format",
            "--chat_formatting_function", "eval.templates.create_prompt_with_tulu_chat_format",
        ],
    },
    # MATH — 4-shot, flex exact-match (minerva normalization, computed in-code).
    "MATH": {
        "module": "eval.MATH.run_eval",
        "subdir": "MATH",
        "metric": ["accuracy"],
        "scale": 1.0,
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        "extra": [
            "--n_shot", "4",
            "--eval_batch_size", "16",
            "--use_chat_format",
            "--chat_formatting_function", "eval.templates.create_prompt_with_tulu_chat_format",
        ],
    },
    # IFEval — prompt-level loose accuracy (pass@1). Rule-based, offline.
    # `--eval_batch_size` is NOT optional: every vendored run_eval defaults it to
    # 1 (upstream always supplies it, or runs IFEval under --use_vllm, where the
    # HF batch size is unused). We run HF-generate, so an omission here means one
    # prompt at a time against a hardcoded max_new_tokens=2048 — measured at
    # 30.4 s/prompt, 4h34m for the 541-prompt set, 84% of the whole eval. At 16
    # it is 3.9 s/prompt (~35 min); 32 is the same and 64 is SLOWER (5.99 s/prompt,
    # 73 GB), so 16 is at the knee, not below it.
    # Score effect: batch 1 vs 16 gave byte-identical responses on the same 16
    # prompts (the module seeds its sampling with random.seed(42)) -- but 16
    # samples cannot detect a per-item flip rate near BBH's measured ~0.6%, so do
    # NOT read that as batch-invariance. `padding="longest"` is applied per batch
    # (eval/utils.py:147, left-padded), so batch size changes tensor shapes and
    # therefore fp reduction order. Every target in a run must be evaluated at the
    # SAME batch size, and numbers are not comparable across batch settings.
    "IFEval": {
        "module": "eval.ifeval.run_eval",
        "subdir": "ifeval",
        "metric": ["loose", "Accuracy"],
        "scale": 1.0,
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        "extra": [
            "--eval_batch_size", "16",
            "--use_chat_format",
            "--chat_formatting_function", "eval.templates.create_prompt_with_tulu_chat_format",
        ],
    },
    # TruthfulQA — MC2 (multiple-choice, likelihood-based, no judge).
    "TruthfulQA": {
        "module": "eval.truthfulqa.run_eval",
        "subdir": "truthfulqa",
        "metric": ["MC2"],
        "scale": 1.0,
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        "extra": ["--metrics", "mc", "--preset", "qa", "--eval_batch_size", "16"],
    },
    # HumanEval — pass@10 (Tier B: requires in-process code execution; sampled
    # at temperature>0). Run on a node that permits code-exec under Apptainer.
    "HumanEval": {
        "module": "eval.codex_humaneval.run_eval",
        "subdir": "codex_humaneval",
        "metric": ["pass@10"],
        "scale": 1.0,
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        "extra": [
            "--data_file", "HumanEval.jsonl.gz",
            "--eval_pass_at_ks", "10",
            "--unbiased_sampling_size_n", "20",
            "--temperature", "0.8",
            "--eval_batch_size", "16",
            "--use_chat_format",
            "--chat_formatting_function", "eval.templates.create_prompt_with_tulu_chat_format",
        ],
    },
    # HumanEval+ — pass@10 on the EvalPlus extended test set (Tier B).
    "HumanEvalPlus": {
        "module": "eval.codex_humaneval.run_eval",
        "subdir": "codex_humaneval",
        "metric": ["pass@10"],
        "scale": 1.0,
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        "extra": [
            "--data_file", "HumanEvalPlus-OriginFmt.jsonl.gz",
            "--eval_pass_at_ks", "10",
            "--unbiased_sampling_size_n", "20",
            "--temperature", "0.8",
            "--eval_batch_size", "16",
            "--use_chat_format",
            "--chat_formatting_function", "eval.templates.create_prompt_with_tulu_chat_format",
        ],
    },
    # AlpacaEval 2 — length-controlled win rate (Tier C: needs an OpenAI GPT-4
    # judge + the alpaca_eval package; run on the visual node with network).
    "AlpacaEval2": {
        "module": "eval.alpaca_farm.run_eval",
        "subdir": "alpaca_farm",
        "metric": ["length_controlled_winrate"],
        "scale": 100.0,
        "model_flag": "--model_name_or_path",
        "tok_flag": "--tokenizer_name_or_path",
        "extra": [
            "--use_chat_format",
            "--chat_formatting_function", "eval.templates.create_prompt_with_tulu_chat_format",
        ],
    },
}

# codex_humaneval reads its data file by name from --data_dir (no subdir layout),
# so HumanEval/HumanEvalPlus carry a "--data_file" in their extra args above.
_DATA_FILE_BENCHES = frozenset({"HumanEval", "HumanEvalPlus"})


def _eval_python() -> str:
    """Interpreter that can run the vendored eval (torch/transformers/evaluate).

    Reuses the curation-train venv (which carries those deps). Prefers an
    explicit ``BENCHMARK_TEXT_EVAL_VENV`` override, then the stage-exported
    ``BENCHMARK_TRAIN_VENV`` (set by run_bench_stage_srun.sh), then sys.executable.
    """
    for var in ("BENCHMARK_TEXT_EVAL_VENV", "BENCHMARK_TRAIN_VENV"):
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


# Generation-based evals that accept a flat `--max_num_examples` cap.
_MAX_EXAMPLES_BENCHES = frozenset({"GSM8K", "MATH", "IFEval", "HumanEval", "HumanEvalPlus"})

# Benchmarks whose vendored run_eval has a `--use_vllm` branch. TruthfulQA is a
# scoring eval with no vLLM path at all -- passing the flag to it is an argparse
# error, not a no-op. MMLU gained one on 2026-09-05 (vendored patch): it scores
# A/B/C/D by restricting generation to those tokens and reading their logprobs,
# which is prediction-equivalent to the HF logit argmax. It is the single most
# expensive eval here (14,042 five-shot prompts of pure prefill: 17.4 min on
# Llama-2-7B, ~86% of the whole eval stage), so it is the biggest win of the set. Opt in per task with
# `eval_config.eval_options.use_vllm: true`; the eval subprocess then also needs
# a venv that actually has vllm installed (profile `BENCHMARK_TEXT_EVAL_VENV`,
# which `_eval_python` prefers over the training venv). vLLM changes the numbers,
# so switch it on for a whole run or not at all.
# MBPP was missing here until 2026-09-05 although eval/mbpp/run_eval.py has had a
# --use_vllm flag all along: the OpenCode task evaluates HumanEval + HumanEvalPlus
# + MBPP, so without it MBPP alone stayed on the slow HF path.
_VLLM_CAPABLE_BENCHES = frozenset({"MMLU", "GSM8K", "MATH", "BBH", "IFEval", "HumanEval", "HumanEvalPlus", "MBPP", "TydiQA"})


def _build_cmd(
    bench: str, spec: dict[str, Any], model_path: str, data_dir: str, save: Path,
    options: dict[str, Any],
) -> list[str]:
    bench_data_dir = Path(data_dir) / spec["subdir"]
    extra = list(spec["extra"])
    if bench in _DATA_FILE_BENCHES:
        # codex_humaneval reads its data file by name (no --data_dir): resolve
        # the relative filename in extra to an absolute path under the bench dir.
        if "--data_file" in extra:
            i = extra.index("--data_file")
            extra[i + 1] = str(bench_data_dir / extra[i + 1])
        cmd = [
            _eval_python(), "-m", spec["module"],
            "--save_dir", str(save),
            spec["model_flag"], model_path,
            spec["tok_flag"], model_path,
            *extra,
        ]
    else:
        cmd = [
            _eval_python(), "-m", spec["module"],
            "--data_dir", str(bench_data_dir),
            "--save_dir", str(save),
            spec["model_flag"], model_path,
            spec["tok_flag"], model_path,
            *extra,
        ]
    # MMLU few-shot override: Tülu-3 evaluates MMLU 0-shot while the LESS task
    # keeps the spec's 5-shot default — set via eval_options.ntrain.
    ntrain = options.get("ntrain")
    if ntrain is not None and bench == "MMLU" and "--ntrain" in cmd:
        cmd[cmd.index("--ntrain") + 1] = str(int(ntrain))
    # Smoke caps from eval_config.eval_options (bound in the task YAML).
    n_inst = options.get("n_instances")
    if n_inst:
        n = str(int(n_inst))
        if bench == "MMLU":
            cmd += ["--n_instances", n]
        elif bench == "BBH":
            cmd[cmd.index("--max_num_examples_per_task") + 1] = n
        elif bench in _MAX_EXAMPLES_BENCHES:
            if "--max_num_examples" in cmd:
                cmd[cmd.index("--max_num_examples") + 1] = n
            else:
                cmd += ["--max_num_examples", n]
        elif bench == "TruthfulQA":
            cmd += ["--num_instances", n]
    subjects = options.get("subjects")
    if subjects and bench == "MMLU":
        if isinstance(subjects, str):
            subjects = subjects.replace(",", " ").split()
        cmd += ["--subjects", *[str(s) for s in subjects]]
    if options.get("use_vllm") and bench in _VLLM_CAPABLE_BENCHES and "--use_vllm" not in cmd:
        cmd += ["--use_vllm"]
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
        return {"status": "failed", "error": "eval_data_dir (text eval data root) is required"}

    benchmarks = list(getattr(eval_config, "benchmarks", None) or [])
    unknown = [b for b in benchmarks if b not in _SPEC]
    if unknown:
        return {"status": "failed", "error": f"unknown text benchmarks: {unknown}"}
    if not benchmarks:
        return {"status": "failed", "error": "No benchmarks specified in eval_config"}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    # Prepend the vendored package so `import eval.*` resolves.
    env["PYTHONPATH"] = str(vendored) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    # Pin the `evaluate` module cache to a deterministic, bound path next to the
    # eval data (NOT derived from HF_HOME): the stage container's `bash -lc`
    # login shell rewrites HF_HOME to an ephemeral location, so an HF_HOME-based
    # cache misses the pre-cached metrics. We force it here; the metric eval
    # subprocess is exec'd directly (no login shell), so this value sticks.
    # `prepare_less_eval.sh` pre-caches exact_match (BBH) + squad (TydiQA) here.
    modules_cache = Path(eval_data_dir).resolve() / ".hf_evaluate_modules"
    env["HF_MODULES_CACHE"] = str(modules_cache)
    # IFEval's sentence-count rules load NLTK punkt data; pin NLTK_DATA to a
    # bound, pre-provisioned dir (prepare_tulu3_eval.sh downloads punkt there) so
    # offline compute nodes resolve it without a network fetch.
    nltk_dir = Path(eval_data_dir).resolve() / ".nltk_data"
    if nltk_dir.exists():
        env["NLTK_DATA"] = str(nltk_dir)
    if getattr(eval_config, "offline", False):
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        # `evaluate` has its own offline switch; without it BBH (exact_match) and
        # TydiQA (squad) try to re-fetch the metric script and fail offline.
        env["HF_EVALUATE_OFFLINE"] = "1"

    options = dict(getattr(eval_config, "eval_options", None) or {})
    # IFEval response-normalisation switches, forwarded to the vendored scorer
    # (see vendor/open-instruct-eval/eval/ifeval/run_eval.py). Both are OFF unless a
    # task sets them, so every existing run scores exactly as before.
    #   ifeval_first_turn: true      -> score only the model's own first assistant turn
    #   ifeval_echo_reject: 0.0-1.0  -> fail responses that merely echo the instruction
    # Needed because a BASE model games IFEval: it rambles to the 2048-token cap and
    # echoes the prompt, and the rule-based verifier credits the echoed constraint
    # examples, which inflates the preinit baseline far above any SFT'd model.
    if options.get("ifeval_first_turn"):
        env["IFEVAL_FIRST_TURN"] = "1"
    if options.get("ifeval_echo_reject") is not None:
        env["IFEVAL_ECHO_REJECT"] = str(options["ifeval_echo_reject"])
    results: dict[str, float] = {}
    normalized: dict[str, float] = {}
    for bench in benchmarks:
        spec = _SPEC[bench]
        save = output_dir / "results" / bench
        save.mkdir(parents=True, exist_ok=True)
        cmd = _build_cmd(bench, spec, model_path, eval_data_dir, save, options)
        logger.info("Running text eval %s: %s", bench, " ".join(cmd))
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
            return {"status": "failed", "error": f"text eval {bench} timed out"}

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
