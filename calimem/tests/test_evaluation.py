from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

from benchmark.tools.evaluation import run_evaluation
from benchmark.core.task import EvalConfig


def _fake_vlmeval_dir(tmp_path: Path) -> Path:
    vlmeval_dir = tmp_path / "vendor" / "VLMEvalKit"
    vlmeval_dir.mkdir(parents=True, exist_ok=True)
    (vlmeval_dir / "run.py").write_text("print('stub')\n", encoding="utf-8")
    return vlmeval_dir


def test_run_evaluation_reads_nested_results_summary(tmp_path: Path, monkeypatch) -> None:
    import benchmark.tools.evaluation as evaluation

    vlmeval_dir = _fake_vlmeval_dir(tmp_path)
    monkeypatch.setattr(evaluation, "_vlmeval_dir", lambda: vlmeval_dir)
    monkeypatch.setattr(evaluation, "resolve_uv_command", lambda: ["uv"])
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout="ok\n", stderr=""),
    )

    output_dir = tmp_path / "eval"
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "results.json").write_text(
        json.dumps(
            {
                "llava-1.5-7b-hf": {
                    "MMVet": {"score": 75.0},
                    "OCRBench": {"accuracy": 640.0},
                }
            }
        ),
        encoding="utf-8",
    )

    result = run_evaluation(
        model_path="/tmp/fake-model",
        model_key="llava-1.5-7b-hf",
        eval_config=EvalConfig(benchmarks=["MMVet", "OCRBench"], timeout_seconds=30),
        output_dir=output_dir,
    )

    assert result["status"] == "completed"
    assert result["results"] == {"MMVet": 75.0, "OCRBench": 640.0}
    assert result["normalized"] == {"MMVet": 0.75, "OCRBench": 0.64}
    assert math.isclose(result["accuracy"], 0.695)


def test_run_evaluation_reads_row_wrapped_vlmeval_results(
    tmp_path: Path, monkeypatch
) -> None:
    import benchmark.tools.evaluation as evaluation

    vlmeval_dir = _fake_vlmeval_dir(tmp_path)
    monkeypatch.setattr(evaluation, "_vlmeval_dir", lambda: vlmeval_dir)
    monkeypatch.setattr(evaluation, "resolve_uv_command", lambda: ["uv"])
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout="ok\n", stderr=""),
    )

    output_dir = tmp_path / "eval"
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "results.json").write_text(
        json.dumps(
            {
                "SmolVLM-256M": {
                    "HallusionBench": {
                        "0": {
                            "split": "Overall",
                            "aAcc": 30.0,
                            "fAcc": 60.0,
                            "qAcc": 90.0,
                        }
                    },
                    "MMBench": {
                        "0": {
                            # VLMEvalKit MCQ Overall is an accuracy fraction in [0,1].
                            "split": "dev",
                            "Overall": 0.5,
                        }
                    },
                    "OCRBench": {
                        "Final Score": 250,
                        "Final Score Norm": 25.0,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    result = run_evaluation(
        model_path="/tmp/fake-model",
        model_key="smolvlm-256m",
        eval_config=EvalConfig(
            benchmarks=["HallusionBench", "MMBench", "OCRBench"],
            timeout_seconds=30,
        ),
        output_dir=output_dir,
    )

    assert result["status"] == "completed"
    assert result["results"] == {
        "HallusionBench": 60.0,
        "MMBench": 50.0,
        "OCRBench": 250.0,
    }
    assert result["normalized"] == {
        "HallusionBench": 0.6,
        "MMBench": 0.5,
        "OCRBench": 0.25,
    }
    assert math.isclose(result["accuracy"], 0.45)


def _write_results(tmp_path: Path, payload: dict) -> Path:
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "results.json").write_text(json.dumps(payload), encoding="utf-8")
    return results_dir


# Real full-run HallusionBench shape: column-oriented (many rows, 4 cols, not
# transposed by run.py), which the old generic parser dropped entirely.
_HALLUSION_COLUMN = {
    "split": {"0": "Overall", "1": "VS", "2": "VD"},
    "aAcc": {"0": 45.0, "1": 12.0, "2": 47.0},
    "fAcc": {"0": 15.0, "1": 4.0, "2": 13.0},
    "qAcc": {"0": 12.0, "1": 2.0, "2": 17.0},
}
# Real full-run MMBench/MMMU shape: row-oriented with multiple split rows; the
# wanted split is NOT first, so "first row wins" picks the wrong one.
_MMBENCH_ROWS = {
    "0": {"split": "test", "Overall": 0.40},
    "1": {"split": "dev", "Overall": 0.50},
}
_MMMU_ROWS = {
    "0": {"split": "dev", "Overall": 0.30},
    "1": {"split": "validation", "Overall": 0.20},
}
_MMSTAR_ROW = {"0": {"split": "none", "Overall": 0.25}}
_OCRBENCH_FLAT = {"Text Recognition": 150, "Final Score": 300, "Final Score Norm": 30.0}

_BMS = ["HallusionBench", "MMBench", "MMMU_DEV_VAL", "MMStar", "OCRBench"]


def test_hallusion_column_oriented_is_not_dropped(tmp_path: Path) -> None:
    from benchmark.tools.evaluation import _parse_results

    rdir = _write_results(tmp_path, {"m": {"HallusionBench": _HALLUSION_COLUMN}})
    results, normalized, _ = _parse_results(rdir, ["HallusionBench"])
    # mean of the Overall row aAcc/fAcc/qAcc = (45 + 15 + 12) / 3 = 24.0
    assert math.isclose(results["HallusionBench"], 24.0)
    assert math.isclose(normalized["HallusionBench"], 0.24)


def test_mcq_picks_correct_split_and_scales_fraction(tmp_path: Path) -> None:
    from benchmark.tools.evaluation import _parse_results

    payload = {
        "m": {
            "MMBench": _MMBENCH_ROWS,
            "MMMU_DEV_VAL": _MMMU_ROWS,
            "MMStar": _MMSTAR_ROW,
        }
    }
    rdir = _write_results(tmp_path, payload)
    results, normalized, _ = _parse_results(rdir, ["MMBench", "MMMU_DEV_VAL", "MMStar"])
    # dev (0.50), not test (0.40); validation (0.20), not dev (0.30); fractions *100.
    assert math.isclose(results["MMBench"], 50.0)
    assert math.isclose(results["MMMU_DEV_VAL"], 20.0)
    assert math.isclose(results["MMStar"], 25.0)
    assert math.isclose(normalized["MMBench"], 0.50)
    assert math.isclose(normalized["MMMU_DEV_VAL"], 0.20)
    assert math.isclose(normalized["MMStar"], 0.25)


def test_ocrbench_uses_final_score_over_1000(tmp_path: Path) -> None:
    from benchmark.tools.evaluation import _parse_results

    rdir = _write_results(tmp_path, {"m": {"OCRBench": _OCRBENCH_FLAT}})
    results, normalized, _ = _parse_results(rdir, ["OCRBench"])
    assert math.isclose(results["OCRBench"], 300.0)
    assert math.isclose(normalized["OCRBench"], 0.30)


def test_full_five_benchmark_aggregate(tmp_path: Path) -> None:
    from benchmark.tools.evaluation import _parse_results

    payload = {
        "m": {
            "HallusionBench": _HALLUSION_COLUMN,  # 24.0 -> 0.24
            "MMBench": _MMBENCH_ROWS,             # dev 0.50 -> 50.0 -> 0.50
            "MMMU_DEV_VAL": _MMMU_ROWS,           # val 0.20 -> 20.0 -> 0.20
            "MMStar": _MMSTAR_ROW,               # 0.25 -> 25.0 -> 0.25
            "OCRBench": _OCRBENCH_FLAT,           # 300 -> 0.30
        }
    }
    rdir = _write_results(tmp_path, payload)
    _, _, accuracy = _parse_results(rdir, _BMS)
    # (0.24 + 0.50 + 0.20 + 0.25 + 0.30) / 5
    assert math.isclose(accuracy, 0.298)


def test_smoke_mmbench_exact_match_one_point_aggregates_to_0_2(tmp_path: Path) -> None:
    # Smoke (1 sample) exact-match: MMBench fraction 1.0, others 0; the old code
    # double-normalized 1.0 -> 0.01 -> accuracy 0.002. Correct aggregate is 0.2.
    from benchmark.tools.evaluation import _parse_results

    payload = {
        "m": {
            "HallusionBench": {"0": {"split": "Overall", "aAcc": 0.0, "fAcc": 0.0, "qAcc": 0.0}},
            "MMBench": {"0": {"split": "dev", "Overall": 1.0}},
            "MMMU_DEV_VAL": {"0": {"split": "validation", "Overall": 0.0}},
            "MMStar": {"0": {"split": "none", "Overall": 0.0}},
            "OCRBench": {"Final Score": 0},
        }
    }
    rdir = _write_results(tmp_path, payload)
    results, normalized, accuracy = _parse_results(rdir, _BMS)
    assert math.isclose(results["MMBench"], 100.0)
    assert math.isclose(normalized["MMBench"], 1.0)
    assert math.isclose(accuracy, 0.2)


# Real shapes of the three judge benchmarks (column-oriented `{col: {idx: val}}`,
# i.e. VLMEvalKit's non-transposed DataFrame.to_dict()). MMVet/MathVista report
# `acc` on the "Overall" row; LLaVABench reports `Relative Score (main)` on the
# "overall" row.
_MMVET_COLUMN = {
    "Category": {"0": "rec", "1": "ocr", "2": "know", "3": "Overall"},
    "tot": {"0": 100, "1": 50, "2": 40, "3": 218},
    "acc": {"0": 35.0, "1": 28.0, "2": 20.0, "3": 30.5},
}
_MATHVISTA_COLUMN = {
    "Task&Skill": {"0": "figure_qa", "1": "math_word", "2": "Overall"},
    "tot": {"0": 200, "1": 300, "2": 1000},
    "hit": {"0": 50, "1": 80, "2": 250},
    "acc": {"0": 25.0, "1": 26.7, "2": 25.0},
}
_LLAVABENCH_COLUMN = {
    "split": {"0": "overall", "1": "complex", "2": "conv", "3": "detail"},
    "Relative Score (main)": {"0": 55.0, "1": 52.0, "2": 60.0, "3": 53.0},
    "VLM Score": {"0": 4.5, "1": 4.2, "2": 5.0, "3": 4.3},
    "GPT4 Score": {"0": 8.2, "1": 8.1, "2": 8.3, "3": 8.1},
}


def test_judge_benchmarks_overall_extraction(tmp_path: Path) -> None:
    from benchmark.tools.evaluation import _parse_results

    payload = {
        "m": {
            "MMVet": _MMVET_COLUMN,             # acc on Overall row -> 30.5
            "MathVista_MINI": _MATHVISTA_COLUMN,  # acc on Overall row -> 25.0
            "LLaVABench": _LLAVABENCH_COLUMN,   # Relative Score (main) overall -> 55.0
        }
    }
    rdir = _write_results(tmp_path, payload)
    bms = ["MMVet", "MathVista_MINI", "LLaVABench"]
    results, normalized, _ = _parse_results(rdir, bms)
    assert math.isclose(results["MMVet"], 30.5)
    assert math.isclose(results["MathVista_MINI"], 25.0)
    assert math.isclose(results["LLaVABench"], 55.0)
    assert math.isclose(normalized["MMVet"], 0.305)
    assert math.isclose(normalized["MathVista_MINI"], 0.25)
    assert math.isclose(normalized["LLaVABench"], 0.55)


def test_full_eight_benchmark_aggregate(tmp_path: Path) -> None:
    from benchmark.tools.evaluation import _parse_results

    payload = {
        "m": {
            "HallusionBench": _HALLUSION_COLUMN,  # 24.0 -> 0.24
            "MMBench": _MMBENCH_ROWS,             # 50.0 -> 0.50
            "MMMU_DEV_VAL": _MMMU_ROWS,           # 20.0 -> 0.20
            "MMStar": _MMSTAR_ROW,               # 25.0 -> 0.25
            "OCRBench": _OCRBENCH_FLAT,           # 300 -> 0.30
            "MMVet": _MMVET_COLUMN,              # 30.5 -> 0.305
            "MathVista_MINI": _MATHVISTA_COLUMN,  # 25.0 -> 0.25
            "LLaVABench": _LLAVABENCH_COLUMN,    # 55.0 -> 0.55
        }
    }
    rdir = _write_results(tmp_path, payload)
    bms = [
        "HallusionBench", "MMBench", "MMMU_DEV_VAL", "MMStar",
        "OCRBench", "MMVet", "MathVista_MINI", "LLaVABench",
    ]
    results, _, accuracy = _parse_results(rdir, bms)
    assert len(results) == 8  # nothing dropped
    # (0.24+0.50+0.20+0.25+0.30+0.305+0.25+0.55)/8
    assert math.isclose(accuracy, 0.324375)


def test_qwen_vlmeval_model_name() -> None:
    from benchmark.core.model_registry import MODEL_REGISTRY

    assert MODEL_REGISTRY["qwen2.5-vl-3b-instruct"].vlmeval_model_name == "Qwen2.5-VL-3B-Instruct"


def test_pope_and_mmbench_in_benchmark_max() -> None:
    from benchmark.tools.evaluation import _BENCHMARK_MAX

    assert "POPE" in _BENCHMARK_MAX
    assert "MMBench_DEV_EN" in _BENCHMARK_MAX
    assert _BENCHMARK_MAX["POPE"] == 100.0
    assert _BENCHMARK_MAX["MMBench_DEV_EN"] == 100.0


def test_run_evaluation_fails_when_no_scores_can_be_extracted(tmp_path: Path, monkeypatch) -> None:
    import benchmark.tools.evaluation as evaluation

    vlmeval_dir = _fake_vlmeval_dir(tmp_path)
    monkeypatch.setattr(evaluation, "_vlmeval_dir", lambda: vlmeval_dir)
    monkeypatch.setattr(evaluation, "resolve_uv_command", lambda: ["uv"])
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout="ok\n", stderr=""),
    )

    result = run_evaluation(
        model_path="/tmp/fake-model",
        model_key="llava-1.5-7b-hf",
        eval_config=EvalConfig(benchmarks=["MMVet"], timeout_seconds=30),
        output_dir=tmp_path / "eval",
    )

    assert result["status"] == "failed"
    assert result["results"] == {}
    assert result["accuracy"] == 0.0
    assert "no benchmark scores could be extracted" in result["error"].lower()


def test_run_evaluation_sets_offline_env_and_exact_matching_judge(
    tmp_path: Path, monkeypatch
) -> None:
    import benchmark.tools.evaluation as evaluation

    vlmeval_dir = _fake_vlmeval_dir(tmp_path)
    monkeypatch.setattr(evaluation, "_vlmeval_dir", lambda: vlmeval_dir)
    monkeypatch.setattr(evaluation, "resolve_uv_command", lambda: ["uv"])

    captured: dict = {}

    def fake_run(*args, **kwargs):
        captured["cmd"] = args[0]
        captured["env"] = kwargs["env"]
        return subprocess.CompletedProcess(args[0], 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    output_dir = tmp_path / "eval"
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "results.json").write_text(
        json.dumps(
            {"llava-1.5-7b-hf": {"MMBench": {"0": {"split": "dev", "Overall": 0.5}}}}
        ),
        encoding="utf-8",
    )

    result = run_evaluation(
        model_path="/tmp/fake-model",
        model_key="llava-1.5-7b-hf",
        eval_config=EvalConfig(
            benchmarks=["MMBench"],
            judge_model="exact_matching",
            offline=True,
            timeout_seconds=30,
        ),
        output_dir=output_dir,
    )

    assert result["status"] == "completed"
    assert captured["cmd"].count("--judge") == 1
    assert captured["cmd"][captured["cmd"].index("--judge") + 1] == "exact_matching"
    assert captured["env"]["HF_HUB_OFFLINE"] == "1"
    assert captured["env"]["TRANSFORMERS_OFFLINE"] == "1"
    assert captured["env"]["HF_DATASETS_OFFLINE"] == "1"
