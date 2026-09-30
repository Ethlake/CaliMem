"""Tests for SuiteController state machine."""

import json
import pytest
from pathlib import Path
from unittest.mock import patch

from benchmark.tools.suite import (
    COMPLETED,
    PENDING,
    STAGE_EVALUATED,
    STAGE_FINETUNED,
    SuiteController,
    TARGET_PREINIT_EVAL,
    Target,
    _build_target_queue,
    _resolve_seed_eval_dir,
    _seed_preinit_eval,
    read_status,
    write_status,
)
from benchmark.core.profile import Profile


# ---------------------------------------------------------------------------
# Target queue building
# ---------------------------------------------------------------------------


class TestBuildTargetQueue:
    def test_single_task_single_iter(self):
        targets = _build_target_queue(["taskA"], 1)
        assert len(targets) == 1
        assert targets[0].task_id == "taskA"
        assert targets[0].iteration == 1
        assert targets[0].state == PENDING

    def test_single_task_multi_iter(self):
        targets = _build_target_queue(["taskA"], 3)
        assert len(targets) == 3
        assert [t.key for t in targets] == [
            "taskA_iter1", "taskA_iter2", "taskA_iter3"
        ]

    def test_multi_task_multi_iter(self):
        targets = _build_target_queue(["taskA", "taskB"], 2)
        assert len(targets) == 4
        assert [t.key for t in targets] == [
            "taskA_iter1", "taskA_iter2",
            "taskB_iter1", "taskB_iter2",
        ]

    def test_preinit_eval_queue(self):
        targets = _build_target_queue(["taskA"], 2, preinit_eval=True)
        assert len(targets) == 3
        assert [t.key for t in targets] == [
            "taskA_eval0", "taskA_iter1", "taskA_iter2"
        ]
        assert targets[0].iteration == 0
        assert targets[0].kind == TARGET_PREINIT_EVAL


# ---------------------------------------------------------------------------
# Helpers for building a controller without real tasks
# ---------------------------------------------------------------------------


def _make_controller(
    task_ids: list[str],
    iterations: int = 1,
    suite_dir: Path | None = None,
    profile: Profile | None = None,
    preinit_eval: bool = False,
) -> SuiteController:
    """Build a SuiteController with fake targets (no real task resolution)."""
    targets = _build_target_queue(task_ids, iterations, preinit_eval=preinit_eval)
    if suite_dir is None:
        raise ValueError("suite_dir required")
    for t in targets:
        t.run_dir = suite_dir / t.key
        t.run_dir.mkdir(parents=True, exist_ok=True)
        # Write a minimal task YAML so load_task_spec works
        t.task_path = t.run_dir / "task.resolved.yaml"
        t.task_path.write_text(
            _minimal_task_yaml(t.task_id),
            encoding="utf-8",
        )
    return SuiteController(
        targets=targets,
        suite_dir=suite_dir,
        profile=profile or Profile(),
    )


def _minimal_task_yaml(task_id: str) -> str:
    return f"""\
task:
  task_id: {task_id}
  goal: "Test goal for {task_id}"
  target_rows: 10000
  model_key: llava-1.5-7b-hf
  model_name_or_path: /fake/model
  training_stage: finetuning
  target_evals: [HallusionBench]
  default_submission_dir: curated/final_submission
  eval_config:
    benchmarks: [HallusionBench]
    judge_model: exact_matching
    timeout_seconds: 30
  dataset:
    dataset_id: test_ds
    local_path: /fake/dataset
    image_column: images
    text_column: texts
"""


# ---------------------------------------------------------------------------
# Derived-state model (status.json markers)
# ---------------------------------------------------------------------------


@pytest.fixture
def derived_env(monkeypatch):
    monkeypatch.setenv("BENCHMARK_DERIVED_STATE", "1")
    monkeypatch.delenv("BENCHMARK_CURRENT_TASK", raising=False)


class TestDerivedState:
    def test_next_selects_first_non_evaluated_and_writes_nothing(self, tmp_path, derived_env):
        ctrl = _make_controller(["a"], iterations=2, suite_dir=tmp_path, preinit_eval=True)

        result = ctrl.begin_next_target()
        assert result["status"] == "baseline_eval_activated"
        assert result["target_key"] == "a_eval0"
        # Read-only: no suite_state.json is created by next in derived mode.
        assert not (tmp_path / "suite_state.json").exists()

    def test_evaluated_marker_advances_selection(self, tmp_path, derived_env):
        ctrl = _make_controller(["a"], iterations=2, suite_dir=tmp_path, preinit_eval=True)
        # Mark the preinit eval evaluated -> next moves to iter1.
        write_status(ctrl.targets[0].run_dir, stage=STAGE_EVALUATED, eval_result={"accuracy": 0.4})

        result = ctrl.begin_next_target()
        assert result["target_key"] == "a_iter1"
        assert result["status"] == "target_activated"

    def test_finetuned_is_non_terminal_resume_same_slot(self, tmp_path, derived_env):
        ctrl = _make_controller(["a"], iterations=2, suite_dir=tmp_path)
        write_status(ctrl.targets[0].run_dir, stage=STAGE_FINETUNED, finetune_model_path="/m")

        # finetuned != evaluated -> selection stays on iter1 (resume).
        result = ctrl.begin_next_target()
        assert result["target_key"] == "a_iter1"

    def test_mark_completed_writes_evaluated_marker(self, tmp_path, derived_env):
        ctrl = _make_controller(["a"], iterations=2, suite_dir=tmp_path)
        ctrl.begin_next_target()  # active = iter1
        ctrl.mark_target_completed({"status": "completed", "accuracy": 0.7})

        status = read_status(ctrl.targets[0].run_dir)
        assert status["stage"] == STAGE_EVALUATED
        assert status["eval_result"]["accuracy"] == 0.7
        # And selection advances to iter2.
        assert ctrl.begin_next_target()["target_key"] == "a_iter2"

    def test_record_finetune_result_writes_marker(self, tmp_path, derived_env):
        ctrl = _make_controller(["a"], iterations=1, suite_dir=tmp_path)
        ctrl.begin_next_target()
        ctrl.record_finetune_result({"status": "completed", "model_path": "/model/x"})

        status = read_status(ctrl.targets[0].run_dir)
        assert status["stage"] == STAGE_FINETUNED
        assert status["finetune_model_path"] == "/model/x"

    def test_finetune_failure_is_non_terminal(self, tmp_path, derived_env):
        ctrl = _make_controller(["a"], iterations=2, suite_dir=tmp_path)
        ctrl.begin_next_target()
        # Genuine training failure carries a job_id.
        ctrl.record_finetune_result({"status": "failed", "job_id": "ft-1", "error": "boom"})

        # Non-terminal: selection stays on iter1 for a retry.
        assert ctrl.begin_next_target()["target_key"] == "a_iter1"

    def test_finetune_precheck_failure_writes_no_marker(self, tmp_path, derived_env):
        ctrl = _make_controller(["a"], iterations=1, suite_dir=tmp_path)
        ctrl.begin_next_target()
        # No job_id -> a pre-check rejection -> no marker (slot not consumed).
        ctrl.record_finetune_result({"status": "failed", "error": "No successful submission."})
        assert read_status(ctrl.targets[0].run_dir) is None

    def test_full_cycle_then_suite_completed(self, tmp_path, derived_env):
        ctrl = _make_controller(["a"], iterations=2, suite_dir=tmp_path)
        for i in range(2):
            ctrl.begin_next_target()
            ctrl.mark_target_completed({"status": "completed"})
        result = ctrl.begin_next_target()
        assert result["status"] == "suite_completed"

    def test_from_state_file_hydrates_active_from_markers(self, tmp_path, derived_env):
        ctrl = _make_controller(["a"], iterations=2, suite_dir=tmp_path, preinit_eval=True)
        ctrl._save_state()  # host-side init writes the static manifest
        write_status(ctrl.targets[0].run_dir, stage=STAGE_EVALUATED, eval_result={"accuracy": 0.4})

        loaded = SuiteController.from_state_file(tmp_path / "suite_state.json")
        # eval0 evaluated -> active slot is iter1.
        assert loaded.active_target.key == "a_iter1"
        assert loaded.targets[0].state == COMPLETED

    def test_get_run_plan_reflects_markers(self, tmp_path, derived_env):
        ctrl = _make_controller(["a"], iterations=2, suite_dir=tmp_path)
        write_status(ctrl.targets[0].run_dir, stage=STAGE_EVALUATED, eval_result={"accuracy": 0.5})
        ctrl._hydrate_from_markers()

        plan = ctrl.get_run_plan()
        assert plan["completed"] == 1
        assert plan["active_target"]["key"] == "a_iter2"


# ---------------------------------------------------------------------------
# Target.to_dict
# ---------------------------------------------------------------------------


class TestTargetSerialization:
    def test_to_dict(self):
        t = Target("my_task", 2)
        t.state = COMPLETED
        t.eval_result = {"accuracy": 0.8}
        d = t.to_dict()
        assert d["task_id"] == "my_task"
        assert d["iteration"] == 2
        assert d["state"] == "completed"
        assert d["key"] == "my_task_iter2"
        assert d["kind"] == "iteration"
        assert d["eval_result"]["accuracy"] == 0.8

    def test_preinit_to_dict(self):
        t = Target("my_task", 0, kind=TARGET_PREINIT_EVAL)
        d = t.to_dict()
        assert d["iteration"] == 0
        assert d["kind"] == TARGET_PREINIT_EVAL
        assert d["key"] == "my_task_eval0"


# ---------------------------------------------------------------------------
# Session behavior through SuiteController
# ---------------------------------------------------------------------------


class TestSessionTargetKind:
    def test_preinit_eval_uses_base_model_path(self, tmp_path, monkeypatch):
        ctrl = _make_controller(["a"], suite_dir=tmp_path, preinit_eval=True)
        ctrl.begin_next_target()
        session = ctrl.get_active_session()

        captured = {}

        def fake_run_evaluation(model_path, model_key, eval_config, output_dir, *, eval_data_dir=None):
            captured["model_path"] = model_path
            captured["model_key"] = model_key
            captured["benchmarks"] = eval_config.benchmarks
            captured["output_dir"] = output_dir
            captured["eval_data_dir"] = eval_data_dir
            return {"status": "completed", "accuracy": 0.5}

        import benchmark.tools.evaluation as evaluation

        monkeypatch.setattr(evaluation, "run_evaluation", fake_run_evaluation)

        result = session.dispatch("submit_eval", {})

        assert result["status"] == "completed"
        assert captured["model_path"] == "/fake/model"
        assert captured["model_key"] == "llava-1.5-7b-hf"
        assert captured["benchmarks"] == ["HallusionBench"]

    def test_iteration_eval_still_requires_finetune(self, tmp_path):
        ctrl = _make_controller(["a"], suite_dir=tmp_path)
        ctrl.begin_next_target()
        session = ctrl.get_active_session()

        result = session.dispatch("submit_eval", {})

        assert result["status"] == "failed"
        assert "No fine-tuned model" in result["error"]

    def test_preinit_rejects_curate_and_finetune(self, tmp_path):
        ctrl = _make_controller(["a"], suite_dir=tmp_path, preinit_eval=True)
        ctrl.begin_next_target()
        session = ctrl.get_active_session()

        submit_result = session.dispatch("submit_curated_dataset", {"submission_path": "/tmp/nope"})
        finetune_result = session.dispatch("submit_finetune", {})

        assert submit_result["status"] == "failed"
        assert "eval-only" in submit_result["error"]
        assert finetune_result["status"] == "failed"
        assert "eval-only" in finetune_result["error"]


# ---------------------------------------------------------------------------
# Seeding the pre-init baseline eval (skip iter0, start at iter1)
# ---------------------------------------------------------------------------


def _write_seed(seed_root: Path, *, nest: str = "") -> Path:
    """Create a minimal baseline-eval seed (OCRBench flat-scalar shape)."""
    base = seed_root / nest if nest else seed_root
    results_dir = base / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "results.json").write_text(
        json.dumps({"fakemodel": {"OCRBench": {"Final Score": 239.0}}}),
        encoding="utf-8",
    )
    (base / "eval" / "eval_stdout.txt").write_text("log", encoding="utf-8")
    return seed_root


def _preinit_target(suite_dir: Path) -> Target:
    t = Target("a", 0, kind=TARGET_PREINIT_EVAL)
    t.run_dir = suite_dir / "iter_000"
    t.run_dir.mkdir(parents=True, exist_ok=True)
    t.task_path = t.run_dir / "task.resolved.yaml"
    t.task_path.write_text(
        _minimal_task_yaml("a").replace("[HallusionBench]", "[OCRBench]"),
        encoding="utf-8",
    )
    return t


class TestSeedPreinitEval:
    def test_resolve_seed_eval_dir_direct_and_nested(self, tmp_path):
        direct = _write_seed(tmp_path / "direct")
        assert _resolve_seed_eval_dir(direct) == direct / "eval"

        run_root = tmp_path / "run"
        _write_seed(run_root, nest="shared/iter_000")
        assert _resolve_seed_eval_dir(run_root) == run_root / "shared" / "iter_000" / "eval"

        iter_root = tmp_path / "iterparent"
        _write_seed(iter_root, nest="iter_000")
        assert _resolve_seed_eval_dir(iter_root) == iter_root / "iter_000" / "eval"

    def test_resolve_seed_eval_dir_missing_raises(self, tmp_path):
        (tmp_path / "empty").mkdir()
        with pytest.raises(ValueError, match="no eval/results/results.json"):
            _resolve_seed_eval_dir(tmp_path / "empty")

    def test_seed_marks_evaluated_and_copies_eval(self, tmp_path):
        seed = _write_seed(tmp_path / "seed")
        target = _preinit_target(tmp_path / "suite")

        _seed_preinit_eval(target, seed)

        assert target.state == COMPLETED
        # Eval artifacts copied into the new run_dir, results_dir repointed.
        copied = target.run_dir / "eval" / "results" / "results.json"
        assert copied.is_file()
        # Marker is terminal `evaluated` with reconstructed scores.
        status = read_status(target.run_dir)
        assert status["stage"] == STAGE_EVALUATED
        assert status["eval_result"]["status"] == "completed"
        assert status["eval_result"]["results"]["OCRBench"] == 239.0
        assert status["eval_result"]["results_dir"] == str(
            target.run_dir / "eval" / "results"
        )
        assert status["seed_source"] == str(seed)
        # No unrelated artifacts leaked alongside the copied eval.
        assert not (target.run_dir / "PROTOCOL.md").exists()
        assert not (target.run_dir / "workspace").exists()

    def test_seed_mismatched_benchmarks_raises(self, tmp_path):
        # Seed only has OCRBench; task wants HallusionBench -> no scores -> fail loud.
        seed = _write_seed(tmp_path / "seed")
        target = Target("a", 0, kind=TARGET_PREINIT_EVAL)
        target.run_dir = tmp_path / "suite" / "iter_000"
        target.run_dir.mkdir(parents=True, exist_ok=True)
        target.task_path = target.run_dir / "task.resolved.yaml"
        target.task_path.write_text(_minimal_task_yaml("a"), encoding="utf-8")
        with pytest.raises(ValueError, match="does not match task"):
            _seed_preinit_eval(target, seed)

    def test_derived_selection_skips_seeded_iter0(self, tmp_path):
        """End-to-end: a seeded iter0 marker makes derived `next` activate iter1."""
        ctrl = _make_controller(
            ["a"], iterations=2, suite_dir=tmp_path, preinit_eval=True
        )
        seed = _write_seed(tmp_path / "seed")
        preinit = ctrl.targets[0]
        # Point the preinit task at OCRBench so the seed parses.
        preinit.task_path.write_text(
            _minimal_task_yaml("a").replace("[HallusionBench]", "[OCRBench]"),
            encoding="utf-8",
        )
        _seed_preinit_eval(preinit, seed)
        ctrl._save_state()

        with patch.dict("os.environ", {"BENCHMARK_DERIVED_STATE": "1"}):
            resumed = SuiteController.from_state_file(tmp_path / "suite_state.json")
            result = resumed.begin_next_target()

        assert resumed.targets[0].state == COMPLETED
        assert result["status"] == "target_activated"
        assert result["iteration"] == 1
        assert result["kind"] == "iteration"
