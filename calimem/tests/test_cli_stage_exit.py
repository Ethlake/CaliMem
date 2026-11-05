import argparse
import json

import pytest

from benchmark import cli


class FakeSession:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def dispatch(self, tool_name, args):
        self.calls.append((tool_name, args))
        return self.result


class FakeSuite:
    def __init__(self, result):
        self.session = FakeSession(result)
        self.completed_result = None
        self.finetune_result = None
        self.eval_failure = None

    def get_active_session(self):
        return self.session

    def mark_target_completed(self, result):
        self.completed_result = result

    def record_finetune_result(self, result):
        self.finetune_result = result

    def record_eval_failure(self, result):
        self.eval_failure = result


def test_resolve_suite_dir_prefers_explicit_arg(monkeypatch, tmp_path):
    env_suite = tmp_path / "env-suite"
    arg_suite = tmp_path / "arg-suite"
    monkeypatch.setenv("BENCHMARK_SUITE_DIR", str(env_suite))

    resolved = cli._resolve_suite_dir(argparse.Namespace(suite_dir=str(arg_suite)))

    assert resolved == arg_suite.resolve()


def test_resolve_suite_dir_uses_env(monkeypatch, tmp_path):
    suite = tmp_path / "suite"
    monkeypatch.setenv("BENCHMARK_SUITE_DIR", str(suite))

    resolved = cli._resolve_suite_dir(argparse.Namespace(suite_dir=None))

    assert resolved == suite.resolve()


def test_resolve_suite_dir_fails_without_arg_or_env(monkeypatch):
    monkeypatch.delenv("BENCHMARK_SUITE_DIR", raising=False)

    with pytest.raises(SystemExit, match="BENCHMARK_SUITE_DIR"):
        cli._resolve_suite_dir(argparse.Namespace(suite_dir=None))


def test_finetune_command_exits_nonzero_after_failed_stage_json(monkeypatch, capsys):
    suite = FakeSuite({"status": "failed", "error": "training failed"})
    monkeypatch.setattr(cli, "_load_suite", lambda args: suite)

    with pytest.raises(SystemExit) as exc:
        cli.cmd_finetune(argparse.Namespace(suite_dir=None))

    assert exc.value.code == 1
    assert suite.session.calls == [("submit_finetune", {})]
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


def test_finetune_command_keeps_zero_exit_for_completed_stage(monkeypatch, capsys):
    suite = FakeSuite({"status": "completed", "model_path": "/tmp/model"})
    monkeypatch.setattr(cli, "_load_suite", lambda args: suite)

    cli.cmd_finetune(argparse.Namespace(suite_dir=None))

    assert suite.session.calls == [("submit_finetune", {})]
    assert json.loads(capsys.readouterr().out)["status"] == "completed"


def test_eval_command_exits_nonzero_and_does_not_mark_failed_eval(monkeypatch, capsys):
    suite = FakeSuite({"status": "failed", "error": "eval failed"})
    monkeypatch.setattr(cli, "_load_suite", lambda args: suite)

    with pytest.raises(SystemExit) as exc:
        cli.cmd_eval(argparse.Namespace(suite_dir=None))

    assert exc.value.code == 1
    assert suite.session.calls == [("submit_eval", {})]
    assert suite.completed_result is None
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


def test_eval_refused_in_readonly_agent_container(monkeypatch, capsys):
    monkeypatch.setenv("BENCHMARK_READONLY_SUITE", "1")
    # _load_suite must not even be reached.
    monkeypatch.setattr(cli, "_load_suite", lambda args: (_ for _ in ()).throw(AssertionError("loaded")))
    with pytest.raises(SystemExit) as exc:
        cli.cmd_eval(argparse.Namespace(suite_dir=None))
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "failed"
    assert "read-only" in out["error"]
    assert "run_judge_eval_srun.sh" in out["error"]


def test_finetune_refused_in_readonly_agent_container(monkeypatch, capsys):
    monkeypatch.setenv("BENCHMARK_READONLY_SUITE", "1")
    monkeypatch.setattr(cli, "_load_suite", lambda args: (_ for _ in ()).throw(AssertionError("loaded")))
    with pytest.raises(SystemExit) as exc:
        cli.cmd_finetune(argparse.Namespace(suite_dir=None))
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "failed"
    assert "run_bench_stage_srun.sh finetune" in out["error"]


def test_eval_not_refused_without_readonly_flag(monkeypatch, capsys):
    monkeypatch.delenv("BENCHMARK_READONLY_SUITE", raising=False)
    result = {"status": "completed", "accuracy": 0.5}
    suite = FakeSuite(result)
    monkeypatch.setattr(cli, "_load_suite", lambda args: suite)
    cli.cmd_eval(argparse.Namespace(suite_dir=None))
    assert suite.completed_result == result


def test_eval_command_marks_completed_eval(monkeypatch, capsys):
    result = {"status": "completed", "accuracy": 0.5}
    suite = FakeSuite(result)
    monkeypatch.setattr(cli, "_load_suite", lambda args: suite)

    cli.cmd_eval(argparse.Namespace(suite_dir=None))

    assert suite.session.calls == [("submit_eval", {})]
    assert suite.completed_result == result
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
