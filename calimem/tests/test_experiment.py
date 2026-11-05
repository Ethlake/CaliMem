"""Tests for the experiment YAML parser."""

import pytest

from benchmark.core.experiment import (
    Experiment,
    parse_experiment,
    parse_experiment_text,
    resolve_experiment_path,
)


class TestParseExperimentText:
    def test_basic(self):
        text = """\
profile: slurm-full
tasks:
  - task_a
iterations: 3
preinit_eval: true
scaffold: skill
initial_curate: embedding-v0
"""
        result = parse_experiment_text(text)
        assert result.profile == "slurm-full"
        assert result.tasks == ["task_a"]
        assert result.iterations == 3
        assert result.preinit_eval is True
        assert result.scaffold == "skill"
        assert result.initial_curate == "embedding-v0"

    def test_defaults(self):
        text = "profile: p\ntasks:\n  - only_task\n"
        result = parse_experiment_text(text)
        assert result.iterations == 1
        assert result.preinit_eval is False
        assert result.preinit_eval_seed is None
        assert result.scaffold == "plain"
        assert result.initial_curate is None

    def test_null_initial_curate_is_none(self):
        result = parse_experiment_text("profile: p\ntasks:\n  - t\ninitial_curate: null\n")
        assert result.initial_curate is None

    def test_null_scaffold_falls_back_to_default(self):
        result = parse_experiment_text("profile: p\ntasks:\n  - t\nscaffold: null\n")
        assert result.scaffold == "plain"

    def test_missing_profile_raises(self):
        with pytest.raises(ValueError, match="must include 'profile'"):
            parse_experiment_text("tasks:\n  - t\n")

    def test_empty_profile_raises(self):
        with pytest.raises(ValueError, match="profile.*non-empty"):
            parse_experiment_text("profile: ''\ntasks:\n  - t\n")

    def test_missing_tasks_raises(self):
        with pytest.raises(ValueError, match="must include 'tasks'"):
            parse_experiment_text("profile: p\niterations: 2\n")

    def test_empty_tasks_raises(self):
        with pytest.raises(ValueError, match="non-empty list"):
            parse_experiment_text("profile: p\ntasks: []\n")

    def test_invalid_task_entry_raises(self):
        with pytest.raises(ValueError, match="tasks\\[1\\] must be a non-empty string"):
            parse_experiment_text("profile: p\ntasks:\n  - good\n  - 123\n")

    def test_invalid_iterations_zero(self):
        with pytest.raises(ValueError, match="positive integer"):
            parse_experiment_text("profile: p\ntasks:\n  - t\niterations: 0\n")

    def test_invalid_preinit_eval_raises(self):
        with pytest.raises(ValueError, match="preinit_eval.*boolean"):
            parse_experiment_text("profile: p\ntasks:\n  - t\npreinit_eval: yes please\n")

    def test_preinit_eval_seed_parsed(self):
        text = "profile: p\ntasks:\n  - t\npreinit_eval_seed: /runs/x/iter_000\n"
        assert parse_experiment_text(text).preinit_eval_seed == "/runs/x/iter_000"

    def test_invalid_scaffold_charset_raises(self):
        with pytest.raises(ValueError, match="scaffold.*invalid characters"):
            parse_experiment_text("profile: p\ntasks:\n  - t\nscaffold: ../evil\n")

    def test_invalid_initial_curate_charset_raises(self):
        with pytest.raises(ValueError, match="initial_curate.*invalid characters"):
            parse_experiment_text("profile: p\ntasks:\n  - t\ninitial_curate: a/b\n")

    def test_not_mapping_raises(self):
        with pytest.raises(ValueError, match="must be a YAML mapping"):
            parse_experiment_text("- just a list\n")

    def test_invalid_yaml_raises(self):
        with pytest.raises(ValueError, match="Invalid YAML"):
            parse_experiment_text(": bad: yaml: {{\n")

    def test_source_path_in_error(self):
        with pytest.raises(ValueError, match="my_file.yaml"):
            parse_experiment_text("tasks:\n  - t\n", source_path="my_file.yaml")


class TestParseExperimentFile:
    def test_from_file(self, tmp_path):
        f = tmp_path / "exp.yaml"
        f.write_text("profile: p\ntasks:\n  - t1\niterations: 2\n")
        result = parse_experiment(f)
        assert result.tasks == ["t1"]
        assert result.iterations == 2
        assert str(f) in (result.source_path or "")

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            parse_experiment(tmp_path / "missing.yaml")


class TestResolveExperimentPath:
    def test_name_resolves_in_dir(self, tmp_path):
        (tmp_path / "smoke.yaml").write_text("profile: p\ntasks:\n  - t\n")
        resolved = resolve_experiment_path("smoke", experiments_dir=tmp_path)
        assert resolved == tmp_path / "smoke.yaml"

    def test_existing_path_returned_directly(self, tmp_path):
        f = tmp_path / "custom.yaml"
        f.write_text("profile: p\ntasks:\n  - t\n")
        assert resolve_experiment_path(str(f)) == f

    def test_unknown_name_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Experiment not found"):
            resolve_experiment_path("nope", experiments_dir=tmp_path)
