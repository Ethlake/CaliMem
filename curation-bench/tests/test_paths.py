from benchmark.core import paths


def test_workspace_artifact_paths(monkeypatch, tmp_path):
    repo = tmp_path / "curation-bench"
    artifacts = tmp_path / "artifacts"
    repo.mkdir()
    artifacts.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    monkeypatch.delenv("BENCHMARK_ARTIFACT_ROOT", raising=False)
    monkeypatch.delenv("BENCHMARK_SUITE_DIR", raising=False)
    monkeypatch.delenv("BENCHMARK_OUTPUT_ROOT", raising=False)

    assert paths.artifact_root() == artifacts / "curation-bench"
    assert paths.suite_dir_from_env() is None
    assert paths.output_root() == artifacts / "curation-bench" / "runs"


def test_path_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("BENCHMARK_ARTIFACT_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv("BENCHMARK_SUITE_DIR", str(tmp_path / "suite"))
    monkeypatch.setenv("BENCHMARK_OUTPUT_ROOT", str(tmp_path / "runs"))

    assert paths.artifact_root() == (tmp_path / "root").resolve()
    assert paths.suite_dir_from_env() == (tmp_path / "suite").resolve()
    assert paths.output_root() == (tmp_path / "runs").resolve()
