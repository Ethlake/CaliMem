from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def artifact_root() -> Path:
    explicit = os.environ.get("BENCHMARK_ARTIFACT_ROOT")
    if explicit:
        return Path(explicit).expanduser().resolve()

    root = repo_root()
    workspace_artifacts = root.parent / "artifacts" / "curation-bench"
    if workspace_artifacts.parent.exists():
        return workspace_artifacts.resolve()
    return root


def suite_dir_from_env() -> Path | None:
    explicit = os.environ.get("BENCHMARK_SUITE_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()
    return None


def output_root() -> Path:
    explicit = os.environ.get("BENCHMARK_OUTPUT_ROOT")
    if explicit:
        return Path(explicit).expanduser().resolve()
    return artifact_root() / "runs"
