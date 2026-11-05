"""Parser for experiment YAML files.

An experiment file declares everything that defines one benchmark run in a single
YAML document:

- ``profile``: machine registry to use (resolved against ``profiles/``)
- ``tasks``: list of task IDs (exactly one supported per run)
- ``iterations``: number of curate->finetune->eval iterations
- ``preinit_eval`` / ``preinit_eval_seed``: pre-init baseline (iter_000) lifecycle
- ``scaffold``: agent prompt scaffold (``protocols/slurm-apptainer/<scaffold>.md``)
- ``initial_curate``: optional curate.py / curation-dir seed for /workspace

Descriptive prose is plain YAML comments — it is documentation, not agent input.
The agent's instructions come entirely from the staged scaffold protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

# Same charset guard the launch scripts apply to a scaffold/initial-curate name:
# blocks spaces and path traversal.
_NAME_RE = "^[A-Za-z0-9._-]+$"


@dataclass
class Experiment:
    """Parsed content of an experiment YAML file."""

    profile: str
    tasks: list[str]
    iterations: int = 1
    preinit_eval: bool = False
    preinit_eval_seed: str | None = None
    scaffold: str = "plain"
    initial_curate: str | None = None
    # Number of training RNG seeds to finetune+eval per iteration. 1 (default) =
    # single finetune, byte-identical to legacy runs. >1 activates the harness
    # multi-seed path: N finetune+eval passes per iteration with distinct seeds,
    # exposed as per-seed result dirs + a per-question consensus for the autodiff.
    finetune_seeds: int = 1

    # Original path for error messages and snapshots.
    source_path: str | None = None


def parse_experiment(path: str | Path) -> Experiment:
    """Parse an experiment YAML file into an Experiment.

    Raises ValueError/FileNotFoundError for missing/invalid content.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Experiment file not found: {path}")
    text = path.read_text(encoding="utf-8")
    return parse_experiment_text(text, source_path=str(path))


def parse_experiment_text(text: str, *, source_path: str | None = None) -> Experiment:
    """Parse experiment YAML content from a string."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in experiment file: {exc}.{_src(source_path)}") from exc

    if data is None or not isinstance(data, dict):
        raise ValueError(
            f"Experiment file must be a YAML mapping, got "
            f"{type(data).__name__}.{_src(source_path)}"
        )

    profile = _extract_profile(data, source_path=source_path)
    tasks = _extract_tasks(data, source_path=source_path)
    iterations = _extract_iterations(data, source_path=source_path)
    finetune_seeds = _extract_finetune_seeds(data, source_path=source_path)
    preinit_eval = _extract_preinit_eval(data, source_path=source_path)
    preinit_eval_seed = _extract_preinit_eval_seed(data, source_path=source_path)
    scaffold = _extract_name(data, "scaffold", default="plain", source_path=source_path)
    initial_curate = _extract_name(
        data, "initial_curate", default=None, source_path=source_path
    )

    return Experiment(
        profile=profile,
        tasks=tasks,
        iterations=iterations,
        preinit_eval=preinit_eval,
        preinit_eval_seed=preinit_eval_seed,
        scaffold=scaffold,
        initial_curate=initial_curate,
        finetune_seeds=finetune_seeds,
        source_path=source_path,
    )


def resolve_experiment_path(
    name_or_path: str,
    experiments_dir: str | Path | None = None,
) -> Path:
    """Resolve an experiment name or path to an actual file.

    - If name_or_path is an existing file path, return it directly.
    - Otherwise treat it as a name and look in experiments_dir
      (default: ./experiments/) for {name}.yaml / {name}.yml.
    """
    p = Path(name_or_path)
    if p.exists() and p.is_file():
        return p

    base = Path(experiments_dir) if experiments_dir else Path.cwd() / "experiments"
    for candidate in (base / f"{name_or_path}.yaml", base / f"{name_or_path}.yml", base / name_or_path):
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Experiment not found: tried {p}, {base / (name_or_path + '.yaml')}, "
        f"{base / (name_or_path + '.yml')}"
    )


# ---------------------------------------------------------------------------
# Field extractors
# ---------------------------------------------------------------------------


def _extract_profile(data: dict, *, source_path: str | None = None) -> str:
    if "profile" not in data:
        raise ValueError(
            f"Experiment must include 'profile' (registry name).{_src(source_path)}"
        )
    profile = data["profile"]
    if not isinstance(profile, str) or not profile.strip():
        raise ValueError(
            f"'profile' must be a non-empty string.{_src(source_path)}"
        )
    return profile.strip()


def _extract_tasks(data: dict, *, source_path: str | None = None) -> list[str]:
    if "tasks" not in data:
        raise ValueError(
            f"Experiment must include 'tasks' (list of task IDs).{_src(source_path)}"
        )
    tasks = data["tasks"]
    if not isinstance(tasks, list) or len(tasks) == 0:
        raise ValueError(
            f"'tasks' must be a non-empty list of task IDs.{_src(source_path)}"
        )
    for i, t in enumerate(tasks):
        if not isinstance(t, str) or not t.strip():
            raise ValueError(
                f"tasks[{i}] must be a non-empty string.{_src(source_path)}"
            )
    return [t.strip() for t in tasks]


def _extract_iterations(data: dict, *, source_path: str | None = None) -> int:
    iterations = data.get("iterations", 1)
    if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 1:
        raise ValueError(
            f"'iterations' must be a positive integer, got {iterations!r}.{_src(source_path)}"
        )
    return iterations


def _extract_finetune_seeds(data: dict, *, source_path: str | None = None) -> int:
    value = data.get("finetune_seeds", 1)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(
            f"'finetune_seeds' must be a positive integer, got {value!r}.{_src(source_path)}"
        )
    return value


def _extract_preinit_eval(data: dict, *, source_path: str | None = None) -> bool:
    value = data.get("preinit_eval", False)
    if not isinstance(value, bool):
        raise ValueError(
            f"'preinit_eval' must be a boolean, got {value!r}.{_src(source_path)}"
        )
    return value


def _extract_preinit_eval_seed(data: dict, *, source_path: str | None = None) -> str | None:
    value = data.get("preinit_eval_seed")
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"'preinit_eval_seed' must be a non-empty string path, got {value!r}."
            f"{_src(source_path)}"
        )
    return value.strip()


def _extract_name(
    data: dict,
    key: str,
    *,
    default: str | None,
    source_path: str | None = None,
) -> str | None:
    """Extract a bare-name field (scaffold / initial_curate).

    A YAML ``null`` or absent value falls back to ``default``. A present value
    must be a non-empty string matching the name charset (no spaces/traversal).
    """
    import re

    value = data.get(key, default)
    if value is None:
        return default
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"'{key}' must be a non-empty string, got {value!r}.{_src(source_path)}"
        )
    value = value.strip()
    if not re.match(_NAME_RE, value):
        raise ValueError(
            f"'{key}' has invalid characters (allowed: A-Z a-z 0-9 . _ -): "
            f"{value!r}.{_src(source_path)}"
        )
    return value


def _src(source_path: str | None) -> str:
    return f" (in {source_path})" if source_path else ""
