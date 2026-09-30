"""SuiteController: manages a multi-task, multi-iteration benchmark suite.

Responsibilities:
- Parse an experiments/<name>.yaml file and profile to build the target queue
- Derive each target's state from per-iteration status.json markers
- Create Session instances per target
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.paths import output_root as default_output_root
from ..core.profile import Profile, find_default_profile, load_profile, resolve_profile_path
from ..core.experiment import parse_experiment
from ..core.task import render_task_for_run, resolve_task_template

logger = logging.getLogger(__name__)

# Target states
PENDING = "pending"
ACTIVE = "active"
COMPLETED = "completed"
FAILED = "failed"

# Target kinds
TARGET_ITERATION = "iteration"
TARGET_PREINIT_EVAL = "preinit_eval"

# ---------------------------------------------------------------------------
# Derived-state model (the read-only suite mount)
# ---------------------------------------------------------------------------
#
# The suite/session state machine never persists mutable state under <suite>.
# Each iteration's outcome lives in a compute-node-written per-iteration marker
# (status.json), and the active slot is DERIVED from those markers so the agent
# container can mount <suite> read-only.
#
# Selection rule (identical for `next` (agent) and `finetune`/`eval` (compute), so
# the two cross-process callers agree without a persisted active_index): the active
# slot is the first iteration whose status.json stage is not ``evaluated``.
# ``evaluated`` is the single terminal stage; *_failed markers are non-terminal
# (informational + retry-safe) so a re-run re-selects the same slot.

STATUS_FILE = "status.json"

STAGE_FINETUNED = "finetuned"
STAGE_EVALUATED = "evaluated"
STAGE_FINETUNE_FAILED = "finetune_failed"
STAGE_EVAL_FAILED = "eval_failed"

# status.json stages mapped onto the in-memory Target.state used by get_run_plan.
_STAGE_TO_STATE = {
    STAGE_FINETUNED: ACTIVE,
    STAGE_EVALUATED: COMPLETED,
    STAGE_FINETUNE_FAILED: FAILED,
    STAGE_EVAL_FAILED: FAILED,
}


def _status_path(run_dir: Path) -> Path:
    return Path(run_dir) / STATUS_FILE


def read_status(run_dir: Path | None) -> dict[str, Any] | None:
    """Read a per-iteration status.json marker (None if absent/unreadable)."""
    if run_dir is None:
        return None
    path = _status_path(run_dir)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Ignoring unreadable status marker %s: %s", path, exc)
        return None


def write_status(run_dir: Path, **updates: Any) -> None:
    """Merge ``updates`` into a per-iteration status.json marker, atomically.

    The agent's read-only `next` reads these concurrently with compute-node writes,
    so write-temp-rename for atomic visibility. Existing fields are preserved unless
    overwritten (e.g. an eval marker keeps the finetune marker's finetune_model_path).
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    current = read_status(run_dir) or {}
    current.update(updates)
    current["updated_epoch"] = int(time.time())
    path = _status_path(run_dir)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _workspace_host_dir(run_dir: Path) -> Path:
    """Host path of the live agent ``/workspace`` for a given run_dir.

    Derived/``shared`` layout: ``<run_root>/shared/iter_NNN`` ->
    ``<run_root>/_agent/workspace`` (two levels up).
    """
    run_dir = Path(run_dir)
    return run_dir.parent.parent / "_agent" / "workspace"


class Target:
    """One (task_id, iteration) combination in the suite."""

    __slots__ = ("task_id", "iteration", "kind", "state", "run_dir", "task_path", "eval_result")

    def __init__(
        self,
        task_id: str,
        iteration: int,
        *,
        kind: str = TARGET_ITERATION,
    ) -> None:
        if kind not in (TARGET_ITERATION, TARGET_PREINIT_EVAL):
            raise ValueError(f"Unknown target kind: {kind!r}")
        self.task_id = task_id
        self.iteration = iteration
        self.kind = kind
        self.state: str = PENDING
        self.run_dir: Path | None = None
        self.task_path: Path | None = None
        self.eval_result: dict | None = None

    @property
    def key(self) -> str:
        if self.kind == TARGET_PREINIT_EVAL:
            return f"{self.task_id}_eval0"
        return f"{self.task_id}_iter{self.iteration}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "iteration": self.iteration,
            "kind": self.kind,
            "state": self.state,
            "key": self.key,
            "run_dir": str(self.run_dir) if self.run_dir else None,
            "eval_result": self.eval_result,
        }


class SuiteController:
    """Manages the lifecycle of a benchmark suite."""

    def __init__(
        self,
        *,
        targets: list[Target],
        suite_dir: Path,
        profile: Profile,
        strategy_text: str = "",
        prompt_source: str | None = None,
        agent: str | None = None,
        finetune_seeds: int = 1,
    ) -> None:
        self.targets = targets
        self.suite_dir = suite_dir
        self.profile = profile
        self.strategy_text = strategy_text
        self.prompt_source = prompt_source
        self.agent = agent
        self.finetune_seeds = finetune_seeds
        self._active_index: int | None = None
        self._session: Any = None  # Current Session instance (lazy import)
        self._state_path = suite_dir / "suite_state.json"

    # ------------------------------------------------------------------
    # Factory: build from an experiment file + profile
    # ------------------------------------------------------------------

    @classmethod
    def from_experiment(
        cls,
        experiment_path: str | Path,
        *,
        profiles_dir: str | Path | None = None,
        output_root: str | Path | None = None,
        suite_stamp: str | None = None,
        agent: str | None = None,
    ) -> "SuiteController":
        """Initialize a suite from a single experiment YAML file.

        This always creates a fresh suite. Resume existing runs by loading the
        static ``suite_state.json`` manifest through ``from_state_file`` and
        deriving each target's state from its status.json marker.
        """
        experiment = parse_experiment(experiment_path)

        # Resolve profile (single source: the experiment's `profile:` field).
        resolved_profile_path = _resolve_profile(
            None, experiment.profile, profiles_dir
        )
        profile = load_profile(resolved_profile_path)

        # Inject profile env vars into os.environ so training/eval subprocesses see them.
        # Use setdefault: do NOT override values already set by the ambient environment
        # (e.g., a launcher may remap host GPU IDs to container-local IDs before launch).
        if profile.env:
            import os
            for key, val in profile.env.items():
                os.environ.setdefault(key, val)

        # One run = one task. The iteration-indexed run layout
        # (runs/<run_id>/iter_NNN) drops the task label, so multi-task suites are
        # no longer representable. Fail loudly instead of silently colliding.
        distinct_tasks = list(dict.fromkeys(experiment.tasks))
        if len(distinct_tasks) != 1:
            raise ValueError(
                "Exactly one task per run is supported; the experiment defines "
                f"{len(distinct_tasks)}: {distinct_tasks}. Split into separate runs."
            )

        # Build target queue: optional eval0, then all iterations of the task.
        targets = _build_target_queue(
            experiment.tasks,
            experiment.iterations,
            preinit_eval=experiment.preinit_eval,
        )

        # Create suite directory
        if not suite_stamp:
            suite_stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%S_%f")
            if agent:
                suite_stamp = f"{suite_stamp}_{agent}"
        base = Path(output_root) if output_root else default_output_root()
        # the read-only suite: the agent reads exactly one subtree —
        # runs/<stamp>/shared — so suite content (manifest + iter_NNN/) lives under
        # shared/, while the run root (runs/<stamp>/{_agent,_slurm,_stage}) is never
        # bound to the agent.
        suite_dir = base / suite_stamp / "shared"
        suite_dir.mkdir(parents=True, exist_ok=True)

        # Resolve task templates and create per-target directories
        for target in targets:
            target.run_dir = suite_dir / _run_dir_name(target)
            target.run_dir.mkdir(parents=True, exist_ok=True)
            template_path = resolve_task_template(target.task_id)
            dataset_path = _resolve_dataset_path(target.task_id, profile, template_path)
            model_path = _resolve_model_path(target.task_id, profile, template_path)
            target.task_path = render_task_for_run(
                template_path, dataset_path, model_path, target.run_dir
            )

        # Optionally seed the pre-init baseline eval (iter_000) from a prior run so
        # the agent starts at iter1 instead of re-running the deterministic base eval.
        if experiment.preinit_eval:
            preinit_target = next(
                (t for t in targets if t.kind == TARGET_PREINIT_EVAL), None
            )
            if preinit_target is not None:
                seed = experiment.preinit_eval_seed or profile.preinit_eval_seed_map.get(
                    preinit_target.task_id
                )
                if seed:
                    _seed_preinit_eval(preinit_target, seed)

        ctrl = cls(
            targets=targets,
            suite_dir=suite_dir,
            profile=profile,
            strategy_text="",
            prompt_source=str(experiment_path),
            agent=agent,
            finetune_seeds=experiment.finetune_seeds,
        )
        # Write the static suite_state.json manifest (target list + run dirs). It is
        # never mutated after init; per-target state is derived from status.json.
        ctrl._save_state()
        # Persist the launch config into the run root for reproducibility/resume:
        # a verbatim copy of the experiment file and the resolved profile. The run
        # root is the suite_dir's parent (the `shared/` subtree).
        _snapshot_launch_config(suite_dir, experiment.source_path, resolved_profile_path)
        return ctrl

    @classmethod
    def from_state_file(cls, state_path: str | Path) -> "SuiteController":
        """Resume a suite from its static suite_state.json manifest.

        The manifest carries the target list and run dirs (written once at init);
        each target's state is derived from its status.json marker, not read back
        from the manifest.
        """
        state_path = Path(state_path)
        data = json.loads(state_path.read_text(encoding="utf-8"))
        suite_dir = Path(data["suite_dir"])

        # Reconstruct profile (it was saved alongside)
        profile_path = data.get("profile_path")
        profile = load_profile(profile_path) if profile_path else Profile()

        # Inject profile env vars into os.environ so training/eval subprocesses see them.
        # Use setdefault: do NOT override values already set by the ambient environment
        # (e.g., a launcher may remap host GPU IDs to container-local IDs before launch).
        if profile.env:
            import os
            for key, val in profile.env.items():
                os.environ.setdefault(key, val)

        targets = []
        for td in data["targets"]:
            t = Target(
                td["task_id"],
                td["iteration"],
                kind=td.get("kind", TARGET_ITERATION),
            )
            t.state = td["state"]
            t.run_dir = Path(td["run_dir"]) if td.get("run_dir") else None
            t.task_path = Path(td["task_path"]) if td.get("task_path") else None
            t.eval_result = td.get("eval_result")
            targets.append(t)

        ctrl = cls(
            targets=targets,
            suite_dir=suite_dir,
            profile=profile,
            strategy_text=data.get("strategy_text", ""),
            prompt_source=data.get("prompt_source"),
            agent=data.get("agent"),
            finetune_seeds=data.get("finetune_seeds", 1),
        )
        # Ignore any persisted target states: hydrate each target's state from its
        # status.json marker and derive the active slot (first non-evaluated).
        # Nothing under <suite> is mutated by load.
        ctrl._hydrate_from_markers()
        return ctrl

    # ------------------------------------------------------------------
    # Suite-level operations
    # ------------------------------------------------------------------

    def get_run_plan(self) -> dict[str, Any]:
        """Return the full target queue with states and progress."""
        active = self.active_target
        completed = sum(1 for t in self.targets if t.state == COMPLETED)
        failed = sum(1 for t in self.targets if t.state == FAILED)
        pending = sum(1 for t in self.targets if t.state == PENDING)
        return {
            "suite_dir": str(self.suite_dir),
            "total_targets": len(self.targets),
            "completed": completed,
            "failed": failed,
            "pending": pending,
            "active_target": active.to_dict() if active else None,
            "targets": [t.to_dict() for t in self.targets],
        }

    def begin_next_target(self) -> dict[str, Any]:
        """Return the active target (derived selection).

        Re-hydrates each target's state from its status.json marker and returns the
        first non-``evaluated`` slot. Read-only: nothing under <suite> is written.

        If BENCHMARK_CURRENT_TASK env var is set, only targets belonging to
        that task are considered.

        Returns the active target's context, a task-done marker, or suite completion.
        """
        import os as _os
        current_task_filter = _os.environ.get("BENCHMARK_CURRENT_TASK")

        self._hydrate_from_markers()
        target = self.active_target
        if target is not None and (
            current_task_filter is None or target.task_id == current_task_filter
        ):
            return self._build_target_context(target)

        # No non-evaluated slot for this caller: everything is done.
        if current_task_filter:
            return {
                "status": "task_done",
                "task_id": current_task_filter,
                "message": f"All iterations of {current_task_filter} are processed.",
            }
        return {
            "status": "suite_completed",
            "message": "All targets processed.",
            "summary": self.get_run_plan(),
        }

    # ------------------------------------------------------------------
    # Target-level: completion via submit_eval
    # ------------------------------------------------------------------

    def mark_target_completed(self, eval_result: dict) -> None:
        """Called by submit_eval() on success to immediately mark target COMPLETED."""
        if self._active_index is None:
            return
        target = self.targets[self._active_index]
        # Write the terminal `evaluated` marker + workspace snapshot. No
        # suite_state mutation; the marker is the source of truth.
        target.state = COMPLETED
        target.eval_result = eval_result
        if target.run_dir is not None:
            write_status(
                Path(target.run_dir),
                stage=STAGE_EVALUATED,
                eval_result=eval_result,
                error=None,
            )
            _snapshot_workspace(Path(target.run_dir))
        logger.info("Target %s marked evaluated", target.key)

    @property
    def active_target(self) -> Target | None:
        if self._active_index is not None:
            return self.targets[self._active_index]
        return None

    def get_active_session(self) -> Any:
        """Return the Session for the current active target, creating it if needed."""
        if self._active_index is None:
            raise RuntimeError("No active target. Call begin_next_target() first.")
        target = self.targets[self._active_index]
        if self._session is None:
            self._session = self._create_session(target)
        return self._session

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Derived-state model (marker-driven; no <suite> writes from the agent)
    # ------------------------------------------------------------------

    def _hydrate_from_markers(self) -> None:
        """Set each target's in-memory state/eval_result from its status.json marker.

        Derived mode only. The active slot is the first non-``evaluated`` target.
        """
        active_idx: int | None = None
        for i, t in enumerate(self.targets):
            status = read_status(t.run_dir)
            stage = status.get("stage") if status else None
            t.state = _STAGE_TO_STATE.get(stage, PENDING)
            t.eval_result = (status or {}).get("eval_result")
            if active_idx is None and stage != STAGE_EVALUATED:
                active_idx = i
        self._active_index = active_idx

    def record_finetune_result(self, result: dict[str, Any]) -> None:
        """Write the finetune marker for the active iteration."""
        target = self.active_target
        if target is None or target.run_dir is None:
            return
        if result.get("status") == "completed":
            write_status(
                Path(target.run_dir),
                stage=STAGE_FINETUNED,
                finetune_model_path=result.get("model_path"),
                # Multi-seed path records the full per-seed model list for the
                # finetune->eval handoff; absent (None) for single-seed runs.
                finetune_models=result.get("finetune_models"),
                eval_result=None,
                error=None,
            )
        elif "job_id" in result:
            # A genuine training subprocess ran and failed (pre-check rejections —
            # no submission, no config — carry no job_id and consume no slot).
            write_status(
                Path(target.run_dir),
                stage=STAGE_FINETUNE_FAILED,
                finetune_model_path=None,
                error=result.get("error"),
            )

    def record_eval_failure(self, result: dict[str, Any]) -> None:
        """Write a non-terminal eval-failure marker (retry-safe)."""
        target = self.active_target
        if target is None or target.run_dir is None:
            return
        # Only when the eval subprocess actually ran (results_dir present); pre-check
        # rejections (no model / no eval_config) carry no results_dir, consume no slot.
        if "results_dir" in result:
            write_status(
                Path(target.run_dir),
                stage=STAGE_EVAL_FAILED,
                error=result.get("error"),
            )

    def _create_session(self, target: Target) -> Any:
        """Create a Session instance for the given target."""
        from .session import Session

        session = Session(
            task_path=str(target.task_path),
            run_dir=str(target.run_dir),
            default_submission_path=_agent_submission_path(
                target.run_dir, "curated/final_submission"
            ),
        )
        # Override env-var based fields with suite-level config
        session.iteration = target.iteration
        session._eval_data_dir = self.profile.eval_data_dir
        session.finetune_seeds = self.finetune_seeds

        # No session_state.json: reconstruct the cross-stage handoff from the
        # filesystem. The curated submission is the constant /workspace/output/curated
        # (host bind source), and the finetuned model path lives in the finetune
        # marker for the finetune->eval handoff.
        if target.run_dir is not None and target.kind != TARGET_PREINIT_EVAL:
            session.last_submission_path = str(
                _workspace_host_dir(target.run_dir) / "output" / "curated"
            )
            status = read_status(target.run_dir)
            if status:
                session.finetune_model_path = status.get("finetune_model_path")
                session.finetune_models = status.get("finetune_models")
        session.target_kind = target.kind
        return session

    def _build_target_context(self, target: Target) -> dict[str, Any]:
        """Build the context dict returned by begin_next_target."""
        from ..core.task import load_task_spec

        task = load_task_spec(str(target.task_path))
        context = {
            "status": "target_activated",
            "target_key": target.key,
            "task_id": target.task_id,
            "iteration": target.iteration,
            "kind": target.kind,
            "run_dir": str(target.run_dir),
            "task_goal": task.goal,
            "default_submission_path": _agent_submission_path(
                target.run_dir, task.default_submission_dir
            ),
            "dataset_path": _agent_dataset_path(task.dataset.local_path),
        }
        if target.kind == TARGET_PREINIT_EVAL:
            context["status"] = "baseline_eval_activated"
            context["stage"] = "eval_base"
        return context

    def _save_state(self) -> None:
        """Write the static suite_state.json manifest.

        Written once at init (host-side); never mutated afterwards. Carries the
        launch config and the target list (task_id, run_dir, key, task_path) that
        ``from_state_file`` and the Slurm launch scripts read back. Per-target
        state is derived from each iteration's status.json marker, not this file.
        """
        data = {
            "suite_dir": str(self.suite_dir),
            "profile_path": self.profile.source_path,
            "strategy_text": self.strategy_text,
            "prompt_source": self.prompt_source,
            "agent": self.agent,
            "finetune_seeds": self.finetune_seeds,
            "targets": [],
        }
        for t in self.targets:
            td = t.to_dict()
            td["task_path"] = str(t.task_path) if t.task_path else None
            data["targets"].append(td)
        self._state_path.write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------


def _run_dir_name(target: Target) -> str:
    """Directory name for a target's run dir: iteration-indexed, task-label-free.

    preinit_eval (iteration 0) -> ``iter_000``; iteration i -> ``iter_{i:03d}``.
    """
    return f"iter_{target.iteration:03d}"


def _resolve_seed_eval_dir(seed: str | Path) -> Path:
    """Find the ``eval`` dir inside a baseline-eval seed pointer.

    Accepts an iter_000-style dir (contains ``eval/results/results.json``), a run
    root or ``shared`` dir (resolve ``iter_000`` / ``shared/iter_000`` under it).
    Fails loudly if no ``eval/results/results.json`` is found.
    """
    seed = Path(seed).expanduser()
    candidates = [seed, seed / "iter_000", seed / "shared" / "iter_000"]
    for base in candidates:
        if (base / "eval" / "results" / "results.json").is_file():
            return base / "eval"
    raise ValueError(
        f"preinit_eval_seed {seed} has no eval/results/results.json "
        f"(tried {', '.join(str(c) for c in candidates)})."
    )


def _seed_preinit_eval(target: Target, seed: str | Path) -> None:
    """Seed iter_000 from a prior baseline eval and mark it ``evaluated``.

    Copies only the seed's ``eval`` subtree into ``target.run_dir`` (so unrelated
    run artifacts such as PROTOCOL.md or stale workspaces never come along), then
    writes a terminal status.json marker whose ``eval_result`` is reconstructed
    from the copied ``results.json`` exactly as a real eval0 would record it.
    Derived-state selection then skips iter_000 and activates iter1.
    """
    from ..core.task import load_task_spec
    from .evaluation import _parse_results

    seed_eval = _resolve_seed_eval_dir(seed)
    run_dir = Path(target.run_dir)
    dest_eval = run_dir / "eval"
    if dest_eval.exists():
        shutil.rmtree(dest_eval)
    shutil.copytree(seed_eval, dest_eval)

    task = load_task_spec(str(target.task_path))
    benchmarks = task.eval_config.benchmarks if task.eval_config else None
    if not benchmarks:
        raise ValueError(
            f"Cannot seed eval0 for {target.task_id}: task has no eval_config benchmarks."
        )
    results_dir = dest_eval / "results"
    results, normalized, accuracy = _parse_results(results_dir, benchmarks)
    if not results:
        raise ValueError(
            f"preinit_eval_seed {seed} results.json has no scores for this task's "
            f"benchmarks {benchmarks}; seed does not match task {target.task_id}."
        )

    eval_result = {
        "status": "completed",
        "results_dir": str(results_dir),
        "results": results,
        "normalized": normalized,
        "accuracy": accuracy,
        "error": None,
    }
    target.state = COMPLETED
    target.eval_result = eval_result
    write_status(
        run_dir,
        stage=STAGE_EVALUATED,
        eval_result=eval_result,
        error=None,
        seed_source=str(Path(seed).expanduser()),
    )
    logger.info(
        "Seeded baseline eval0 for %s from %s (accuracy=%.4f)",
        target.key, seed, accuracy,
    )


def _agent_submission_path(run_dir: Path, default_submission_dir: str) -> str:
    """Agent-facing curated-output path.

    On the cluster the launcher exports ``BENCH_AGENT_SUBMISSION_PATH`` (the abstracted
    in-container path, e.g. ``/workspace/output/curated``). Without it, fall back
    to the run-dir location for non-container/legacy use.
    """
    override = os.environ.get("BENCH_AGENT_SUBMISSION_PATH")
    if override:
        return override
    return str(run_dir / default_submission_dir)


def _agent_dataset_path(local_path: str) -> str:
    """Agent-facing dataset input path (``/data/raw`` on the cluster via env)."""
    return os.environ.get("BENCH_AGENT_DATASET_PATH") or local_path


def _snapshot_workspace(run_dir: Path) -> None:
    """Full-copy the live agent workspace into ``<run_dir>/workspace``.

    The live workspace is the launcher's ``<suite>/_agent/workspace`` (bind source
    of the agent's ``/workspace``). No-op when it does not exist (non-cluster/tests).
    """
    workspace_host = _workspace_host_dir(run_dir)
    if not workspace_host.is_dir():
        return
    dest = run_dir / "workspace"
    try:
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(workspace_host, dest, symlinks=True)
    except OSError as exc:
        logger.warning("workspace snapshot failed for %s: %s", run_dir, exc)


def _build_target_queue(
    task_ids: list[str],
    iterations: int,
    *,
    preinit_eval: bool = False,
) -> list[Target]:
    """Build an ordered target queue.

    For each task, an optional eval-only target seeds the queue before regular
    curation/training/eval iterations.
    """
    targets = []
    for task_id in task_ids:
        if preinit_eval:
            targets.append(
                Target(task_id, 0, kind=TARGET_PREINIT_EVAL)
            )
        for i in range(1, iterations + 1):
            targets.append(Target(task_id, i))
    return targets


def _snapshot_launch_config(
    suite_dir: Path,
    experiment_source: str | None,
    profile_source: str | Path | None,
) -> None:
    """Copy the experiment + profile into the run root for reproducibility.

    Writes ``EXPERIMENT.yaml`` and ``PROFILE.yaml`` next to the staged
    ``PROTOCOL.md`` so a run carries its own launch config and a later edit to a
    tracked profile cannot change what a past run used. The run root is the
    suite_dir itself (flat layout) or its parent (derived ``shared/`` layout).
    """
    run_root = suite_dir.parent if suite_dir.name == "shared" else suite_dir
    run_root.mkdir(parents=True, exist_ok=True)
    if experiment_source and Path(experiment_source).is_file():
        shutil.copyfile(experiment_source, run_root / "EXPERIMENT.yaml")
    if profile_source and Path(profile_source).is_file():
        shutil.copyfile(profile_source, run_root / "PROFILE.yaml")


def _resolve_profile(
    explicit_path: str | None,
    experiment_name: str | None,
    profiles_dir: str | Path | None,
) -> Path:
    """Resolve profile from explicit path, experiment 'profile:' name, or default."""
    if explicit_path:
        return resolve_profile_path(explicit_path, profiles_dir)
    if experiment_name:
        return resolve_profile_path(experiment_name, profiles_dir)
    default = find_default_profile(profiles_dir)
    if default:
        return default
    raise FileNotFoundError(
        "No profile specified and no default found in profiles/. "
        "Set 'profile:' in the experiment file."
    )


def _resolve_dataset_path(
    task_id: str, profile: Profile, template_path: Path
) -> str:
    """Resolve dataset path from profile's dataset_path_map."""
    from ..core.task import _read_yaml

    raw = _read_yaml(template_path)
    dataset_id = raw["task"]["dataset"].get("dataset_id", "")

    if dataset_id in profile.dataset_path_map:
        return profile.dataset_path_map[dataset_id]

    # Fallback: check if there's a single entry in the map
    if len(profile.dataset_path_map) == 1:
        return next(iter(profile.dataset_path_map.values()))

    raise ValueError(
        f"Cannot resolve dataset path for task {task_id!r} (dataset_id={dataset_id!r}). "
        f"Available in profile: {list(profile.dataset_path_map.keys())}"
    )


def _resolve_model_path(
    task_id: str, profile: Profile, template_path: Path
) -> str:
    """Resolve model path from profile's model_path_map."""
    from ..core.task import _read_yaml

    raw = _read_yaml(template_path)
    model_key = raw["task"].get("model_key", "")

    if model_key in profile.model_path_map:
        return profile.model_path_map[model_key]

    # Fallback: check if there's a single entry
    if len(profile.model_path_map) == 1:
        return next(iter(profile.model_path_map.values()))

    raise ValueError(
        f"Cannot resolve model path for task {task_id!r} (model_key={model_key!r}). "
        f"Available in profile: {list(profile.model_path_map.keys())}"
    )
