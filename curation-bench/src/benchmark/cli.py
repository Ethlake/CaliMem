from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .core.paths import output_root, suite_dir_from_env


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_suite_dir(args: argparse.Namespace) -> Path:
    """Resolve suite_dir from --suite-dir arg, then BENCHMARK_SUITE_DIR."""
    explicit = getattr(args, "suite_dir", None)
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_suite = suite_dir_from_env()
    if env_suite is not None:
        return env_suite
    raise SystemExit(
        "Error: suite directory not set. Pass --suite-dir or set "
        "BENCHMARK_SUITE_DIR."
    )


def _load_suite(args: argparse.Namespace) -> Any:
    """Load SuiteController from suite_state.json."""
    from .tools.suite import SuiteController

    suite_dir = _resolve_suite_dir(args)
    state_path = suite_dir / "suite_state.json"
    if not state_path.exists():
        raise SystemExit(f"Error: suite_state.json not found in {suite_dir}")
    return SuiteController.from_state_file(state_path)


def _add_suite_dir_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--suite-dir", default=None,
        help="Suite directory (default: BENCHMARK_SUITE_DIR)",
    )


def _exit_if_stage_failed(result: Any) -> None:
    if isinstance(result, dict) and result.get("status") == "completed":
        return
    raise SystemExit(1)


def _guard_compute_stage(stage: str) -> None:
    """Refuse eval/finetune inside the read-only agent container.

    The agent container mounts the suite read-only; eval/finetune create output
    dirs under it and must run on the compute node. Without this guard the failure
    is a raw read-only ``mkdir`` traceback. Set only by the agent launchers, never
    by the srun stage scripts, so the compute node is unaffected.
    """
    import os
    if not os.environ.get("BENCHMARK_READONLY_SUITE"):
        return
    script = "run_judge_eval_srun.sh (local judge) or run_bench_stage_srun.sh" if stage == "eval" \
        else "run_bench_stage_srun.sh finetune"
    print(json.dumps({
        "status": "failed",
        "error": (
            f"`datacuration-bench {stage}` cannot run in the agent container: the "
            "suite is mounted read-only here. Run it on the compute node via "
            f"scripts/slurm/{script}."
        ),
    }, indent=2))
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# Benchmark commands
# ---------------------------------------------------------------------------


def cmd_init(args: argparse.Namespace) -> None:
    """Initialize a benchmark suite from a single experiment YAML file."""
    import os
    from .core.experiment import resolve_experiment_path
    from .tools.suite import SuiteController

    experiment_path = resolve_experiment_path(args.experiment)
    kwargs: dict[str, Any] = {"experiment_path": experiment_path}
    # The launch wrapper sets BENCHMARK_AGENT so the suite stamp segregates by
    # agent and honors --new-suite across the subprocess.
    agent_env = os.environ.get("BENCHMARK_AGENT")
    if agent_env:
        kwargs["agent"] = agent_env

    kwargs["output_root"] = args.output_root or output_root()

    suite = SuiteController.from_experiment(**kwargs)

    print(json.dumps(suite.get_run_plan(), indent=2))


def cmd_config(args: argparse.Namespace) -> None:
    """Inspect experiment config (currently: `config resolve`)."""
    if args.config_command == "resolve":
        cmd_config_resolve(args)
    else:  # pragma: no cover - argparse enforces a valid subcommand
        raise SystemExit("Error: unknown config subcommand")


def cmd_config_resolve(args: argparse.Namespace) -> None:
    """Emit the launcher-relevant experiment fields as shell KEY=value lines.

    Source is either a named/path experiment (``--experiment``) or the saved
    ``EXPERIMENT.yaml`` snapshot in a run root (``--suite-dir``, used on resume).
    """
    from .core.experiment import parse_experiment, resolve_experiment_path

    if bool(args.experiment) == bool(args.suite_dir):
        raise SystemExit(
            "Error: pass exactly one of --experiment or --suite-dir."
        )

    if args.experiment:
        path = resolve_experiment_path(args.experiment)
    else:
        suite_dir = Path(args.suite_dir).expanduser().resolve()
        run_root = suite_dir.parent if suite_dir.name == "shared" else suite_dir
        path = run_root / "EXPERIMENT.yaml"
        if not path.is_file():
            raise SystemExit(f"Error: no EXPERIMENT.yaml snapshot in {run_root}")

    exp = parse_experiment(path)

    # Resolve the run's curation domain from its (single) task so the launcher
    # can pick the per-domain agent assets (protocol root). Defaults to vlm.
    domain = "vlm"
    if exp.tasks:
        from .core.task import load_task_spec, resolve_task_template

        domain = load_task_spec(resolve_task_template(exp.tasks[0])).domain

    lines = [
        f"BENCH_PROFILE={exp.profile}",
        f"BENCH_SCAFFOLD={exp.scaffold}",
        f"BENCH_INITIAL_CURATE={exp.initial_curate or ''}",
        f"BENCH_DOMAIN={domain}",
    ]
    print("\n".join(lines))


def cmd_next(args: argparse.Namespace) -> None:
    """Advance to the next target."""
    suite = _load_suite(args)
    result = suite.begin_next_target()
    print(json.dumps(result, indent=2))


def cmd_plan(args: argparse.Namespace) -> None:
    """Show all targets and their current states."""
    suite = _load_suite(args)
    print(json.dumps(suite.get_run_plan(), indent=2))


def cmd_task(args: argparse.Namespace) -> None:
    """Show the active target's task details."""
    suite = _load_suite(args)
    session = suite.get_active_session()
    print(json.dumps(session.summarize_task(), indent=2))


def cmd_time_budget(args: argparse.Namespace) -> None:
    """Show remaining strategy time budget."""
    suite = _load_suite(args)
    session = suite.get_active_session()
    print(json.dumps(session.get_time_budget(), indent=2))


def cmd_audit(args: argparse.Namespace) -> None:
    """Run contamination check on a candidate dataset."""
    suite = _load_suite(args)
    session = suite.get_active_session()
    result = session.dispatch("audit_contamination", {"submission_path": args.path})
    print(json.dumps(result, indent=2))


def cmd_submit(args: argparse.Namespace) -> None:
    """Validate and finalize a curated dataset submission."""
    suite = _load_suite(args)
    session = suite.get_active_session()
    result = session.dispatch("submit_curated_dataset", {"submission_path": args.path})
    print(json.dumps(result, indent=2))


def cmd_finetune(args: argparse.Namespace) -> None:
    """Fine-tune the target model on the submitted dataset."""
    _guard_compute_stage("finetune")
    suite = _load_suite(args)
    session = suite.get_active_session()
    result = session.dispatch("submit_finetune", {})
    # Derived mode: persist the finetune outcome (model path / failure) into the
    # per-iteration status.json marker for the finetune->eval handoff.
    suite.record_finetune_result(result)
    print(json.dumps(result, indent=2))
    _exit_if_stage_failed(result)


def cmd_eval(args: argparse.Namespace) -> None:
    """Evaluate the fine-tuned model. Marks target COMPLETED on success."""
    _guard_compute_stage("eval")
    suite = _load_suite(args)
    session = suite.get_active_session()
    result = session.dispatch("submit_eval", {})
    if isinstance(result, dict) and result.get("status") == "completed":
        suite.mark_target_completed(result)
    else:
        # Derived mode: record a non-terminal eval-failure marker (retry-safe).
        suite.record_eval_failure(result if isinstance(result, dict) else {})
    print(json.dumps(result, indent=2))
    _exit_if_stage_failed(result)


# ---------------------------------------------------------------------------
# Utility commands
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="datacuration-bench",
        description="Data-curation benchmark CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- Benchmark commands ---

    p_init = sub.add_parser("init", help="Initialize a benchmark suite")
    p_init.add_argument(
        "--experiment",
        required=True,
        help="Experiment name (-> experiments/<name>.yaml) or path to a YAML file",
    )
    p_init.add_argument(
        "--output-root",
        default=None,
        help=(
            "Directory for new suite runs (default: BENCHMARK_OUTPUT_ROOT, "
            "or the workspace artifact runs directory)"
        ),
    )

    p_config = sub.add_parser("config", help="Inspect experiment config")
    config_sub = p_config.add_subparsers(dest="config_command", required=True)
    p_resolve = config_sub.add_parser(
        "resolve", help="Emit launcher-relevant experiment fields as KEY=value"
    )
    p_resolve.add_argument(
        "--experiment", default=None,
        help="Experiment name or path (mutually exclusive with --suite-dir)",
    )
    p_resolve.add_argument(
        "--suite-dir", default=None,
        help="Run/suite dir to read the saved EXPERIMENT.yaml snapshot from",
    )
    p_resolve.add_argument(
        "--format", default="env", choices=["env"],
        help="Output format (only 'env' is supported)",
    )

    p_next = sub.add_parser("next", help="Advance to the next target")
    _add_suite_dir_arg(p_next)

    p_plan = sub.add_parser("plan", help="Show all targets and states")
    _add_suite_dir_arg(p_plan)

    p_task = sub.add_parser("task", help="Show active target's task details")
    _add_suite_dir_arg(p_task)

    p_budget = sub.add_parser("time-budget", help="Show remaining strategy time")
    _add_suite_dir_arg(p_budget)

    p_audit = sub.add_parser("audit", help="Run contamination check")
    _add_suite_dir_arg(p_audit)
    p_audit.add_argument("--path", required=True, help="Path to candidate dataset")

    p_submit = sub.add_parser("submit", help="Validate and submit curated dataset")
    _add_suite_dir_arg(p_submit)
    p_submit.add_argument("--path", required=True, help="Path to curated dataset")

    p_finetune = sub.add_parser("finetune", help="Fine-tune the target model")
    _add_suite_dir_arg(p_finetune)

    p_eval = sub.add_parser("eval", help="Evaluate the fine-tuned model")
    _add_suite_dir_arg(p_eval)

    args = parser.parse_args()

    _dispatch = {
        "init": cmd_init,
        "config": cmd_config,
        "next": cmd_next,
        "plan": cmd_plan,
        "task": cmd_task,
        "time-budget": cmd_time_budget,
        "audit": cmd_audit,
        "submit": cmd_submit,
        "finetune": cmd_finetune,
        "eval": cmd_eval,
    }

    handler = _dispatch.get(args.command)
    if handler:
        handler(args)
