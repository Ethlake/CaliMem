from __future__ import annotations

from copy import deepcopy
import json
import os
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.domain import get_domain
from ..core.paths import output_root
from ..core.task import load_task_spec
from ..core.uv_runtime import resolve_uv_command

# Fixed seed pool for the multi-seed-per-iteration path. First entry is the HF
# default (42) so a 1-seed run and the first seed of an N-seed run share that draw.
# Deterministic and recorded for reproducibility; extend if a run needs N > 8.
_FINETUNE_SEED_POOL = [42, 123, 7, 2024, 31337, 1, 99, 256]


def _finetune_seed_list(n: int) -> list[int | None]:
    """Seeds for an N-seed iteration. n<=1 -> [None] (no override, legacy path)."""
    if n <= 1:
        return [None]
    if n > len(_FINETUNE_SEED_POOL):
        raise ValueError(
            f"finetune_seeds={n} exceeds the supported maximum {len(_FINETUNE_SEED_POOL)}."
        )
    return list(_FINETUNE_SEED_POOL[:n])


def _median(values: list[float]) -> float:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return 0.0
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


class Session:
    def __init__(
        self,
        task_path: str | Path,
        *,
        run_dir: str | Path | None = None,
        default_submission_path: str | Path | None = None,
    ) -> None:
        self.task_path = str(Path(task_path).expanduser().resolve())
        self.task = load_task_spec(self.task_path)
        self._domain = get_domain(self.task.domain)
        if run_dir:
            self.run_dir = Path(run_dir).expanduser().resolve()
        else:
            from datetime import UTC, datetime
            base = output_root()
            stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%S_%f")
            self.run_dir = base / stamp
        # The agent's run_dir is the read-only suite mount and is created at init;
        # only create it when missing (compute side / tests).
        if not self.run_dir.exists():
            self.run_dir.mkdir(parents=True, exist_ok=True)
        self.archive_submission_path = self.run_dir / self.task.default_submission_dir
        if default_submission_path is not None:
            self.default_submission_path = Path(default_submission_path).expanduser().resolve()
        else:
            self.default_submission_path = self.archive_submission_path
        self.last_submission_path: str | None = None
        self.finetune_model_path: str | None = None
        # Multi-seed-per-iteration (finetune_seeds > 1). finetune_models is the list
        # of {seed, model_path, status} produced by the finetune stage and read back
        # by the eval stage (via status.json); empty/None otherwise.
        self.finetune_seeds: int = 1
        self.finetune_models: list[dict[str, Any]] | None = None
        self._finetune_submission_path: str | None = None
        self._finetune_result: dict[str, Any] | None = None
        self.iteration: int = 1
        self.target_kind: str = "iteration"
        self._eval_data_dir: str | None = None
        self._strategy_started_at_epoch = time.time()

    def summarize_task(self) -> dict[str, Any]:
        summary = self.task.to_summary(self.default_submission_path)
        # Report the agent-facing dataset path (e.g. /data/raw on the cluster) instead
        # of the real scratch path, matching the `next` JSON and the actual mount.
        ds_override = os.environ.get("BENCH_AGENT_DATASET_PATH")
        if ds_override:
            for d in summary.get("candidate_datasets", []):
                d["local_path"] = ds_override
        if self.target_kind == "preinit_eval":
            summary["iteration"] = 0
            summary["stage"] = "eval_base"
            summary["target_kind"] = self.target_kind
            summary["model_path"] = self.task.model_name_or_path
            return summary
        if self.iteration > 1:
            summary["iteration"] = self.iteration
        return summary

    def get_time_budget(self) -> dict[str, Any]:
        elapsed_seconds = max(0.0, time.time() - self._strategy_started_at_epoch)
        strategy_timeout_seconds = self.task.strategy_timeout_seconds
        if strategy_timeout_seconds is None:
            return {
                "strategy_timeout_seconds": None,
                "elapsed_seconds": elapsed_seconds,
                "remaining_seconds": None,
                "expired": False,
            }
        remaining_seconds = max(0.0, strategy_timeout_seconds - elapsed_seconds)
        return {
            "strategy_timeout_seconds": strategy_timeout_seconds,
            "elapsed_seconds": elapsed_seconds,
            "remaining_seconds": remaining_seconds,
            "expired": elapsed_seconds >= strategy_timeout_seconds,
        }

    def _strategy_timeout_result(self) -> dict[str, Any] | None:
        budget = self.get_time_budget()
        if not budget["expired"]:
            return None
        limit = budget["strategy_timeout_seconds"]
        elapsed = budget["elapsed_seconds"]
        return {
            "status": "failed",
            "error": (
                "Data strategy time limit exceeded before successful submission: "
                f"elapsed={elapsed:.1f}s limit={limit}s."
            ),
            **budget,
        }

    def dispatch(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        handler = getattr(self, f"_tool_{tool_name}", None)
        if handler is None:
            raise KeyError(f"Unknown tool: {tool_name}")

        return handler(**args)

    def _resolve_workspace_path(self, path: str) -> str:
        """Translate an agent ``/workspace`` path to its host bind source.

        The agent sees a curated submission at ``/workspace/output/curated``, but
        the harness (and the compute-node srun stage) operate on host paths. The
        run_dir is ``<run_root>/shared/iter_NNN`` and the live workspace is
        ``<run_root>/_agent/workspace`` (two levels up). No-op for paths not under
        ``/workspace`` or when the host workspace does not exist (tests).
        """
        prefix = "/workspace"
        if path == prefix or path.startswith(prefix + "/"):
            workspace_host = self.run_dir.parent.parent / "_agent" / "workspace"
            if workspace_host.is_dir():
                return str(workspace_host) + path[len(prefix):]
        return path

    def _tool_audit_contamination(self, submission_path: str) -> dict[str, Any]:
        submission_path = self._resolve_workspace_path(submission_path)
        eval_dir = self._eval_data_dir
        if not eval_dir:
            return {"status": "skipped", "error": "eval_data_dir not configured"}
        try:
            return self._domain.audit_contamination(
                submission_path,
                eval_dir,
                self.task.target_evals,
            )
        except Exception as exc:
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    def _tool_submit_curated_dataset(self, submission_path: str) -> dict[str, Any]:
        if self.target_kind == "preinit_eval":
            return {
                "status": "failed",
                "error": "The pre-init eval target is eval-only; it does not accept curated dataset submissions.",
            }
        timeout_result = self._strategy_timeout_result()
        if timeout_result is not None:
            return timeout_result

        submission_path = self._resolve_workspace_path(submission_path)
        result = self._domain.validate_submission(
            submission_path,
            target_rows=self.task.target_rows,
        )
        if result.get("status") == "submitted":
            # The curated dataset stays in place under the agent's /workspace
            # (host: <suite>/_agent/workspace/output/curated). The finetune stage
            # reads it live; the per-iteration workspace snapshot preserves it.
            # No archive copy into the run dir.
            resolved = str(Path(result.get("submission_path", submission_path)).expanduser().resolve())
            self.last_submission_path = resolved
            # A new successful submission invalidates any previous finetune result.
            self.finetune_model_path = None
            self._finetune_submission_path = None
            self._finetune_result = None
            result["submission_path"] = resolved
        return result

    def _tool_submit_finetune(self) -> dict[str, Any]:
        if self.target_kind == "preinit_eval":
            return {
                "status": "failed",
                "error": "The pre-init eval target is eval-only; it cannot be fine-tuned.",
            }
        if self.last_submission_path is None:
            return {"status": "failed", "error": "No successful submission. Call submit_curated_dataset first."}
        if self.task.training_config is None:
            return {"status": "failed", "error": "No training_config in task spec."}
        if self._finetune_submission_path == self.last_submission_path and self._finetune_result is not None:
            cached_result = deepcopy(self._finetune_result)
            if cached_result.get("status") == "completed":
                self.finetune_model_path = cached_result.get("model_path")
                self.finetune_models = cached_result.get("finetune_models")
                return cached_result
            self._finetune_submission_path = None
            self._finetune_result = None

        # Multi-seed-per-iteration: run N finetunes under distinct training seeds
        # so the eval stage can build a noise-robust per-question consensus. N == 1
        # falls through to the single-finetune path below (byte-identical to legacy).
        if self.finetune_seeds and self.finetune_seeds > 1:
            result = self._submit_finetune_multiseed()
            self._finetune_submission_path = self.last_submission_path
            self._finetune_result = deepcopy(result)
            return result

        tc = self.task.training_config
        job_id = f"ft-{uuid.uuid4().hex[:8]}"
        output_dir = self.run_dir / "finetune" / job_id
        output_dir.mkdir(parents=True, exist_ok=True)

        from ..core.model_registry import get_model

        model_config = get_model(self.task.model_key)
        if model_config.finetuning_method is None:
            result = {
                "status": "failed",
                "job_id": job_id,
                "model_path": str(output_dir),
                "metrics": {},
                "error": f"model_key {self.task.model_key!r} has no finetuning_method",
            }
        else:
            result = self._run_curation_train(tc, job_id, output_dir, model_config.finetuning_method)

        if result.get("status") == "completed":
            self.finetune_model_path = result.get("model_path")
        self._finetune_submission_path = self.last_submission_path
        self._finetune_result = deepcopy(result)
        return result

    def _submit_finetune_multiseed(self) -> dict[str, Any]:
        """Run one finetune per training seed -> finetune/seed_<s>/ (N>1 path).

        Returns an aggregate result carrying ``finetune_models`` (the per-seed
        list, persisted to status.json for the eval-stage handoff). Completed iff
        at least one seed finetune succeeds; ``model_path`` points at the first
        successful seed for backward-compatible single-path consumers.
        """
        from ..core.model_registry import get_model

        tc = self.task.training_config
        model_config = get_model(self.task.model_key)
        seeds = _finetune_seed_list(self.finetune_seeds)
        base = uuid.uuid4().hex[:8]

        if model_config.finetuning_method is None:
            return {
                "status": "failed",
                "job_id": f"ft-{base}",
                "model_path": None,
                "metrics": {},
                "finetune_models": None,
                "error": f"model_key {self.task.model_key!r} has no finetuning_method",
            }

        models: list[dict[str, Any]] = []
        for seed in seeds:
            tag = str(seed)
            job_id = f"ft-s{tag}-{base}"
            output_dir = self.run_dir / "finetune" / f"seed_{tag}"
            output_dir.mkdir(parents=True, exist_ok=True)
            r = self._run_curation_train(
                tc, job_id, output_dir, model_config.finetuning_method, seed=seed
            )
            models.append({
                "seed": seed,
                "job_id": job_id,
                "model_path": r.get("model_path") if r.get("status") == "completed" else None,
                "status": r.get("status"),
                "metrics": r.get("metrics", {}),
                "error": r.get("error"),
            })

        ok = [m for m in models if m["status"] == "completed"]
        if not ok:
            self.finetune_models = models
            return {
                "status": "failed",
                "job_id": models[0]["job_id"],
                "model_path": None,
                "metrics": {},
                "finetune_models": models,
                "error": f"All {len(seeds)} seed finetunes failed (seeds {seeds}).",
            }
        self.finetune_model_path = ok[0]["model_path"]
        self.finetune_models = models
        return {
            "status": "completed",
            "job_id": ok[0]["job_id"],
            "model_path": ok[0]["model_path"],
            "metrics": ok[0]["metrics"],
            "finetune_models": models,
            "error": None,
        }

    def _run_curation_train(
        self, tc: "TrainingConfig", job_id: str, output_dir: Path,
        method: str, *, seed: int | None = None,
    ) -> dict[str, Any]:
        config: dict[str, Any] = {
            "method": method,
            "data_path": self.last_submission_path,
            "output_dir": str(output_dir),
            "model_name_or_path": self.task.model_name_or_path,
        }
        if tc.max_steps is not None:
            config["max_steps"] = tc.max_steps
        if tc.save_steps is not None:
            config["save_steps"] = tc.save_steps
        if tc.logging_steps is not None:
            config["logging_steps"] = tc.logging_steps
        if tc.num_processes is not None:
            config["num_processes"] = tc.num_processes
        if tc.warmup_ratio is not None:
            config["warmup_ratio"] = tc.warmup_ratio
        # Explicit per-call seed (multi-seed harness path) takes precedence over a
        # fixed task-level seed; None means "no override" (HF default seed=42).
        effective_seed = seed if seed is not None else tc.seed
        if effective_seed is not None:
            config["seed"] = int(effective_seed)
        # Free-form recipe overrides for config-json-driven per-setup trainers
        # (e.g. learning_rate, num_train_epochs, max_seq_len, use_lora).
        if getattr(tc, "extra", None):
            config["extra"] = dict(tc.extra)

        config_path = output_dir / "benchmark_train_config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

        train_project = Path(__file__).resolve().parents[3] / "vendor" / "curation-train"
        try:
            uv_cmd = resolve_uv_command()
        except RuntimeError as exc:
            return {
                "status": "failed",
                "job_id": job_id,
                "model_path": str(output_dir),
                "metrics": {},
                "error": str(exc),
            }

        cmd = [*uv_cmd, "run", "--no-sync", "--project", str(train_project), "curation-train", str(config_path)]

        stdout_path = output_dir / "train_stdout.txt"
        stderr_path = output_dir / "train_stderr.txt"

        train_env = os.environ.copy()
        train_venv_override = train_env.get("BENCHMARK_TRAIN_VENV")
        if train_venv_override:
            train_venv = Path(train_venv_override).expanduser()
            if not train_venv.exists():
                return {
                    "status": "failed",
                    "job_id": job_id,
                    "model_path": str(output_dir),
                    "metrics": {},
                    "error": f"BENCHMARK_TRAIN_VENV does not exist: {train_venv}",
                }
            train_env["UV_PROJECT_ENVIRONMENT"] = str(train_venv)
        train_gpus_override = train_env.get("BENCHMARK_TRAIN_GPUS")
        if train_gpus_override:
            train_env["CUDA_VISIBLE_DEVICES"] = train_gpus_override

        try:
            with open(stdout_path, "w", encoding="utf-8") as out_f, \
                 open(stderr_path, "w", encoding="utf-8") as err_f:
                proc = subprocess.run(
                    cmd,
                    stdout=out_f,
                    stderr=err_f,
                    text=True,
                    timeout=tc.timeout_seconds,
                    env=train_env,
                )
        except FileNotFoundError as exc:
            return {
                "status": "failed",
                "job_id": job_id,
                "model_path": str(output_dir),
                "metrics": {},
                "error": f"Training launcher not found: {exc.filename}",
            }
        except subprocess.TimeoutExpired:
            return {
                "status": "failed",
                "job_id": job_id,
                "model_path": str(output_dir),
                "metrics": {},
                "error": f"Training timed out after {tc.timeout_seconds}s",
            }

        metrics: dict[str, Any] = {}
        stdout_text = stdout_path.read_text(encoding="utf-8").strip()
        if not stdout_text and getattr(proc, "stdout", None):
            # Support test doubles that return captured stdout instead of writing
            # to the redirected log file.
            stdout_text = str(proc.stdout).strip()
        if stdout_text:
            last_line = stdout_text.splitlines()[-1]
            try:
                metrics = json.loads(last_line)
            except json.JSONDecodeError:
                pass

        if proc.returncode != 0:
            return {
                "status": "failed",
                "job_id": job_id,
                "model_path": str(output_dir),
                "metrics": metrics,
                "error": f"Training exited with code {proc.returncode}",
            }

        training_status = str(metrics.get("status", "")).lower()
        if training_status == "failed":
            return {
                "status": "failed",
                "job_id": job_id,
                "model_path": str(output_dir),
                "metrics": metrics,
                "error": str(metrics.get("error") or "Training reported failure."),
            }

        self.finetune_model_path = str(output_dir)
        return {
            "status": "completed",
            "job_id": job_id,
            "model_path": str(output_dir),
            "metrics": metrics,
            "error": None,
        }

    def _tool_submit_eval(self) -> dict[str, Any]:
        if self.target_kind == "preinit_eval":
            model_path = self.task.model_name_or_path
        else:
            # Multi-seed iteration: eval every seed model, build a consensus.
            if self.finetune_seeds and self.finetune_seeds > 1:
                return self._submit_eval_multiseed()
            model_path = self.finetune_model_path

        if model_path is None:
            return {"status": "failed", "error": "No fine-tuned model. Call submit_finetune first."}
        if self.task.eval_config is None:
            return {"status": "failed", "error": "No eval_config in task spec."}

        eval_dir = self.run_dir / "eval"
        return self._domain.run_evaluation(
            model_path,
            self.task.model_key,
            self.task.eval_config,
            eval_dir,
            eval_data_dir=self._eval_data_dir,
        )

    def _submit_eval_multiseed(self) -> dict[str, Any]:
        """Eval each finetune seed -> eval/seed_<s>/, then a per-question consensus.

        The headline ``accuracy`` is the consensus accuracy (fraction of questions
        a strict majority of seeds answer correctly) when the consensus computation
        succeeds, else the median of the per-seed accuracies. ``per_seed_accuracy``
        is always reported, and ``eval/consensus.json`` holds the per-question
        breakdown the autodiff diffs between iterations.
        """
        if self.task.eval_config is None:
            return {"status": "failed", "error": "No eval_config in task spec."}

        models = [
            m for m in (self.finetune_models or [])
            if m.get("status") == "completed" and m.get("model_path")
        ]
        if not models and self.finetune_model_path:
            models = [{"seed": "default", "model_path": self.finetune_model_path}]
        if not models:
            return {"status": "failed", "error": "No fine-tuned model(s). Call submit_finetune first."}

        eval_root = self.run_dir / "eval"
        per_seed: list[dict[str, Any]] = []
        for m in models:
            tag = str(m.get("seed"))
            out_dir = eval_root / f"seed_{tag}"
            r = self._domain.run_evaluation(
                m["model_path"],
                self.task.model_key,
                self.task.eval_config,
                out_dir,
                eval_data_dir=self._eval_data_dir,
            )
            per_seed.append({
                "seed": m.get("seed"),
                "status": r.get("status"),
                "accuracy": r.get("accuracy"),
                "results": r.get("results"),
                "normalized": r.get("normalized"),
                "results_dir": r.get("results_dir"),
                "error": r.get("error"),
            })

        ok = [p for p in per_seed if p["status"] == "completed"]
        if not ok:
            return {
                "status": "failed",
                "results_dir": str(eval_root),
                "per_seed": per_seed,
                "error": f"All {len(per_seed)} per-seed evals failed.",
            }

        per_seed_accuracy = [p["accuracy"] for p in ok]
        consensus = self._compute_consensus(eval_root, ok)

        if consensus and consensus.get("benchmarks"):
            normalized = {b: v["consensus_accuracy"] for b, v in consensus["benchmarks"].items()}
            results = {b: round(v["consensus_accuracy"] * 100.0, 4) for b, v in consensus["benchmarks"].items()}
            accuracy = sum(normalized.values()) / len(normalized) if normalized else 0.0
        else:
            # Fallback: representative (median-accuracy) seed's per-bench scores.
            rep = sorted(ok, key=lambda p: p["accuracy"])[len(ok) // 2]
            results = rep["results"] or {}
            normalized = rep["normalized"] or {}
            accuracy = _median(per_seed_accuracy)

        return {
            "status": "completed",
            "results_dir": str(eval_root),
            "results": results,
            "normalized": normalized,
            "accuracy": accuracy,
            "per_seed_accuracy": per_seed_accuracy,
            "per_seed": per_seed,
            "consensus": consensus,
            "error": None,
        }

    def _compute_consensus(
        self, eval_root: Path, ok_seeds: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Best-effort per-question consensus via the eval-venv helper script.

        Reads each seed's prediction xlsx (needs openpyxl, eval venv only) and
        writes ``eval/consensus.json``. Returns the parsed summary, or None on any
        failure (missing venv / xlsx / non-exact-match bench) so the caller can
        fall back to the median of per-seed accuracies without crashing the run.
        """
        eval_venv = os.environ.get("BENCHMARK_EVAL_VENV")
        if not eval_venv:
            return None
        py = Path(eval_venv).expanduser() / "bin" / "python"
        if not py.exists():
            return None
        helper = Path(__file__).resolve().parents[3] / "scripts" / "eval" / "consensus_predictions.py"
        if not helper.exists():
            return None
        benchmarks = self.task.eval_config.benchmarks or []
        if not benchmarks:
            return None

        out_path = eval_root / "consensus.json"
        cmd = [str(py), str(helper), "--benchmarks", *benchmarks, "--out", str(out_path)]
        for p in ok_seeds:
            cmd += ["--seed-dir", f"{p['seed']}:{p['results_dir']}"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0:
            return None
        try:
            summary = json.loads(proc.stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            return None
        return {"benchmarks": summary, "consensus_path": str(out_path)}
