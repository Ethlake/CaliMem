"""SWE-domain evaluation backend: an agentic SWE-bench-Verified resolve-rate over
a finetuned checkpoint.

Unlike the text/code backends (a single ``python -m eval.<bench>`` subprocess that
writes ``metrics.json``), the SWE eval is a **3-stage host-side pipeline**:

  1. **Serve** the finetuned checkpoint with vLLM (OpenAI-compatible, loopback).
  2. **Rollout:** run **mini-SWE-agent** (`mini-extra swebench`, singularity
     environment) over a subset of SWE-bench Verified instances, pointed at the
     local server → a `preds.json` (`{instance_id: {model_patch, ...}}`).
  3. **Grade:** run the **SWE-bench Apptainer harness**
     (`swebench.harness.run_evaluation --backend apptainer`) over `preds.json` →
     a report whose `resolved_instances` we turn into a resolve-rate.

The harness and the mini-SWE-agent both issue ``apptainer exec`` themselves, so
this backend must run on the **bare host** (compute node), NOT nested inside the
curation SIF. It is launched by the dedicated stage ``run_swe_eval_srun.sh``
(host-side `datacuration-bench eval` via the curation-bench-host venv). The three
tools live in their own conda envs; their absolute binaries are taken from env
vars (set by the stage), so this module never `source`-activates a conda env.

Keeps the domain contract ``{status, results, normalized, accuracy, error}`` and
writes ``output_dir/results/SWEBenchVerified/metrics.json`` so the suite/session
loop is unchanged.

Backend. Grading runs under apptainer (the Slurm cluster) or docker (a host with
a reachable daemon); ``SWE_HARNESS_BACKEND`` picks which, default ``apptainer``.
It must agree with ``SWE_AGENT_ENV_CLASS`` — the rollout and the grading pull the
SAME per-instance images, so mixing singularity rollout with docker grading
provisions each image twice.

Tooling env vars (with defaults for the standard cluster layout):
  SWE_HARNESS_BACKEND     apptainer | docker  (apptainer)
  SWE_VLLM_BIN            vLLM CLI            (condaenvs/env-vllm/bin/vllm)
  SWE_HARNESS_PYTHON      harness interpreter (condaenvs/swebench/bin/python)
  SWE_HARNESS_REPO        SWE-bench checkout  (/scratch/.../SWE-bench)
  SWE_AGENT_BIN           mini-extra CLI      (condaenvs/sweagent/bin/mini-extra)
  SWE_AGENT_CONFIG        optional mini-swe-agent benchmark config yaml (override)
  SWE_AGENT_STEP_LIMIT    cap rollout steps so the context window is not overflowed
  SWE_SIF_DIR / SWE_APPTAINER_BUILD_DIR / SWE_OVERLAY_DIR   harness apptainer dirs
  SWE_OVERLAY_SIZE_MB     overlay size (default 40000)
  SWE_VLLM_PORT           loopback serve port (default derived from SLURM_JOB_ID)
  SWE_VLLM_GPU_MEM        vLLM gpu mem util   (default 0.85)
  SWE_VLLM_MAX_LEN        vLLM max-model-len  (default 32768)
  SWE_SKIP_SERVE=1        assume a server is already up on SWE_VLLM_PORT (probe)

Eval-data layout (under the profile's ``eval_data_dir``):
  swebench_verified.json          harness-format Verified instances (dataset_name)
  verified_mini_instances.txt     default Tier-A instance-id subset (one per line)

Subset selection (precedence): ``eval_config.eval_options["instance_ids"]`` (an
explicit list) > the file named by ``eval_options["instances_file"]`` under
``eval_data_dir`` > ``verified_mini_instances.txt``. ``eval_options["n_instances"]``
caps the count (a leading slice) for smoke runs.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SERVED_NAME = "swe-candidate"  # vLLM --served-model-name AND the preds model id
# Scratch root holding the SWE harness tooling (conda envs, SIFs, checkouts).
# Defaults to the repo's grandparent (the cluster layout); override SCRATCH_ROOT
# or the individual SWE_* env vars below for a different cluster.
_SCRATCH_ROOT = os.environ.get("SCRATCH_ROOT") or str(Path(__file__).resolve().parents[5])

# Per-benchmark spec (one benchmark for now): the metric path in the resolve
# report and the [0,1] divisor. Mirrors code_evaluation's `_SPEC` shape so the
# unknown-benchmark guard and normalization read the same way.
_SPEC: dict[str, dict[str, Any]] = {
    "SWEBenchVerified": {"metric": ["resolve_rate"], "scale": 1.0},
}


def _tool(env_var: str, default: str) -> str:
    return os.environ.get(env_var) or default


def _backend() -> str:
    """Which container runtime grades the patches.

    ``apptainer`` (default) is the Slurm-cluster path: a SWE-bench fork whose
    ``--backend apptainer`` builds per-instance SIFs. ``docker`` is upstream
    swebench's stock backend, for hosts with a reachable docker daemon. Set
    ``SWE_HARNESS_BACKEND`` in the profile's ``env:``; it must agree with
    ``SWE_AGENT_ENV_CLASS`` (singularity vs docker) since the rollout and the
    grading pull the SAME per-instance images.
    """
    return (os.environ.get("SWE_HARNESS_BACKEND") or "apptainer").strip().lower()


def _serve_port() -> int:
    explicit = os.environ.get("SWE_VLLM_PORT")
    if explicit:
        return int(explicit)
    job = int(os.environ.get("SLURM_JOB_ID", "0") or "0")
    return 20000 + (job % 20000)


def _select_instances(eval_data_dir: Path, options: dict[str, Any]) -> list[str]:
    explicit = options.get("instance_ids")
    if explicit:
        ids = [str(x).strip() for x in explicit if str(x).strip()]
    else:
        fname = options.get("instances_file") or "verified_mini_instances.txt"
        path = eval_data_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"instance subset file not found: {path}")
        ids = [
            ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
    n_inst = options.get("n_instances")
    if n_inst:
        ids = ids[: int(n_inst)]
    if not ids:
        raise ValueError("no SWE-bench instances selected for evaluation")
    return ids


def _wait_for_server(base_url: str, proc: subprocess.Popen, log_path: Path, timeout_s: int) -> None:
    deadline = time.time() + timeout_s
    url = f"{base_url}/models"
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"vLLM server exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:  # noqa: S310 (loopback)
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError(f"vLLM server not ready within {timeout_s}s (log: {log_path})")


def _start_server(model_path: str, port: int, output_dir: Path) -> tuple[subprocess.Popen | None, str]:
    base_url = f"http://127.0.0.1:{port}/v1"
    if os.environ.get("SWE_SKIP_SERVE") == "1":
        logger.info("SWE_SKIP_SERVE=1 — assuming a server is already up at %s", base_url)
        return None, base_url
    vllm = _tool("SWE_VLLM_BIN", f"{_SCRATCH_ROOT}/condaenvs/env-vllm/bin/vllm")
    if not Path(vllm).exists():
        raise FileNotFoundError(f"vLLM binary not found: {vllm} (set SWE_VLLM_BIN)")
    log_path = output_dir / "vllm_server.log"
    cmd = [
        vllm, "serve", model_path,
        "--served-model-name", SERVED_NAME,
        "--host", "127.0.0.1", "--port", str(port),
        "--gpu-memory-utilization", os.environ.get("SWE_VLLM_GPU_MEM", "0.85"),
        "--max-model-len", os.environ.get("SWE_VLLM_MAX_LEN", "32768"),
        "--trust-remote-code",
        # GREEDY. Without this the rollout is SAMPLED and the resolve-rate is not
        # reproducible: measured 2026-09-07, two runs of the SAME untuned base over
        # the same 20 instances gave 1/20 and 0/20 with DISJOINT sets of submitted
        # instances. Two separate causes, both fixed by this one flag:
        #   - base model: its generation_config.json carries temperature 0.7 /
        #     top_p 0.8 / top_k 20, and vLLM logs that it adopts them.
        #   - finetuned checkpoints: train_*_sft.py's _force_greedy_generation_config
        #     writes do_sample=False + temperature=None, which is greedy for HF
        #     `generate()` but NOT for vLLM -- vLLM ignores do_sample and
        #     `get_diff_sampling_param` DROPS None values (config/model.py:1699), so
        #     temperature fell through to SamplingParams' own default of **1.0**,
        #     i.e. even more random than the base.
        # override_generation_config is applied BEFORE the None-filter, so an
        # explicit 0 survives. Same failure class as the opencode sampling bug.
        "--override-generation-config", json.dumps(
            {"temperature": 0.0, "top_p": 1.0, "top_k": -1}
        ),
    ]
    logger.info("Serving candidate: %s", " ".join(cmd))
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    _wait_for_server(base_url, proc, log_path, int(os.environ.get("SWE_VLLM_READY_TIMEOUT", "1800")))
    logger.info("vLLM server READY at %s", base_url)
    return proc, base_url


def _stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        proc.terminate()
    try:
        proc.wait(timeout=60)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()


def _run_rollout(
    base_url: str, instances: list[str], eval_data_dir: Path, output_dir: Path,
    options: dict[str, Any], timeout_s: int,
) -> Path:
    """Run mini-SWE-agent over the instance subset → preds.json. The instance
    subset is passed via a generated subset dataset json so any installed
    `mini-extra swebench` version is sliced to exactly our ids."""
    agent_bin = _tool("SWE_AGENT_BIN", f"{_SCRATCH_ROOT}/condaenvs/sweagent/bin/mini-extra")
    if not Path(agent_bin).exists():
        raise FileNotFoundError(f"mini-extra not found: {agent_bin} (set SWE_AGENT_BIN)")

    roll_dir = output_dir / "rollout"
    roll_dir.mkdir(parents=True, exist_ok=True)
    # Restrict the run to our subset via an instance-id filter file (the runner's
    # --filter is a regex over instance_id; an anchored alternation is exact).
    filt = "^(" + "|".join(_re_escape(i) for i in instances) + ")$"

    env = os.environ.copy()
    # litellm hosted_vllm provider → point it at our loopback server; a dummy key
    # satisfies servers that require one (local vLLM ignores it).
    env["HOSTED_VLLM_API_BASE"] = base_url
    env["OPENAI_API_BASE"] = base_url
    env.setdefault("OPENAI_API_KEY", "dummy")
    env["MSWEA_COST_TRACKING"] = "ignore_errors"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    # Offline singularity images: redirect the runner-forced docker:// build to a
    # pre-pulled local SIF via the shim (see scripts/slurm/swe_singularity_shim.sh).
    if _backend() == "apptainer":
        env.setdefault("MSWEA_SINGULARITY_EXECUTABLE", str(_shim_path()))
        env.setdefault("SWE_ROLLOUT_SIF_DIR", os.environ.get("SWE_ROLLOUT_SIF_DIR", f"{_SCRATCH_ROOT}/swebench-rollout-sifs"))

    cmd = [
        agent_bin, "swebench",
        "--subset", os.environ.get("SWE_AGENT_SUBSET", "verified"),
        "--split", os.environ.get("SWE_AGENT_SPLIT", "test"),
        "--model", f"hosted_vllm/{SERVED_NAME}",
        # The `ticks` model is trained on bash-in-backticks (NOT native tool calls);
        # the default v2 LitellmModel sends tools=[BASH_TOOL] → vLLM 400s without a
        # tool parser. Use the text-based (no-tools) model + the backticks scaffold.
        "--model-class", os.environ.get("SWE_AGENT_MODEL_CLASS", "litellm_textbased"),
        "--environment-class", os.environ.get(
            "SWE_AGENT_ENV_CLASS", "docker" if _backend() == "docker" else "singularity"),
        "--workers", str(options.get("workers", os.environ.get("SWE_AGENT_WORKERS", "1"))),
        "--filter", filt,
        "--output", str(roll_dir),
    ]
    cfg = os.environ.get("SWE_AGENT_CONFIG") or _default_backticks_config()
    if cfg:
        cmd += ["--config", cfg]
    # The benchmark config ships `step_limit: 250`, but the served model's window
    # is finite (Qwen2.5-Coder is 32768 with no rope_scaling). A long rollout
    # overflows it, litellm raises ContextWindowExceededError, and the runner
    # records an EMPTY patch -- a 0.0 that is indistinguishable from a model that
    # simply never edited anything. Bound the steps so the agent submits what it
    # has instead. mini-extra merges repeated `-c` specs over the config file.
    step_limit = os.environ.get("SWE_AGENT_STEP_LIMIT")
    if step_limit:
        cmd += ["-c", f"agent.step_limit={int(step_limit)}"]
    logger.info("mini-SWE-agent rollout: %s", " ".join(cmd))
    log_path = output_dir / "rollout.log"
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=timeout_s)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"mini-SWE-agent rollout exited {proc.returncode}:\n{tail}")

    preds = roll_dir / "preds.json"
    if not preds.exists():
        # some versions name it differently; take any preds*.json under roll_dir
        cands = sorted(roll_dir.rglob("preds*.json"))
        if not cands:
            raise FileNotFoundError(f"rollout produced no preds.json under {roll_dir}")
        preds = cands[0]
    return preds


def _re_escape(s: str) -> str:
    import re
    return re.escape(s)


def _shim_path() -> Path:
    # swe_evaluation.py -> parents[3] == curation-bench root.
    return Path(__file__).resolve().parents[3] / "scripts" / "slurm" / "swe_singularity_shim.sh"


def _default_backticks_config() -> str | None:
    """The mini-SWE-agent backticks (`ticks`) benchmark config — the format our
    model is trained on. Overridable via SWE_AGENT_CONFIG."""
    p = Path(os.environ.get(
        "SWE_AGENT_REPO", f"{_SCRATCH_ROOT}/SWE-agent"
    )) / "src" / "minisweagent" / "config" / "benchmarks" / "swebench_backticks.yaml"
    if p.exists():
        return str(p)
    # No source checkout: mini-swe-agent resolves a BARE filename against its own
    # `config/benchmarks/` dir, so a pip-installed package serves the same file.
    # Returning None instead would silently fall back to the tool-calling
    # `swebench.yaml` scaffold, which the `ticks`-trained model cannot drive.
    return "swebench_backticks.yaml"


def _normalize_preds(preds_path: Path, output_dir: Path) -> Path:
    """Rewrite preds → a clean JSONL the harness reads, forcing a slash-free
    model_name_or_path so the harness report filename is predictable."""
    raw = json.loads(preds_path.read_text(encoding="utf-8"))
    rows = raw.values() if isinstance(raw, dict) else raw
    out = output_dir / "preds.normalized.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({
                "instance_id": r["instance_id"],
                "model_name_or_path": SERVED_NAME,
                "model_patch": r.get("model_patch") or "",
            }) + "\n")
    return out


def _run_harness(
    preds_path: Path, instances: list[str], eval_data_dir: Path, output_dir: Path,
    run_id: str, timeout_s: int,
) -> dict[str, Any]:
    py = _tool("SWE_HARNESS_PYTHON", f"{_SCRATCH_ROOT}/condaenvs/swebench/bin/python")
    repo = _tool("SWE_HARNESS_REPO", f"{_SCRATCH_ROOT}/SWE-bench")
    dataset = eval_data_dir / "swebench_verified.json"
    if not Path(py).exists():
        raise FileNotFoundError(f"harness python not found: {py} (set SWE_HARNESS_PYTHON)")
    if not dataset.exists():
        raise FileNotFoundError(f"verified dataset json not found: {dataset}")
    sif_dir = _tool("SWE_SIF_DIR", f"{_SCRATCH_ROOT}/swebench-sifs")
    build_dir = _tool("SWE_APPTAINER_BUILD_DIR", f"{_SCRATCH_ROOT}/swebench-apptainer-build")
    overlay_dir = _tool("SWE_OVERLAY_DIR", f"{_SCRATCH_ROOT}/swebench-apptainer-overlays")

    cmd = [
        py, "-m", "swebench.harness.run_evaluation",
        "--predictions_path", str(preds_path),
        "--dataset_name", str(dataset),
        "--run_id", run_id,
        "--max_workers", os.environ.get("SWE_HARNESS_WORKERS", "1"),
    ]
    if _backend() == "apptainer":
        # Cluster path: the apptainer-backend SWE-bench fork. It builds/uses
        # per-instance SIFs with a writable overlay instead of docker images.
        cmd += [
            "--backend", "apptainer",
            "--namespace", "none",
            "--sif_dir", sif_dir,
            "--apptainer_build_dir", build_dir,
            "--overlay_dir", overlay_dir,
            "--apptainer_overlay_size_mb", os.environ.get("SWE_OVERLAY_SIZE_MB", "40000"),
        ]
    else:
        # Docker path: upstream swebench (>=4) with the stock docker backend. It
        # pulls/builds `swebench/sweb.eval.x86_64.<instance_id>` itself, so none of
        # the SIF/overlay flags exist -- passing them is an argparse error.
        cmd += ["--report_dir", str(output_dir)]
    cmd += ["--instance_ids", *instances]
    logger.info("SWE-bench harness: %s", " ".join(cmd))
    log_path = output_dir / "harness.log"
    env = os.environ.copy()
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run(
            cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(output_dir),
            env=env, timeout=timeout_s,
        )
    # The harness writes its summary to
    # <cwd>/logs/run_evaluation/<run_id>/<model>/run_report.json (cwd=output_dir;
    # <model> = the preds model_name_or_path = SERVED_NAME). Older versions wrote
    # <model>.<run_id>.json in CWD. Locate it even on a nonzero rc (partial
    # results still graded). Verified by the gold-patch probe (✓=1).
    report = _find_report(output_dir, repo, run_id)
    if report is None:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"harness produced no report (rc={proc.returncode}):\n{tail}")
    return report


def _find_report(output_dir: Path, repo: str, run_id: str) -> dict[str, Any] | None:
    # Primary: the nested run_report.json the current harness writes.
    primary = output_dir / "logs" / "run_evaluation" / run_id / SERVED_NAME / "run_report.json"
    # Legacy: <model>.<run_id>.json directly in the CWD / repo root.
    legacy = f"{SERVED_NAME}.{run_id}.json"
    for p in (primary, output_dir / legacy, Path(repo) / legacy):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    # Fallback: newest run_report.json / json containing resolved_instances,
    # searched RECURSIVELY (the report lives under a nested logs/ tree).
    cands = list(output_dir.rglob("run_report.json")) + list(output_dir.rglob("*.json"))
    cands.sort(key=lambda q: q.stat().st_mtime, reverse=True)
    for p in cands:
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(obj, dict) and "resolved_instances" in obj:
            return obj
    return None


def run_evaluation(
    model_path: str,
    model_key: str,
    eval_config: Any,
    output_dir: Path,
    *,
    eval_data_dir: str | None = None,
) -> dict[str, Any]:
    if not eval_data_dir:
        return {"status": "failed", "error": "eval_data_dir (swe eval data root) is required"}
    eval_data_dir = Path(eval_data_dir)

    benchmarks = list(getattr(eval_config, "benchmarks", None) or [])
    unknown = [b for b in benchmarks if b not in _SPEC]
    if unknown:
        return {"status": "failed", "error": f"unknown swe benchmarks: {unknown}"}
    if not benchmarks:
        return {"status": "failed", "error": "No benchmarks specified in eval_config"}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    options = dict(getattr(eval_config, "eval_options", None) or {})
    timeout_s = int(getattr(eval_config, "timeout_seconds", 36000))

    try:
        instances = _select_instances(eval_data_dir, options)
    except Exception as exc:
        return {"status": "failed", "error": f"instance selection failed: {exc}"}
    logger.info("SWE eval over %d instance(s): %s", len(instances), ", ".join(instances[:5]) + (" …" if len(instances) > 5 else ""))

    # output_dir is <run>/shared/iter_NNN/eval, so output_dir.name is ALWAYS "eval"
    # and with no Slurm SLURM_JOB_ID is always "local" -- two arms of a plain-vs-wmc
    # pair therefore got the SAME run_id. SWE-bench names its containers
    # `sweb.eval.<instance_id>.<run_id>` (harness/run_evaluation.py:105), so
    # concurrent arms collide on docker and one arm's instances fail in a way that
    # is indistinguishable from a model failure. Qualify with the run directory and
    # the iteration, both of which are unique per arm.
    _parts = [p.name for p in (output_dir.parent, output_dir.parents[2])]  # iter_NNN, <run>
    run_id = "-".join(
        ["swe-eval", os.environ.get("SLURM_JOB_ID", "local"), *reversed(_parts), output_dir.name]
    )
    proc = None
    try:
        proc, base_url = _start_server(model_path, _serve_port(), output_dir)
        preds = _run_rollout(base_url, instances, eval_data_dir, output_dir, options, timeout_s)
        norm_preds = _normalize_preds(preds, output_dir)
    except Exception as exc:
        _stop_server(proc)
        return {"status": "failed", "error": f"serve/rollout failed: {exc}"}
    finally:
        # Free the GPU before the (CPU/container-bound) grading harness runs.
        _stop_server(proc)

    try:
        report = _run_harness(norm_preds, instances, eval_data_dir, output_dir, run_id, timeout_s)
    except Exception as exc:
        return {"status": "failed", "error": f"grading harness failed: {exc}"}

    resolved = int(report.get("resolved_instances", 0))
    total = len(instances)
    resolve_rate = (resolved / total) if total else 0.0

    save = output_dir / "results" / "SWEBenchVerified"
    save.mkdir(parents=True, exist_ok=True)
    (save / "metrics.json").write_text(json.dumps({
        "resolve_rate": resolve_rate,
        "resolved_instances": resolved,
        "total_instances": total,
        "completed_instances": int(report.get("completed_instances", 0)),
        "instance_ids": instances,
        "run_id": run_id,
    }, indent=2), encoding="utf-8")

    results = {"SWEBenchVerified": float(resolve_rate)}
    normalized = {"SWEBenchVerified": float(resolve_rate) / _SPEC["SWEBenchVerified"]["scale"]}
    return {
        "status": "completed",
        "results_dir": str(output_dir / "results"),
        "results": results,
        "normalized": normalized,
        "accuracy": resolve_rate,
        "error": None,
    }
