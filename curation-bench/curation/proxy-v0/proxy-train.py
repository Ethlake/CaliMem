#!/usr/bin/env python3
"""Train a TINY proxy model on a candidate curated subset — a fast, sub-finetune
signal you can run many times between real iterations. A WORKING BASELINE you
are meant to read and EDIT.

Why: the official loop is curate -> full finetune -> 8-benchmark judge eval,
which costs hours, and its noise floor (~0.001-0.004 aggregate) is the size of
the gains you chase. This script trains the SAME init checkpoint for a handful
of steps (default 50) on whatever dataset you point it at, so you can rank gross
hypotheses ("does up-weighting OCR help at all?") in minutes before spending a
full finetune. Pair it with eval-dev.py. The proxy is DIRECTIONAL ONLY — confirm
anything promising with a real finetune via run_bench_stage_srun.sh.

This must run on the GPU. It does not train in your /workspace container (no GPU
there) — dispatch it onto the allocation:

    /code/scripts/slurm/run_ws_gpu_srun.sh \
        '"$BENCHMARK_TRAIN_VENV/bin/python" /workspace/proxy-train.py --steps 50'

It reuses the harness's own training entry point (vendor/curation-train), so the
proxy model is a smaller-step version of the real finetune, not a different
recipe. The trained checkpoint (loadable by eval-dev.py) lands under
--out (default /workspace/output/proxy/latest).

Edit freely: number of steps, which candidate dataset, batch/accumulation
overrides, even the method/model. It is yours.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# model_key (from `datacuration-bench task`) -> curation-train method name.
# Matches src/benchmark/core/model_registry.py. Extend if your task uses another.
_METHOD_BY_MODEL_KEY = {
    "llava-1.5-7b-hf": "llava",
    "qwen2.5-vl-7b": "qwen",
    "qwen2-vl-2b": "qwen2vl_2b",
    "smolvlm": "smolvlm",
    "smolvlm-256m": "smolvlm-256m",
    "smolvlm-500m": "smolvlm-500m",
}


def resolve_task() -> dict:
    """Read the active target's task summary to get the resolved init checkpoint
    and model_key. Runs on the compute node, where BENCHMARK_SUITE_DIR is set."""
    root_venv = os.environ["BENCHMARK_ROOT_VENV"]
    out = subprocess.run(
        [f"{root_venv}/bin/datacuration-bench", "task"],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="/workspace/output/curated",
                   help="candidate curated dataset (HF save_to_disk dir) to train on")
    p.add_argument("--out", default="/workspace/output/proxy/latest",
                   help="output dir for the proxy checkpoint (feed to eval-dev.py)")
    p.add_argument("--steps", type=int, default=50,
                   help="max training steps; 50 reaches the full-finetune dev plateau (proxy = few)")
    p.add_argument("--model", default=None,
                   help="init checkpoint; default = resolved from `datacuration-bench task`")
    p.add_argument("--method", default=None,
                   help="curation-train method; default = mapped from the task model_key")
    p.add_argument("--grad-accum", type=int, default=None,
                   help="override gradient_accumulation_steps (default: method's fixed value)")
    p.add_argument("--batch-size", type=int, default=None,
                   help="override per_device_train_batch_size")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"candidate dataset not found: {data_path} "
                         "(run curate.py first, or pass --data)")

    model = args.model
    method = args.method
    if model is None or method is None:
        task = resolve_task()
        model = model or task["model_name_or_path"]
        method = method or _METHOD_BY_MODEL_KEY.get(task.get("model_key", ""), "llava")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # curation-train config (same schema the harness writes in submission/finetune;
    # see src/benchmark/tools/session.py:_run_curation_train). Only max_steps and a
    # couple of safe overrides differ from a real finetune.
    config = {
        "method": method,
        "data_path": str(data_path),
        "output_dir": str(out_dir),
        "model_name_or_path": model,
        "max_steps": args.steps,
        "logging_steps": 1,
        "num_processes": 1,
    }
    if args.grad_accum is not None:
        config["gradient_accumulation_steps"] = args.grad_accum
    if args.batch_size is not None:
        config["per_device_train_batch_size"] = args.batch_size

    config_path = out_dir / "proxy_train_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"proxy-train config:\n{json.dumps(config, indent=2)}", file=sys.stderr)

    bench_repo = os.environ["BENCH_REPO"]
    train_project = Path(bench_repo) / "vendor" / "curation-train"
    train_venv = os.environ["BENCHMARK_TRAIN_VENV"]

    env = os.environ.copy()
    env["UV_PROJECT_ENVIRONMENT"] = train_venv
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    # Offline: the init checkpoint is local (HF_HOME / the resolved path); the
    # compute node has no outbound internet.
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    cmd = ["uv", "run", "--no-sync", "--project", str(train_project),
           "curation-train", str(config_path)]
    print(f"running: {' '.join(cmd)}", file=sys.stderr)
    proc = subprocess.run(cmd, env=env, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"proxy training exited with code {proc.returncode}")

    print(f"\nproxy checkpoint -> {out_dir}")
    print("next: eval it on the dev split:")
    print(f'  /code/scripts/slurm/run_ws_gpu_srun.sh '
          f'\'"$BENCHMARK_EVAL_VENV/bin/python" /workspace/eval-dev.py --ckpt {out_dir}\'')


if __name__ == "__main__":
    main()
