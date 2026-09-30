"""BigCodeBench (instruct) pass@1 — CLI->metrics.json wrapper.

TIER B (DEFERRED VALIDATION). BigCodeBench ships its own harness (pip
`bigcodebench`) with its own sandboxed execution (it recommends a Docker/gVisor
sandbox; a local `--execution local` unsafe mode also exists). This wrapper
drives the official `bigcodebench.generate` + `bigcodebench.evaluate` CLIs over a
finetuned checkpoint and distills the result into the
`<save_dir>/metrics.json` contract `tools.code_evaluation` reads
(`{"pass@1": <fraction in [0,1]>}`).

It is a thin wrapper over the STABLE public CLI, and **fails loudly** if the
package or dataset is absent — it never writes a fake/zero metric. Execution is
validated on a code-exec-capable node (Docker is unavailable on the cluster — use the
package's `--execution local` only inside the Apptainer sandbox, or run the
sandboxed mode on a capable node). See `scripts/prepare_code_eval.sh`. It is not
exercised by the offline Tier-A smoke.

Contract:
    python -m eval.bigcodebench.run_eval \
        --model_name_or_path <ckpt> --save_dir <dir> \
        [--split instruct] [--subset full] [--max_num_examples N] \
        [--temperature 0.0] [--n 1] [--execution local]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path


def _have(pkg: str) -> bool:
    return importlib.util.find_spec(pkg) is not None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_name_or_path", required=True)
    ap.add_argument("--tokenizer_name_or_path", default=None)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--split", default="instruct", help="BigCodeBench split (paper: instruct).")
    ap.add_argument("--subset", default="full", help="full (1140) or hard.")
    ap.add_argument("--max_num_examples", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=1, help="samples per task (pass@1 -> 1).")
    ap.add_argument("--execution", default="local",
                    help="bigcodebench execution backend ('local' unsafe, 'gradio', or sandbox).")
    ap.add_argument("--backend", default="hf", help="generation backend (hf/vllm).")
    ap.add_argument("--use_chat_format", action="store_true")
    ap.add_argument("--chat_formatting_function", default=None)
    ap.add_argument("--additional_stop_sequence", nargs="+", default=[])
    args = ap.parse_args()

    save = Path(args.save_dir)
    save.mkdir(parents=True, exist_ok=True)

    if not _have("bigcodebench"):
        sys.stderr.write(
            "BigCodeBench is not installed in this eval venv. This is a Tier-B "
            "code-exec benchmark validated on a code-exec-capable node — install "
            "`bigcodebench` and cache its dataset, then re-run. See "
            "scripts/prepare_code_eval.sh.\n"
        )
        sys.exit(3)

    env = os.environ.copy()
    env.setdefault("HF_ALLOW_CODE_EVAL", "1")
    # `bigcodebench.evaluate` generates (if needed) and evaluates in one entry,
    # writing a results json alongside the generations. Use the public CLI.
    cmd = [
        sys.executable, "-m", "bigcodebench.evaluate",
        "--model", args.model_name_or_path,
        "--split", args.split,
        "--subset", args.subset,
        "--backend", args.backend,
        "--execution", args.execution,
        "--temperature", str(args.temperature),
        "--n_samples", str(args.n),
        "--save_dir", str(save),
    ]
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        sys.stderr.write(f"bigcodebench.evaluate exited {proc.returncode}\n")
        sys.exit(proc.returncode)

    # bigcodebench writes a *_eval_results.json with a "pass@1" in its summary.
    score = None
    for cand in sorted(save.rglob("*.json")):
        try:
            data = json.loads(cand.read_text())
        except Exception:
            continue
        if isinstance(data, dict):
            summary = data.get("eval", data)
            for key in ("pass@1", "pass_at_1"):
                val = summary.get(key) if isinstance(summary, dict) else None
                if isinstance(val, (int, float)):
                    score = float(val)
                    break
        if score is not None:
            break
    if score is None:
        sys.stderr.write(
            "Could not locate a pass@1 summary in bigcodebench output; inspect "
            f"{save} and adapt the distillation in run_eval.py.\n"
        )
        sys.exit(4)
    if score > 1.0:
        score = score / 100.0
    (save / "metrics.json").write_text(json.dumps({"pass@1": score}))
    print(json.dumps({"pass@1": score}))


if __name__ == "__main__":
    main()
