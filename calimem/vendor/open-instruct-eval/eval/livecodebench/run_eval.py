"""LiveCodeBench (code-generation) pass@1 — CLI->metrics.json wrapper.

TIER B (DEFERRED VALIDATION). LiveCodeBench ships its own harness (`lcb_runner`,
pip `livecodebench`) with its own sandboxed execution and problem download. This
wrapper drives the official `lcb_runner` CLI over a finetuned checkpoint and
distills its result into the `<save_dir>/metrics.json` contract that
`tools.code_evaluation` reads (`{"pass@1": <fraction in [0,1]>}`).

It is intentionally a thin wrapper over the STABLE public CLI (not the internal
API) so it does not rot with the package's internals, and it **fails loudly** if
the package or its problem data is not present — it never writes a fake/zero
metric. Execution is validated on a code-exec-capable node (see
`scripts/prepare_code_eval.sh` for the package + data provisioning); it is not
exercised by the offline Tier-A smoke.

Contract (matched to the other eval modules):
    python -m eval.livecodebench.run_eval \
        --model_name_or_path <ckpt> --tokenizer_name_or_path <ckpt> \
        --save_dir <dir> [--release_version release_v4] [--max_num_examples N] \
        [--temperature 0.0] [--n 1] [--use_chat_format] \
        [--chat_formatting_function eval.templates.create_prompt_with_huggingface_tokenizer_template]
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
    ap.add_argument("--release_version", default="release_v4",
                    help="LiveCodeBench problem release (paper uses v4, 713 problems).")
    ap.add_argument("--max_num_examples", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=1, help="samples per problem (pass@1 -> 1).")
    ap.add_argument("--use_chat_format", action="store_true")
    ap.add_argument("--chat_formatting_function",
                    default="eval.templates.create_prompt_with_huggingface_tokenizer_template")
    ap.add_argument("--additional_stop_sequence", nargs="+", default=[])
    args = ap.parse_args()

    save = Path(args.save_dir)
    save.mkdir(parents=True, exist_ok=True)

    # lcb_runner reads its prompt assets by RELATIVE path
    # ("lcb_runner/prompts/few_shot_examples/..."), so it only imports and runs
    # from the repo root. The published `livecodebench` wheel ships just
    # lcb_runner/lm_styles.py -- not the runner -- so a `pip install` alone is
    # never enough: point LCB_REPO at a checkout.
    repo = os.environ.get("LCB_REPO")
    run_cwd = repo if repo and Path(repo, "lcb_runner", "runner", "main.py").exists() else None
    if repo and run_cwd is None:
        sys.stderr.write(f"LCB_REPO={repo} has no lcb_runner/runner/main.py\n")
        sys.exit(3)

    if not _have("lcb_runner"):
        sys.stderr.write(
            "LiveCodeBench (lcb_runner) is not importable in this eval venv. This is a "
            "Tier-B code-exec benchmark: clone the LiveCodeBench repo, put it on the "
            "venv's path, set LCB_REPO to it, and cache its problem set. `pip install "
            "livecodebench` alone does NOT provide the runner. See "
            "scripts/prepare_code_eval.sh.\n"
        )
        sys.exit(3)

    # Drive the official lcb_runner code-generation scenario with built-in
    # evaluation. lcb_runner writes its outputs under --output_dir; we then read
    # back the pass@1 it computes. Keep to the public CLI surface.
    out_dir = save / "lcb_runner_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "lcb_runner.runner.main",
        "--model", args.model_name_or_path,
        "--scenario", "codegeneration",
        "--release_version", args.release_version,
        "--evaluate",
        "--n", str(args.n),
        "--temperature", str(args.temperature),
        "--output_dir", str(out_dir),
    ]
    if args.use_chat_format:
        cmd += ["--use_cache", "false"]  # placeholder: chat templating is model-native in lcb
    env = os.environ.copy()
    env.setdefault("HF_ALLOW_CODE_EVAL", "1")
    proc = subprocess.run(cmd, env=env, cwd=run_cwd)
    if proc.returncode != 0:
        sys.stderr.write(f"lcb_runner exited {proc.returncode}\n")
        sys.exit(proc.returncode)

    # lcb_runner emits a *_eval_all.json / *_eval.json with a "pass@1" (or
    # "pass@1"-style) summary; locate the most specific one and distill it.
    score = None
    for cand in sorted(out_dir.rglob("*.json")):
        try:
            data = json.loads(cand.read_text())
        except Exception:
            continue
        if isinstance(data, dict):
            for key in ("pass@1", "pass_at_1", "pass@1_acc"):
                if key in data and isinstance(data[key], (int, float)):
                    score = float(data[key])
                    break
        if score is not None:
            break
    if score is None:
        sys.stderr.write(
            "Could not locate a pass@1 summary in lcb_runner output; inspect "
            f"{out_dir} and adapt the distillation in run_eval.py.\n"
        )
        sys.exit(4)
    # Normalize a percentage (0-100) to a fraction if needed.
    if score > 1.0:
        score = score / 100.0
    (save / "metrics.json").write_text(json.dumps({"pass@1": score}))
    print(json.dumps({"pass@1": score}))


if __name__ == "__main__":
    main()
