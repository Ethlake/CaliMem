#!/usr/bin/env python3
"""Score a checkpoint on a SMALL judge-free MCQ dev split — the cheap half of the
proxy loop. A WORKING BASELINE you are meant to read and EDIT.

Pairs with proxy-train.py. It builds a tiny dev LMUData by truncating the real
benchmark TSVs to the first --n rows of a few pure-MCQ benchmarks (default
MMStar, MMBench), then runs VLMEvalKit on your checkpoint against that subset.
MCQ benchmarks score by `exact_matching` — NO model judge, NO outbound API — so
this runs entirely offline on the compute node in minutes.

This is a DIRECTIONAL signal: ~100 rows on a 20-step proxy ranks gross
hypotheses; it does not resolve the small aggregate moves the full 8-benchmark
judge eval chases. Confirm anything promising with a real finetune + eval.

Dispatch it onto the GPU (it loads a VLM — no GPU in your /workspace container):

    /code/scripts/slurm/run_ws_gpu_srun.sh \
        '"$BENCHMARK_EVAL_VENV/bin/python" /workspace/eval-dev.py --ckpt /workspace/output/proxy/latest'

Edit freely: which benchmarks, how many rows, the model name. It is yours.
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

# Pure-MCQ, judge-free defaults. MMMU_DEV_VAL is intentionally NOT a default: it
# mixes open-ended items that pull in the judge. Add it only if you serve one.
DEFAULT_BENCH = ["MMStar", "MMBench"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="checkpoint dir to evaluate (proxy-train.py --out)")
    p.add_argument("--bench", default=",".join(DEFAULT_BENCH),
                   help="comma list of MCQ benchmarks (default: MMStar,MMBench)")
    p.add_argument("--n", type=int, default=100, help="rows kept per benchmark (dev subset size)")
    p.add_argument("--model-name", default="llava-1.5-7b-hf",
                   help="VLMEvalKit model name the checkpoint loads as")
    p.add_argument("--lmudata", default=None,
                   help="source LMUData dir (default: $DATA_ROOT/LMUData)")
    p.add_argument("--dev-dir", default="/workspace/dev_lmudata", help="where to write truncated TSVs")
    p.add_argument("--work-dir", default="/workspace/output/eval-dev", help="VLMEvalKit work dir")
    return p.parse_args()


def build_dev_split(benches: list[str], n: int, src: Path, dev_dir: Path) -> None:
    dev_dir.mkdir(parents=True, exist_ok=True)
    for b in benches:
        src_tsv = src / f"{b}.tsv"
        if not src_tsv.exists():
            raise SystemExit(f"source TSV not found: {src_tsv} (is LMUData prefetched?)")
        df = pd.read_csv(src_tsv, sep="\t")
        # MMMU_DEV_VAL and friends carry both dev+validation; prefer validation.
        if "split" in df.columns and (df["split"] == "validation").any():
            df = df[df["split"] == "validation"]
        df.head(n).to_csv(dev_dir / f"{b}.tsv", sep="\t", index=False)
        print(f"dev split {b}: {min(n, len(df))} rows -> {dev_dir / f'{b}.tsv'}", file=sys.stderr)


def run_vlmeval(args: argparse.Namespace, benches: list[str], dev_dir: Path, work_dir: Path) -> None:
    bench_repo = os.environ["BENCH_REPO"]
    vlmeval_dir = Path(bench_repo) / "vendor" / "VLMEvalKit"
    eval_venv = os.environ["BENCHMARK_EVAL_VENV"]
    work_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["UV_PROJECT_ENVIRONMENT"] = eval_venv
    env["LMUData"] = str(dev_dir)
    env["BENCHMARK_VLMEVAL_TRUST_LOCAL_TSV"] = "1"   # accept the truncated TSVs as-is
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    # No --judge: MCQ falls back to exact_matching, so this stays offline.
    cmd = ["uv", "run", "--no-sync", "--project", str(vlmeval_dir),
           "python", str(vlmeval_dir / "run.py"),
           "--model", args.model_name, "--model-path", args.ckpt,
           "--data", *benches, "--work-dir", str(work_dir), "--mode", "all"]
    print(f"running: {' '.join(cmd)}", file=sys.stderr)
    proc = subprocess.run(cmd, env=env, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"VLMEvalKit exited with code {proc.returncode}")


def report(benches: list[str], work_dir: Path) -> None:
    """Pull each benchmark's Overall accuracy from the VLMEvalKit acc.csv."""
    scores = {}
    for b in benches:
        hits = glob.glob(str(work_dir / "**" / f"*{b}*acc.csv"), recursive=True)
        if not hits:
            print(f"{b}: no acc.csv found under {work_dir}", file=sys.stderr)
            continue
        try:
            df = pd.read_csv(hits[0])
            if "Overall" in df.columns:
                val = float(pd.to_numeric(df["Overall"], errors="coerce").dropna().iloc[-1])
                scores[b] = val
                print(f"{b}: Overall={val:.4f}  ({hits[0]})")
            else:
                print(f"{b}: acc.csv has no 'Overall' column ({hits[0]}); inspect it manually")
        except Exception as exc:  # noqa: BLE001 — proxy report stays forgiving
            print(f"{b}: could not parse {hits[0]}: {exc}", file=sys.stderr)
    if scores:
        mean = sum(scores.values()) / len(scores)
        print(f"\ndev-proxy mean Overall = {mean:.4f} over {list(scores)}")
    print(f"result files under: {work_dir}")


def main() -> None:
    args = parse_args()
    benches = [b.strip() for b in args.bench.split(",") if b.strip()]
    src = Path(args.lmudata) if args.lmudata else Path(os.environ["DATA_ROOT"]) / "LMUData"
    dev_dir, work_dir = Path(args.dev_dir), Path(args.work_dir)

    build_dev_split(benches, args.n, src, dev_dir)
    run_vlmeval(args, benches, dev_dir, work_dir)
    report(benches, work_dir)


if __name__ == "__main__":
    main()
