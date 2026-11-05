#!/usr/bin/env python3
"""Compute a per-question multi-seed consensus from VLMEvalKit prediction files.

Run under the EVAL venv (``$BENCHMARK_EVAL_VENV/bin/python``) — it needs pandas +
openpyxl to read the ``*_<BENCH>.xlsx`` prediction tables, which the benchmark
root venv lacks. The multi-seed harness path (``finetune_seeds > 1``) invokes this
after it has run one eval per finetune seed, to turn N noisy single-seed eval
partitions into one consensus partition (per question: correct iff a strict
majority of seeds got it right). That consensus is the noise-robust signal the
tiny-eval autodiff steers by; a single 20-question seed draw is not.

Input: one ``--seed-dir SEED:RESULTS_DIR`` per finetune seed, where RESULTS_DIR is
the VLMEvalKit ``--work-dir`` (``<run>/eval/seed_<s>/results``). Scoring is exact
match on the extracted ``prediction`` vs ``answer`` column (MCQ / exact-match
benches such as MMMU_DEV_VAL); benches needing a model judge are out of scope.

Writes the full per-question consensus JSON to ``--out`` and prints a compact
per-benchmark summary as the last stdout line (JSON) for the caller to parse.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import pandas as pd


def _norm(value: object) -> str:
    return str(value).strip().upper()


def _find_xlsx(results_dir: str, bench: str) -> str | None:
    # VLMEvalKit writes <results>/<model>/[<eval_id>/]<model>_<BENCH>.xlsx; the
    # timestamped eval_id subdir is sometimes present, so glob recursively.
    hits = sorted(glob.glob(os.path.join(results_dir, "**", f"*_{bench}.xlsx"), recursive=True))
    return hits[0] if hits else None


def _correct_by_index(xlsx_path: str) -> dict[int, bool]:
    df = pd.read_excel(xlsx_path)
    cols = {c.lower(): c for c in df.columns}
    if "index" not in cols or "prediction" not in cols or "answer" not in cols:
        raise ValueError(f"{xlsx_path}: missing index/prediction/answer columns ({list(df.columns)})")
    out: dict[int, bool] = {}
    for _, row in df.iterrows():
        out[int(row[cols["index"]])] = _norm(row[cols["prediction"]]) == _norm(row[cols["answer"]])
    return out


def _answer_by_index(xlsx_path: str) -> dict[int, str]:
    df = pd.read_excel(xlsx_path)
    cols = {c.lower(): c for c in df.columns}
    return {int(r[cols["index"]]): _norm(r[cols["answer"]]) for _, r in df.iterrows()}


def compute_consensus(
    per_seed_correct: dict[str, dict[int, bool]],
    answers: dict[int, str] | None = None,
) -> dict:
    """Pure consensus over per-seed per-question correctness (no I/O).

    A question is consensus-correct iff a STRICT majority of seeds got it right
    (`n_correct*2 > n_seeds`). With an odd seed count (the configured case, N=3)
    there are no ties; with an even count a k-k split counts as wrong.
    Returns the per-bench summary block (consensus_accuracy, per_seed_accuracy,
    n_questions, n_unanimous, per_question). Factored out so the majority logic is
    unit-testable without pandas/openpyxl or real eval outputs.
    """
    answers = answers or {}
    n_seeds = len(per_seed_correct)
    indices = sorted(set().union(*[set(c) for c in per_seed_correct.values()])) if per_seed_correct else []
    per_seed_acc = {
        s: round(sum(c.values()) / len(c), 6) if c else 0.0
        for s, c in per_seed_correct.items()
    }
    per_question = []
    n_consensus_correct = 0
    n_unanimous = 0
    for idx in indices:
        flags = {s: bool(per_seed_correct[s].get(idx, False)) for s in per_seed_correct}
        n_correct = sum(flags.values())
        cons = n_correct * 2 > n_seeds  # strict majority
        unanimous = n_correct == 0 or n_correct == n_seeds
        n_consensus_correct += int(cons)
        n_unanimous += int(unanimous)
        per_question.append({
            "index": idx,
            "answer": answers.get(idx),
            "correct": flags,
            "n_correct": n_correct,
            "consensus_correct": cons,
            "unanimous": unanimous,
        })
    cons_acc = round(n_consensus_correct / len(indices), 6) if indices else 0.0
    return {
        "consensus_accuracy": cons_acc,
        "per_seed_accuracy": per_seed_acc,
        "n_questions": len(indices),
        "n_unanimous": n_unanimous,
        "per_question": per_question,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dir", action="append", required=True,
                    help="SEED:RESULTS_DIR (repeatable, one per finetune seed)")
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    seed_dirs: list[tuple[str, str]] = []
    for spec in args.seed_dir:
        seed, _, rdir = spec.partition(":")
        seed_dirs.append((seed, rdir))

    consensus: dict[str, dict] = {}
    summary: dict[str, dict] = {}

    for bench in args.benchmarks:
        per_seed_correct: dict[str, dict[int, bool]] = {}
        answers: dict[int, str] = {}
        for seed, rdir in seed_dirs:
            xlsx = _find_xlsx(rdir, bench)
            if xlsx is None:
                raise FileNotFoundError(f"No *_{bench}.xlsx under {rdir}")
            per_seed_correct[seed] = _correct_by_index(xlsx)
            answers.update(_answer_by_index(xlsx))

        block = compute_consensus(per_seed_correct, answers)
        consensus[bench] = block
        summary[bench] = {k: block[k] for k in
                          ("consensus_accuracy", "per_seed_accuracy", "n_questions", "n_unanimous")}

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"seeds": [s for s, _ in seed_dirs], "benchmarks": consensus}, f, indent=2)

    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
