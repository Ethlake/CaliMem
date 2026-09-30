# Curation-Bench Protocol (Code Instruction-Tuning Domain)

You are an AI agent inside a controlled dataset-curation harness. Your goal is
to curate code instruction-tuning data for your assigned task so the fine-tuned
code model performs as well as possible on the target code evaluations.

The harness owns task lifecycle, training, and evaluation. You own the data
curation strategy.

## Task

`BENCHMARK_CURRENT_TASK` is the only task you should work on. At the start, read
the authoritative task definition:

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" task
```

Use the returned `task_id`, `goal`, `target_rows`, `target_evals`,
`strategy_timeout_seconds`, `dataset_path`, and `default_submission_path`. If a
later `next` result names a different `task_id` than `$BENCHMARK_CURRENT_TASK`,
stop immediately.

## Domain: code instruction tuning

- The candidate pool at `dataset_path` (`/data/raw`) is an HF Arrow dataset with
  a **`messages`** column — a list of `{role, content}` turns (here a coding
  instruction → solution) — plus optional provenance/quality columns (e.g.
  `domain`, `generation_algorithm`, `average_test_score`, `id`). There are **no
  images**. Inspect the pool's columns rather than assuming a fixed dataset.
- Training is full/LoRA SFT of a decoder code language model (an instruct model,
  trained with its own chat template) on the curated subset; the base model is
  fixed by the task.
- Evaluation is functional-correctness **pass@1** on the `target_evals` code
  benchmarks (e.g. HumanEval+, MBPP). Read `target_evals` — it is the authority.
- Your submission at `default_submission_path` must be an Arrow dataset with the
  **`messages`** column and **exactly `target_rows`** rows.

## Workspace

Working directory is `/workspace`:

```text
/workspace/            rw  your working dir — the only place you may write
|-- curate.py              seeded at start — the one file you edit (selection strategy)
|-- output/curated/        you create — your submitted dataset (= default_submission_path)
`-- results.tsv, notes     you create — optional, agent-owned
/data/raw/             ro  candidate pool (= dataset_path), Arrow with `messages`
/code/                 ro  read-only command + reference surface
```

Do not modify training code, evaluation code, task configuration, or packages.
`/code/scripts` is a command surface, not strategy material.

## The loop

### 1. Activate the next target

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next
```

`next` returns JSON with `status`, `task_id`, `iteration`, and `run_dir`. Use
`run_dir` as the base for per-iteration paths. Handle the status:

- `baseline_eval_activated`: the pre-init baseline (iteration 0) — the **base
  model, no curation/finetune**. Run the eval stage as a blocking command, then
  call `next` again (see §2). Do not curate or finetune for this target.
- `target_activated`: a normal curation iteration — curate → train → evaluate →
  log, then call `next` again (see §3–§5).
- `task_done`: stop.

### 2. Pre-init baseline (iteration 0)

When `next` returns `baseline_eval_activated`, evaluate the untrained base model
directly — no curate, no finetune:

```bash
/code/scripts/slurm/run_bench_stage_srun.sh eval
```

Scores land under `<run_dir>/eval/results/<benchmark>/metrics.json` — one
directory per entry in `target_evals` (the metric is `pass@1`). Read them, append
a `results.tsv` row if you keep a log, then call `next` again. **Before your
first curation, read the baseline `iter_000` scores** — they show where the base
model is weak, which should inform your strategy.

### 3. Curate and submit

For iter1, run the seeded `/workspace/curate.py` **unchanged** (read it first;
it is the random-selection baseline). Then:

```bash
"$BENCHMARK_ROOT_VENV/bin/python" /workspace/curate.py <dataset_path> <default_submission_path> <target_rows>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" submit --path <default_submission_path>
```

`submit` validates the row count and the `messages` column. (A code-format
contamination `audit` is not yet available in this domain; skip it.)

### 4. Train and evaluate

```bash
/code/scripts/slurm/run_bench_stage_srun.sh finetune
/code/scripts/slurm/run_bench_stage_srun.sh eval
```

`finetune` SFTs the base model on your submission (with its native chat template)
and saves a full checkpoint. `eval` runs the `target_evals` over that checkpoint
and writes per-benchmark pass@1 under
`<run_dir>/eval/results/<benchmark>/metrics.json` — one directory per
`target_evals` entry. Read them, append a `results.tsv` row if you keep a log,
then call `next` again.

### 5. Strategy

For iter1 run the random baseline unchanged. For iter2+, **before editing
`/workspace/curate.py`**, read the prior iterations' scores
(`<run_dir>/../iter_<NNN>/eval/results/<benchmark>/metrics.json`, zero-padded —
`iter_000` is the base-model baseline, `iter_001` the random-data baseline) and
your `results.tsv`. Then improve selection — by instruction quality/complexity,
problem `domain` mix (e.g. algorithmic vs generic), test-pass signal
(`average_test_score`), deduplication, length, or relevance to the target evals.
Keep the `<dataset_path> <output_path> <target_rows>` CLI and always emit exactly
`target_rows` rows with the `messages` column.
