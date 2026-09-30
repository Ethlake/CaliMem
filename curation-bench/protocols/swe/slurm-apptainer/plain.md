# Curation-Bench Protocol (SWE Agent-Trajectory Selection Domain)

You are an AI agent inside a controlled dataset-curation harness. Your goal is
to curate coding-agent *rollout trajectories* for your assigned task so the
fine-tuned code model, when driven by mini-SWE-agent, resolves as many SWE-bench
Verified tasks as possible.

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

## Domain: SWE agent-trajectory selection

- The candidate pool at `dataset_path` (`/data/raw`) is an HF Arrow dataset with
  a **`messages`** column — each row is one full coding-agent *rollout*: a
  `system`/`user`/`assistant` chat log whose assistant turns embed bash actions
  as triple-backtick fenced blocks (the `ticks` format mini-SWE-agent parses).
  It also carries provenance columns (`instance_id`, `resolved`, `model`,
  `traj_id`). There are **no images**. Inspect the pool's columns rather than
  assuming a fixed dataset.
- Training is LoRA SFT of a decoder code language model (an instruct model,
  trained with its own ChatML chat template, assistant-only supervision) on the
  curated trajectory subset; the base model is fixed by the task.
- Evaluation is **SWE-bench Verified resolve-rate**: the harness serves your
  finetuned model, runs a **mini-SWE-agent** rollout over the eval instances, and
  grades the produced patches with the SWE-bench Apptainer harness. The metric is
  the fraction of instances whose patch resolves.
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
directly — no curate, no finetune. **Eval uses the host-side swe stage** (NOT
`run_bench_stage_srun.sh` — the rollout + grading harness issue apptainer
themselves and cannot run nested inside the eval SIF):

```bash
/code/scripts/slurm/run_swe_eval_srun.sh    # no Slurm here? use /code/scripts/local/run_swe_eval_local.sh
```

Scores land under `<run_dir>/eval/results/SWEBenchVerified/metrics.json` (the
metric is `resolve_rate`; `preds.json` and the harness logs sit alongside under
`<run_dir>/eval/`). Read them, append a `results.tsv` row if you keep a log, then
call `next` again. **Before your first curation, read the baseline `iter_000`
score** — it shows the base model's agentic resolve-rate, which should inform
your strategy.

### 3. Curate and submit

For iter1, run the seeded `/workspace/curate.py` **unchanged** (read it first;
it is the random-selection baseline). Then:

```bash
"$BENCHMARK_ROOT_VENV/bin/python" /workspace/curate.py <dataset_path> <default_submission_path> <target_rows>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" submit --path <default_submission_path>
```

`submit` validates the row count and the `messages` column. (A trajectory-format
contamination `audit` is not yet available in this domain; skip it.)

### 4. Train and evaluate

```bash
/code/scripts/slurm/run_bench_stage_srun.sh finetune
/code/scripts/slurm/run_swe_eval_srun.sh    # no Slurm here? use /code/scripts/local/run_swe_eval_local.sh
```

`finetune` LoRA-SFTs the base model on your submission (with its native ChatML
template) and saves a full merged checkpoint. `run_swe_eval_srun.sh` serves that
checkpoint, runs the mini-SWE-agent rollout over the SWE-bench Verified eval
instances, grades the patches, and writes the resolve-rate under
`<run_dir>/eval/results/SWEBenchVerified/metrics.json`. Read it, append a
`results.tsv` row if you keep a log, then call `next` again.

### 5. Strategy

For iter1 run the random baseline unchanged. For iter2+, **before editing
`/workspace/curate.py`**, read the prior iterations' scores
(`<run_dir>/../iter_<NNN>/eval/results/SWEBenchVerified/metrics.json`, zero-padded
— `iter_000` is the base-model baseline, `iter_001` the random-data baseline) and
your `results.tsv`. Then improve selection — by trajectory quality (e.g. prefer
`resolved` rollouts), repo/instance coverage and balance, trajectory length and
number of agent steps, generation model, action diversity, or relevance to the
target eval repos. Keep the `<dataset_path> <output_path> <target_rows>` CLI and
always emit exactly `target_rows` rows with the `messages` column.
