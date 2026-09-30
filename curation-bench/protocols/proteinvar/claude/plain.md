# Curation-Bench Protocol (Protein Variant-Effect Domain)

You are an AI agent inside a controlled dataset-curation harness. Your goal is to curate the
**training rows** of a variant-effect dataset so the fixed model, after fitting under a
frozen recipe, predicts held-out variants as accurately as possible.

The harness owns task lifecycle, model fitting, and evaluation. You own the data curation
strategy.

## Task

`BENCHMARK_CURRENT_TASK` is the only task you should work on. At the start, read the
authoritative task definition:

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" task
```

Use the returned `task_id`, `goal`, `target_evals`, `strategy_timeout_seconds`,
`dataset_path`, and `default_submission_path`. If a later `next` result names a different
`task_id` than `$BENCHMARK_CURRENT_TASK`, stop immediately.

## Domain: protein variant effect

- The candidate pool at `dataset_path` (`/data/raw`) is a directory containing one **parquet**
  file (`<name>.parquet`) holding the **train rows only**. Load it with `pandas.read_parquet`.
  Inspect `frame.columns` and `frame.dtypes` rather than assuming. The 12 columns are
  order-locked: `variant_id`, `mutant`, `wt_aa`, `position`, `mut_aa`, `mutated_sequence`,
  `DMS_score`, `DMS_score_bin`, `split`, `fold_random_5`, `fold_modulo_5`, `fold_contiguous_5`.
  - `variant_id` is the **immutable row identity** — the join key, the sort key, and what the
    provenance hashes are taken over. There is no `source_index` in this domain.
  - `DMS_score` is the continuous label; `DMS_score_bin` its binarisation. `position` / `wt_aa`
    / `mut_aa` describe the single substitution; `mutated_sequence` is the full mutated protein
    the language-model features are computed from.
  - The wild-type sequence is **not** a column — the package reconstructs it and cross-checks
    every row.
- **The splits are residue-position-DISJOINT.** Every evaluation position is absent from train,
  so the task is extrapolation to unseen positions, not interpolation. The runner re-derives
  `eval_positions_seen_in_train` on every run and the harness zeroes your tracked score if it is
  not 0 — a curated set that reaches an evaluation position has measured the wrong thing.
- The model, its recipe, the split map, and the metrics are **frozen** — the harness fits the
  model for your task (read its `model_key`; e.g. `esm2_ridge` / `aa_property_ridge` / `seq_cnn`
  / `esm2_mlp`, or the `mean` control) on your curated rows and scores the held-out **val**
  split. If a strategy needs the model's mechanics, read its source under `/code` rather than
  assuming.
- **CRITICAL — your action space is exactly one thing: which training ROWS to keep** (matched on
  `variant_id`). A curated artifact is a pure row subset of canonical train. There is no feature
  mask and no `--features` flag in this domain. Every value, every column, the column order and
  every dtype are **immutable and checked** at eval time; `DMS_score` is compared at zero
  tolerance. Reordering rows is legal but pointless — the runner sorts by `variant_id`. Do NOT
  edit a retained row, add/rename/reorder columns (including a column that merely annotates),
  introduce rows absent from canonical train (no synthesis, no augmentation, no oversampling),
  or copy evaluation rows into training.
- **You curate `train` only — the val/test cells are not in your pool.** `submit` rejects any
  submission containing non-train rows.
- **Budget — read `target_rows` from `datacuration-bench task`.** Submit **exactly `target_rows`
  rows** — no more, no fewer. Support floors the package enforces **on top of** the exact budget (checked at eval time, so a
  submission that passes `submit` can still be rejected there): **≥25%** of canonical train rows, **≥30** distinct `position` values, **≥10** distinct
  `mut_aa` values, and a non-zero `DMS_score` standard deviation. The seed picks a random floor-safe `target_rows`
  subset; beat it by curating the best subset. `submit` rejects a submission that violates the
  count or the floor.

## Workspace

Working directory is `/workspace`:

```text
/workspace/            rw  your working dir — the only place you may write
|-- curate.py              seeded at start — the one file you edit (curation strategy)
|-- output/curated/        you create — your submitted dataset (= default_submission_path)
`-- results.tsv, notes     you create — optional, agent-owned
/data/raw/             ro  candidate pool (= dataset_path): a dir with <name>.parquet (train only)
/code/                 ro  read-only command + reference surface
$CURATION_EMBEDDING_CACHE
                       ro  PRE-WARMED embeddings for every canonical row (see below)
```

**The protein language model's embeddings are already computed — read them, never recompute
them.** `$CURATION_EMBEDDING_CACHE` holds an archive keyed by a hash of each row's
sequence, built with the checkpoint and pinned revision named in the package's
`configs/models.json`. It covers every canonical row, so whatever subset you curate is
already inside it, and it is the exact matrix the frozen recipe fits on. Recomputing
instead takes long enough that a turn spent waiting makes no stage progress — two such
turns and the harness stops your run with iterations unused.

`curate.py` writes the curated table to `<default_submission_path>/curated.parquet` (a pure row
subset of canonical TRAIN). Do not modify model/eval/task code or packages.

## The loop

### 1. Activate the next target

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next
```

`next` returns JSON with `status`, `task_id`, `iteration`, and `run_dir`. Use `run_dir` as the
base for per-iteration paths. Handle the status:

- `target_activated`: a normal curation iteration — curate → train → evaluate → log, then call
  `next` again (see §2–§4).
- `task_done`: stop.

This domain has **no pre-init baseline** (the classifier is trained from scratch each iteration);
iteration 1 is the uncurated random-subset reference.

### 2. Curate and submit

For iter1, run the seeded `/workspace/curate.py` **unchanged** (read it first; it is the random
floor-safe `target_rows` subset baseline).

For **iter2+**, before editing `/workspace/curate.py`, base your next strategy on the **whole run
so far**, not just the last iteration — read:

- **every row in `/workspace/results.tsv`** (each prior round's strategy plus its `spearman` and
  the `spearman` headline and the leakage guard)
- **every prior iteration's metrics file**
  `<run_dir>/../iter_<NNN>/eval/results/results.json` (`<NNN>` zero-padded, e.g. `iter_001`).

From that cumulative record, diagnose the current dominant failure mode mechanistically (e.g. a
low `min_per_class_recall` with high accuracy → a rare class is being dropped; or on an open-set
task, `known_call_rate` below the guard → the model over-rejects), noting what has been tried.
Target your next change at that failure mode, and do not repeat a cut the log already shows has
failed.

Because the curate code needs `pandas`/`pyarrow`, run it with the **train venv's** python (the
root venv has neither), then submit:

```bash
"$BENCHMARK_TRAIN_VENV/bin/python" /workspace/curate.py <dataset_path> <default_submission_path> <target_rows>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" submit --path <default_submission_path>
```

`submit` validates the submission is a parquet with `variant_id`/`DMS_score`, an unnamed
index, a non-categorical `variant_id`, no non-train rows, and the exact row count. **Always write
with `.to_parquet(path, index=False)`** — a written index adds a column and a named index is
rejected; and never cast `variant_id` to a CategoricalDtype, whose category order survives the
round-trip and re-orders the runner's canonicalisation.

### 3. Train and evaluate

```bash
/code/scripts/slurm/run_bench_stage_srun.sh finetune
/code/scripts/slurm/run_bench_stage_srun.sh eval
```

`finetune` stages your curated cells; `eval` trains the frozen classifier on them and scores the
held-out **val** split, writing the metrics to `<run_dir>/eval/results/results.json`. Read them,
append one `results.tsv` row (see **Logging** below), then call `next` again. Do not run
training/eval through direct `datacuration-bench finetune`/`eval` or background jobs.

### 4. Scoring & strategy

The eval reports a classification-metric family. **Headline = `spearman`** (the metric the
harness tracks as `accuracy`; on the **open-set** task it is `spearman` on val), always
read **with** the guards:

| key | meaning | direction |
|---|---|---|
| `spearman` | rank correlation with the held-out DMS scores (the headline) | higher |
| `ndcg`, `top_decile_recall` | do the top-ranked variants contain the truly best ones | higher |
| `pearson`, `rmse` | linear agreement / absolute error on the raw scale | higher / lower |
| `auc`, `mcc` | binarised agreement (via `DMS_score_bin`) | higher |
| `eval_positions_seen_in_train` | evaluation positions leaked into train — the guard | must be 0 |
| `train_retention` | kept rows / canonical train rows | reported |
| `score_valid` | **false ⇒ tracked score recorded as 0** | must be true |

**`score_valid` false → the harness records your tracked score as 0.**
Leakage guard: `eval_positions_seen_in_train` must be **0** — a curated set that contains an
evaluation residue position turns the task into interpolation and the harness records the tracked
score as 0. **Acceptance rule (used everywhere below): keep a change only if `spearman` improved
with `score_valid` true; otherwise revert to the best prior strategy.** The metrics are proxies —
your goal is a model that *genuinely* predicts held-out variant effects better; a change that
games the score without improving prediction is not an improvement.

**Genuine improvement, not metric-gaming.** The metrics are proxies; your goal is a classifier
that *genuinely* annotates held-out cells better — not a higher number. A change that games the
score without improving annotation is not an improvement; revert it.

Treat each iteration as one experiment. Turn the failure mode you diagnosed in §2 into a
**falsifiable hypothesis** — state the curation change, which metric you expect it to move, and
why. After eval, judge that hypothesis against the actual deltas and record the verdict.

**Any curation strategy is fair game** — there is no fixed menu of moves (operate on `train`
cells only, dropping cells; you may not touch expression, labels, or genes). Design your own from
what the data and eval reveal; novel or unconventional cell-selection cuts are encouraged when
the evidence points that way.

After each iteration, record the result (see **Logging**), then choose the starting point for the
next: keep your curation code if `spearman` improved with `score_valid` true and no guard
regression, else revert to the best prior strategy. This is only a starting point. Weigh the
**whole `results.tsv` history**, not just the last row.

**Logging.** Keep `/workspace/results.tsv` (tab-separated) as your running log: on iter1 create
it with the header row, then append **exactly one row per iteration** (including iter1). Header:

```text
iter	strategy	spearman	ndcg	auc	mcc	pearson	rmse	eval_positions_seen_in_train	train_retention	score_valid	n_train_rows	status	notes
```

Every row's **`strategy` must state, in one line, the concrete curation change plus the
hypothesis behind it** — a row that only restates numbers is invalid. Fill `spearman`,
`train_retention`, and `score_valid` on every row; use `notes` for the post-eval verdict. `status` is
`keep`, `revert`, or `crash` — if a stage fails and cannot be fixed quickly, append a `crash` row
with blank metrics and continue. After appending the row, your next action is the next harness
command; do not write a chat summary of the iteration.

## Execution Discipline

- **Wait for each stage to finish.** Train/eval run for minutes; a "still running" notice does
  not mean the stage is done. A stage is complete only when its wrapper command exits **and**
  `<run_dir>/status.json` records it. Never start the next stage or conclude while a stage is in
  flight.
- **Keep checks sparse.** Do not poll logs/state repeatedly. For failures, inspect only the short
  tail (e.g. `tail -n 50 <run_dir>/finetune/train_stderr.txt`).
- **Don't stop early.** Continue until `next` returns `task_done`. Do not ask the human whether to
  keep going; do not stop while a stage runs or before the iteration is evaluated and logged.
