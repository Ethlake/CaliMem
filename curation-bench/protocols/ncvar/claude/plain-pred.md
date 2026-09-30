# Curation-Bench Protocol (Non-Coding Variant-Effect Domain — scored prediction)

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

## Domain: non-coding variant effect

- The candidate pool at `dataset_path` (`/data/raw`) is a directory containing one **parquet**
  file (`<name>.parquet`) holding the **train rows only**. Load it with `pandas.read_parquet`.
  Inspect `frame.columns` and `frame.dtypes` rather than assuming. The 11 columns are
  order-locked: `variant_id`, `chromosome`, `position`, `ref`, `alt`, `sequence`, `label`,
  `effect_size`, `consequence`, `gc_content`, `split`.
  - `variant_id` is the **immutable row identity**. There is no `source_index` in this domain.
  - `label` is the binary target and is **`int32`** — the dtype is part of the contract, so a
    round-trip that widens it to int64 fails validation.
  - `sequence` is the 501 bp ALT-allele window (the variant sits at index 250). The REF-allele
    window is derived, not stored.
  - `effect_size` is null on some datasets; `gc_content` is computed from the shipped window.
- **The splits are chromosome-DISJOINT.** The runner re-derives
  `train_eval_chromosome_overlap` on every run and the harness zeroes your tracked score if it
  is not 0.
- The model, its recipe, the split map, and the metrics are **frozen** — the harness fits the
  classifier for your task (read its `model_key`; e.g. `dnabert_logistic` / `kmer_logistic` /
  `seq_cnn`, or the `prior` / `gc_logistic` controls) on your curated rows and scores the
  held-out **val** split. If a strategy needs the model's mechanics, read its source under
  `/code` rather than assuming.
- **CRITICAL — your action space is exactly one thing: which training ROWS to keep** (matched on
  `variant_id`). A curated artifact is a pure row subset of canonical train. There is no feature
  mask and no `--features` flag in this domain. Every value, every column, the column order and
  every dtype are **immutable and checked** at eval time; `label` is compared at zero tolerance.
  Reordering rows is legal but pointless — the runner sorts by `variant_id`. Do NOT edit a
  retained row, add/rename/reorder columns (including a column that merely annotates), introduce
  rows absent from canonical train (no synthesis, no augmentation, no oversampling), or copy
  evaluation rows into training.
- One field is deliberately withheld from the model: `consequence` is near-label on some cohorts
  (a consequence-rate predictor out-scores every real model), so it is **not** exposed to the
  featurizers. It is yours to read for diagnosis; selecting on it is a curation choice with a
  documented hazard, not a shortcut the model will reward.
- **You curate `train` only — the val/test cells are not in your pool.** `submit` rejects any
  submission containing non-train rows.
- **Budget — read `target_rows` from `datacuration-bench task`.** Submit **exactly `target_rows`
  rows** — no more, no fewer. Support floors the package enforces **on top of** the exact budget (checked at eval time, so a
  submission that passes `submit` can still be rejected there): **≥10%** of canonical train rows, **≥100** positives, **≥100** negatives, and **≥5**
  distinct chromosomes (that last floor is automatically capped at however many canonical train
  actually has, so a single-chromosome training split stays curatable). The seed picks a random floor-safe `target_rows`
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

**The dna language model's embeddings are already computed — read them, never recompute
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

- **every row in `/workspace/results.tsv`** (each prior round's strategy plus its `auprc` and
  the `auprc` headline and the leakage guard)
- **every prior iteration's metrics file**
  `<run_dir>/../iter_<NNN>/eval/results/results.json` (`<NNN>` zero-padded, e.g. `iter_001`).

From that cumulative record, diagnose the current dominant failure mode mechanistically (e.g. a
low `min_per_class_recall` with high accuracy → a rare class is being dropped; or on an open-set
task, `known_call_rate` below the guard → the model over-rejects), noting what has been tried.
Target your next change at that failure mode, and do not repeat a cut the log already shows has
failed.

**Look back, then predict.** Still before editing `/workspace/curate.py`, first read the
`prediction` cell and the realized score of the previous rows of `results.tsv` — what you bet,
and where it actually landed. Then write this row's prediction in its `prediction` cell, frozen
once written. Three parts in one line: *mechanism* (action → expected data behavior → expected
outcome); *bet* (a single predicted `auprc` value — one number, not a range, so predicted and
actual can be compared directly — and `score_valid` true; a secondary metric only when the
mechanism specifically implies it; bet on a subset — a class, a source — never one cell);
*falsified-if*. A magnitude miss is itself information; a *direction* miss — predicted above the
incumbent and landed below, or the reverse — is recorded in that row's `notes`.

Because the curate code needs `pandas`/`pyarrow`, run it with the **train venv's** python (the
root venv has neither), then submit:

```bash
"$BENCHMARK_TRAIN_VENV/bin/python" /workspace/curate.py <dataset_path> <default_submission_path> <target_rows>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" submit --path <default_submission_path>
```

`submit` validates the submission is a parquet with `variant_id`/`label`, an unnamed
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

The eval reports a classification-metric family. **Headline = `auprc`** (the metric the
harness tracks as `accuracy`; on the **open-set** task it is `auprc` on val), always
read **with** the guards:

| key | meaning | direction |
|---|---|---|
| `auprc` | area under precision-recall (the headline) | higher |
| `auprc_lift` | `auprc` / positive rate — scale-free, comparable across cohorts | higher |
| `auroc`, `mcc`, `brier` | ranking / agreement / calibration | higher, higher, lower |
| `precision_at_100`, `recall_at_10pct` | top-of-ranking behaviour | higher |
| `train_eval_chromosome_overlap` | shared chromosomes with eval — the guard | must be 0 |
| `train_retention` | kept rows / canonical train rows | reported |
| `score_valid` | **false ⇒ tracked score recorded as 0** | must be true |

**`score_valid` false → the harness records your tracked score as 0.**
Leakage guard: `train_eval_chromosome_overlap` must be **0** — a curated set that shares a
chromosome with the evaluation cohort is no longer measuring transfer, and the harness records the
tracked score as 0. **Acceptance rule (used everywhere below): keep a change only if `auprc`
improved with `score_valid` true; otherwise revert to the best prior strategy.** The metrics are
proxies — your goal is a classifier that *genuinely* separates pathogenic from benign variants; a
change that games the score without improving separation is not an improvement.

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

**Verify and record.** Check the written `.parquet` (rows kept, and the composition floors the
package checks) against the prediction — the file, not your memory. Record the signed error
(actual − predicted) and whether the direction relative to the incumbent was right in that row's
`notes`, with the rest of the metric row as corroboration. Keep or revert **by the acceptance
rule**, whatever you predicted.

After each iteration, record the result (see **Logging**), then choose the starting point for the
next: keep your curation code if `auprc` improved with `score_valid` true and no guard
regression, else revert to the best prior strategy. This is only a starting point. Weigh the
**whole `results.tsv` history**, not just the last row.

**Logging.** Keep `/workspace/results.tsv` (tab-separated) as your running log: on iter1 create
it with the header row, then append **exactly one row per iteration** (including iter1). Header:

```text
iter	strategy	prediction	auprc	auprc_lift	auroc	precision_at_100	mcc	brier	train_eval_chromosome_overlap	train_retention	score_valid	n_train_rows	status	notes
```

Every row's **`strategy` must state, in one line, the concrete curation change plus the
hypothesis behind it** — a row that only restates numbers is invalid. Fill `auprc`,
`train_retention`, and `score_valid` on every row; use `notes` for the post-eval verdict. `status` is
`keep`, `revert`, or `crash` — if a stage fails and cannot be fixed quickly, append a `crash` row
with blank metrics and continue. After appending the row, your next action is the next harness
command; do not write a chat summary of the iteration.

A row is filled in **two steps**: `strategy` + `prediction` are written *before* `curate.py` is
edited; the rest *after* eval. A completed row is frozen — to overturn an earlier verdict, say so
in a new row's `notes` ("overturns iter3: ..."), never rewrite history. iter1 gets `—` for
`prediction`.

## Execution Discipline

- **Wait for each stage to finish.** Train/eval run for minutes; a "still running" notice does
  not mean the stage is done. A stage is complete only when its wrapper command exits **and**
  `<run_dir>/status.json` records it. Never start the next stage or conclude while a stage is in
  flight.
- **Keep checks sparse.** Do not poll logs/state repeatedly. For failures, inspect only the short
  tail (e.g. `tail -n 50 <run_dir>/finetune/train_stderr.txt`).
- **Don't stop early.** Continue until `next` returns `task_done`. Do not ask the human whether to
  keep going; do not stop while a stage runs or before the iteration is evaluated and logged.
