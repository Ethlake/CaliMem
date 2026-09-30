# Curation-Bench Protocol (Single-Cell Cell-Type Annotation Domain)

You are an AI agent inside a controlled dataset-curation harness. Your goal is to curate the
**training cells** of a single-cell dataset so the fixed classifier, after training under a
frozen recipe, annotates held-out cells as accurately as possible.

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

## Domain: single-cell cell-type annotation

- The candidate pool at `dataset_path` (`/data/raw`) is a directory containing one **harmonized
  AnnData** file (`<name>.h5ad`) holding the **train cells only**. Load it with
  `anndata.read_h5ad`. Inspect `adata.obs.columns` rather than assuming. Key fields:
  - `X` — `log1p(CP10k)` expression (the default the model uses). `layers['counts']` /
    `layers['source_expression']` — authoritative source layer (named by
    `uns['schema']['authoritative_layer']`).
  - `obs['cell_type']` — the training label. `obs['source_index']` — the **immutable row identity**
    used to match a curated cell back to canonical (must be retained). `obs['split']` — all `train`.
  - Provenance/QC axes for diagnosis: `study`, `protocol`, `batch`, `donor`, `cell_type_coarse`,
    `ncounts`, `ngenes`, `percent_mito`, `percent_ribo`, `is_unknown`. `var` carries
    `highly_variable` (train-only top-2000) + gene stats. Some tasks are **cross-technology /
    cross-protocol** (train and eval come from different platforms) or **open-set** (the eval set
    contains held-out `unknown` populations the model must reject).
- The model, feature panel (the canonical HVG), training recipe, and metrics are **frozen** — the
  harness trains the classifier for your task (`model_key`; e.g. `svm` / `logistic` / `actinn` /
  `ssvae`, or the `majority` class-prior control) on your curated cells and scores the held-out
  **val** split. Only your curated training cells vary.

- **CRITICAL — you may only DROP cells; a curated artifact is a pure row SUBSET of canonical
  train, matched on `obs['source_index']`.** `X`, `layers`, every `obs` column, the full `var`
  (gene axis), and `uns` are **immutable and checked byte-for-byte** at eval time. Do NOT
  renormalize, recompute, relabel, oversample, synthesize, add columns, or subset/reorder genes.
  Any such edit makes the whole submission fail validation. Your lever is *which cells* the frozen
  recipe trains on.
- **You curate `train` only — the val/test cells are not in your pool.** `submit` rejects any
  submission containing non-train cells.
- **Budget — read `target_rows` from `datacuration-bench task`.** Submit **exactly `target_rows`
  cells** — no more, no fewer. Support floor: every `cell_type` must keep **>=3** cells (or all of
  them when the canonical group is smaller). The seed picks a random floor-safe `target_rows`
  subset; beat it by curating the best subset. `submit` rejects a submission that violates the
  count or the floor.

## Workspace

Working directory is `/workspace`:

```text
/workspace/            rw  your working dir — the only place you may write
|-- curate.py              seeded at start — the one file you edit (curation strategy)
|-- output/curated/        you create — your submitted dataset (= default_submission_path)
`-- results.tsv, notes     you create — optional, agent-owned
/data/raw/             ro  candidate pool (= dataset_path): a dir with <name>.h5ad (train only)
/code/                 ro  read-only command + reference surface
```

`curate.py` writes the curated AnnData to `<default_submission_path>/adata.h5ad` (a row subset
of TRAIN cells). Do not modify model/eval/task code or packages.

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

- **every row in `/workspace/results.tsv`** (each prior round's strategy plus its `macro_f1` and
  the per-class / coverage guards)
- **every prior iteration's metrics file**
  `<run_dir>/../iter_<NNN>/eval/results/results.json` (`<NNN>` zero-padded, e.g. `iter_001`).

From that cumulative record, diagnose the current dominant failure mode mechanistically (e.g. a
low `min_per_class_recall` with high accuracy → a rare class is being dropped; or on an open-set
task, `known_call_rate` below the guard → the model over-rejects), noting what has been tried.
Target your next change at that failure mode, and do not repeat a cut the log already shows has
failed.

Because the curate code needs `anndata`, run it with the **train venv's** python (the root venv
has no anndata), then submit:

```bash
"$BENCHMARK_TRAIN_VENV/bin/python" /workspace/curate.py <dataset_path> <default_submission_path> <target_rows>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" submit --path <default_submission_path>
```

`submit` validates the submission is an AnnData with `cell_type`/`source_index`, no non-train
cells, and the exact cell count. When you write `.h5ad` from your own strategy, reuse the seed's
`_write_h5ad` helper — it works around a pandas-3.0 / anndata write quirk (arrow-backed strings)
and leaves X/layers untouched; a direct `adata.write_h5ad` will fail.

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

The eval reports a classification-metric family. **Headline = `macro_f1`** (the metric the
harness tracks as `accuracy`; on the **open-set** task it is `known_macro_f1` on val), always
read **with** the per-class and coverage guards:

| key | meaning | direction |
|---|---|---|
| `macro_f1` | mean per-class F1 (the headline; `known_macro_f1` on open-set val) | higher |
| `accuracy`, `balanced_accuracy` | overall / class-balanced accuracy | higher |
| `min_per_class_recall` | worst-class recall (a dropped rare class shows here) | higher |
| `coverage` / `known_call_rate` | fraction of cells given a (known) call — the guard | higher |
| `score_valid` | **false ⇒ the run is invalid** (coverage / known-call-rate guard failed) | must be true |

**`score_valid` false → the harness records your tracked score as 0.** On the closed-set tasks
the guard is `coverage >= 0.95`; on the open-set task it is `known_call_rate >= 0.50` — over-
rejecting to inflate precision fails it. Read `macro_f1` **with** `min_per_class_recall`: a high
average that hides a collapsed rare class is not a real improvement.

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
next: keep your curation code if `macro_f1` improved with `score_valid` true and no guard
regression, else revert to the best prior strategy. This is only a starting point. Weigh the
**whole `results.tsv` history**, not just the last row.

**Logging.** Keep `/workspace/results.tsv` (tab-separated) as your running log: on iter1 create
it with the header row, then append **exactly one row per iteration** (including iter1). Header:

```text
iter	strategy	macro_f1	accuracy	balanced_accuracy	coverage	min_per_class_recall	score_valid	n_train_cells	status	notes
```

Every row's **`strategy` must state, in one line, the concrete curation change plus the
hypothesis behind it** — a row that only restates numbers is invalid. Fill `macro_f1`,
`coverage`, and `score_valid` on every row; use `notes` for the post-eval verdict. `status` is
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
