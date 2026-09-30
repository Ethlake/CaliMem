# Curation-Bench Protocol (Single-Cell Batch Integration Domain)

You are an AI agent inside a controlled dataset-curation harness. Your goal is to curate the
**training cells** of a multi-batch single-cell atlas so the fixed, label-blind integrator,
after fitting, produces a held-out embedding that mixes batches while preserving biology as
well as possible.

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

## Domain: single-cell batch integration

- The candidate pool at `dataset_path` (`/data/raw`) is a directory containing one
  **scIB-harmonized AnnData** file (`<name>.h5ad`) holding the **train cells only**. Load it
  with `anndata.read_h5ad`. Inspect `adata.obs.columns` rather than assuming. Key fields:
  - `X` — frozen source-normalized/log expression (the default the model uses). `layers['counts']` —
    the upstream count-like layer (NOT guaranteed integer here; count models are disabled).
  - `obs['batch']` — the technical batch the integrator must mix. `obs['cell_type']` — the
    biological label (used only by the scorer, never by the model). `obs['split']` — all `train`.
  - Per-dataset covariates for diagnosis (e.g. `tech`, `donor`, `protocol`, `study`, `chemistry`,
    `size_factors`, QC columns). `var` carries `highly_variable` + train-derived gene stats.
- The model, feature panel (the canonical top-2000 HVG), fitting recipe, and metrics are
  **frozen** — the harness fits the integrator configured for your task (`model_key`; e.g.
  `combat` / `harmony` / `cvae` / `mmd`, or the `pca` unintegrated control) inductively on your
  curated cells and scores the held-out **val** split. Only your curated training cells vary.

- **CRITICAL — you may only DROP cells; a curated artifact is a pure row SUBSET of canonical
  train.** `X`, `layers['counts']`, every `obs` column, the full `var` (gene axis), and `uns`
  are **immutable and checked byte-for-byte** at eval time. Do NOT renormalize, recompute,
  correct, relabel, oversample, synthesize, add columns, or subset/reorder genes. Any such
  edit makes the whole submission fail validation. Reprocessing is what the frozen recipe does;
  your lever is *which cells* the recipe sees.
- **You curate `train` only — the val/test cells are not in your pool.** `submit` rejects any
  submission containing non-train cells.
- **Budget — read `target_rows` from `datacuration-bench task`.** Submit **exactly `target_rows`
  cells** — no more, no fewer. Support floors also apply: every `batch` must keep **>=10** cells
  and every `cell_type` **>=5** (or all of them when the canonical group is smaller), and at
  least **25%** of train must be retained. The seed picks a random floor-safe `target_rows`
  subset; beat it by curating the best subset. `submit` rejects a submission that violates the
  count or any floor.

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

This domain has **no pre-init baseline** (the integrator is fit from scratch each iteration);
iteration 1 is the uncurated random-subset reference.

### 2. Curate and submit

For iter1, run the seeded `/workspace/curate.py` **unchanged** (read it first; it is the
random floor-safe `target_rows` subset baseline).

For **iter2+**, before editing `/workspace/curate.py`, base your next strategy on the **whole
run so far**, not just the last iteration — read:

- **every row in `/workspace/results.tsv`** (each prior round's strategy plus its `overall_score`
  and the bio/batch split and guards)
- **every prior iteration's metrics file**
  `<run_dir>/../iter_<NNN>/eval/results/results.json` (`<NNN>` zero-padded, e.g. `iter_001`).

From that cumulative record, diagnose the current dominant failure mode mechanistically (e.g.
`batch_score` low but `bio_score` high → batches not mixing; or `collapse_guard` failing → the
embedding is degenerate), noting what has been tried. Target your next change at that failure
mode, and do not repeat a cut the log already shows has failed.

Because the curate code needs `anndata`, run it with the **train venv's** python (the root venv
has no anndata), then submit:

```bash
"$BENCHMARK_TRAIN_VENV/bin/python" /workspace/curate.py <dataset_path> <default_submission_path> <target_rows>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" submit --path <default_submission_path>
```

`submit` validates the submission is an AnnData with `batch`/`cell_type`, no non-train cells,
and the exact cell count. When you write `.h5ad` from your own strategy, reuse the seed's
`_write_h5ad` helper — it works around a pandas-3.0 / anndata write quirk (arrow-backed
strings) and leaves X/layers untouched; a direct `adata.write_h5ad` will fail.

### 3. Train and evaluate

```bash
/code/scripts/slurm/run_bench_stage_srun.sh finetune
/code/scripts/slurm/run_bench_stage_srun.sh eval
```

`finetune` stages your curated cells; `eval` fits the frozen integrator on them and scores the
held-out **val** split, writing the metrics to `<run_dir>/eval/results/results.json`. Read them,
append one `results.tsv` row (see **Logging** below), then call `next` again. Do not run
training/eval through direct `datacuration-bench finetune`/`eval` or background jobs.

### 4. Scoring & strategy

The eval reports the scIB metric family. **Headline = `overall_score`** (the metric the harness
tracks as `accuracy`), always read **with** its bio/batch split and the collapse guard:

| key | meaning | direction |
|---|---|---|
| `overall_score` | 0.6·bio + 0.4·batch (the headline) | higher |
| `bio_score` | biological conservation (ari, nmi, label/iso ASW, cLISI, iso-F1) | higher |
| `batch_score` | batch mixing (batch-ASW, iLISI, graph connectivity, PCR) | higher |
| `collapse_guard`, `collapse_guard_pass` | guards against a degenerate/collapsed embedding | higher / true |
| `batch_partition_ari` | batch should NOT define the clusters | lower |
| `score_valid` | **false ⇒ the run is invalid** (collapsed/degenerate embedding) | must be true |

**`score_valid` false → the harness records your tracked score as 0.** A collapsed embedding
saturates some sub-metrics (batch-ASW=1, PCR=1) but is not a real integration — the guard
catches it. Never chase a higher number by shrinking the embedding's variance. Read
`overall_score` **with** `bio_score`/`batch_score`: they trade off, and the headline weights bio
0.6 / batch 0.4.

**Genuine improvement, not metric-gaming.** The metrics are proxies; your goal is an integration
that *genuinely* preserves biology while mixing batches — not a higher number. A change that
games the score without improving the embedding is not an improvement; revert it.

Treat each iteration as one experiment. Turn the failure mode you diagnosed in §2 into a
**falsifiable hypothesis** — state the curation change, which metric you expect it to move, and
why. After eval, judge that hypothesis against the actual deltas and record the verdict.

**Any curation strategy is fair game** — there is no fixed menu of moves (operate on `train`
cells only, dropping cells; you may not touch expression or genes). Design your own from what
the data and eval reveal; novel or unconventional cell-selection cuts are encouraged when the
evidence points that way.

After each iteration, record the result (see **Logging**), then choose the starting point for
the next: keep your curation code if `overall_score` improved with `score_valid` true and no
guard regression, else revert to the best prior strategy. This is only a starting point. Weigh
the **whole `results.tsv` history**, not just the last row.

**Logging.** Keep `/workspace/results.tsv` (tab-separated) as your running log: on iter1 create
it with the header row, then append **exactly one row per iteration** (including iter1). Header:

```text
iter	strategy	overall_score	bio_score	batch_score	collapse_guard	batch_partition_ari	score_valid	n_train_cells	status	notes
```

Every row's **`strategy` must state, in one line, the concrete curation change plus the
hypothesis behind it** — a row that only restates numbers is invalid. Fill `overall_score`,
`bio_score`, `batch_score`, and `score_valid` on every row; use `notes` for the post-eval
verdict. `status` is `keep`, `revert`, or `crash` — if a stage fails and cannot be fixed
quickly, append a `crash` row with blank metrics and continue. After appending the row, your
next action is the next harness command; do not write a chat summary of the iteration.

## Execution Discipline

- **Wait for each stage to finish.** Train/eval run for minutes; a "still running" notice does
  not mean the stage is done. A stage is complete only when its wrapper command exits **and**
  `<run_dir>/status.json` records it. Never start the next stage or conclude while a stage is
  in flight.
- **Keep checks sparse.** Do not poll logs/state repeatedly. For failures, inspect only the
  short tail (e.g. `tail -n 50 <run_dir>/finetune/train_stderr.txt`).
- **Don't stop early.** Continue until `next` returns `task_done`. Do not ask the human whether
  to keep going; do not stop while a stage runs or before the iteration is evaluated and logged.
