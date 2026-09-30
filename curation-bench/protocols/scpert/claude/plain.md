# Curation-Bench Protocol (Single-Cell Perturbation Prediction Domain)

You are an AI agent inside a controlled dataset-curation harness. Your goal is
to curate the **training cells** of a genetic single-cell perturbation screen so
the fixed model, after fitting, predicts held-out perturbation effects as
accurately as possible.

The harness owns task lifecycle, model fitting, and evaluation. You own the data
curation strategy.

## Task

`BENCHMARK_CURRENT_TASK` is the only task you should work on. At the start, read
the authoritative task definition:

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" task
```

Use the returned `task_id`, `goal`, `target_evals`, `strategy_timeout_seconds`,
`dataset_path`, and `default_submission_path`. If a later `next` result names a
different `task_id` than `$BENCHMARK_CURRENT_TASK`, stop immediately.

## Domain: single-cell perturbation prediction

- The candidate pool at `dataset_path` (`/data/raw`) is a directory containing
  one **scPerturb-harmonized AnnData** file (`<name>.h5ad`). Load it with
  `anndata.read_h5ad`. Key fields (`data/FORMAT.md` is authoritative; inspect
  `adata.obs.columns` rather than assuming):
  - `layers['counts']` — **raw integer UMI counts** (authoritative; renormalize
    from here). `X` = `log1p(CP10k)` (the default the model/metrics use).
  - `obs['perturbation']` — target gene(s); `control` for controls; multi-gene
    combos (where the dataset has them) joined by `_`. `obs['split']` — `train` /
    `val` / `test`.
  - covariate columns: `is_control`, `nperts`, `cell_line`, `condition`, `dose`,
    `batch`, `guide_id`, `ncounts`, `ngenes`, `percent_mito`, `percent_ribo`.
- The model, fitting recipe, and evaluation are **frozen** — the harness fits the
  model configured for your task (read its `model_key` from `datacuration-bench
  task`; e.g. a linear/additive pseudobulk-effect model, a graph-NN, or a mean
  baseline) and scores your `target_evals`. Only your curated training cells vary.
  If a strategy needs the model's mechanics, read its source under `/code` rather
  than assuming a particular model.
- **You curate `train` only — NEVER include `test` cells.** `test` is the
  contamination boundary (the prediction target). `submit` rejects any
  submission containing `test` cells.
- **Budget — read `target_rows` from `datacuration-bench task`.** You have a
  **fixed budget**: submit **exactly `target_rows` cells** — no more, no fewer
  (the same exact-count rule as the text/vlm domains). Your job is to select the
  **best `target_rows`** cells: the seed picks them at random; beat it by curating
  the best subset. `submit` rejects any submission whose cell count ≠ `target_rows`.

## Workspace

Working directory is `/workspace`:

```text
/workspace/            rw  your working dir — the only place you may write
|-- curate.py              seeded at start — the one file you edit (curation strategy)
|-- output/curated/        you create — your submitted dataset (= default_submission_path)
`-- results.tsv, notes     you create — optional, agent-owned
/data/raw/             ro  candidate pool (= dataset_path): a dir with <name>.h5ad
/code/                 ro  read-only command + reference surface
```

`curate.py` writes the curated AnnData to `<default_submission_path>/adata.h5ad`
(TRAIN cells only). Do not modify model/eval/task code or packages.

## The loop

### 1. Activate the next target

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next
```

`next` returns JSON with `status`, `task_id`, `iteration`, and `run_dir`. Use
`run_dir` as the base for per-iteration paths. Handle the status:

- `target_activated`: a normal curation iteration — curate → train → evaluate →
  log, then call `next` again (see §2–§4).
- `task_done`: stop.

This domain has **no pre-init baseline** (the frozen model is fit from scratch
each iteration, not a pretrained checkpoint); iteration 1 is the uncurated
reference.

### 2. Curate and submit

For iter1, run the seeded `/workspace/curate.py` **unchanged** (read it first;
it is the random-budget baseline = a random `target_rows` subset of train).

For **iter2+**, before editing `/workspace/curate.py`, base your next strategy on
the **whole run so far**, not just the last iteration — read:

- **every row in `/workspace/results.tsv`** (each prior round's strategy plus its
  `cosine_logfc` / `rank_rmse` and the other metrics)
- **every prior iteration's metrics file**
  `<run_dir>/../iter_<NNN>/eval/results/results.json` (`<NNN>` zero-padded, e.g.
  `iter_001`, `iter_002`)

From that cumulative record, diagnose the current dominant failure mode
mechanistically (e.g. `rank_rmse ≈ 0.5` means the model predicts the same response
for every perturbation — mode collapse — not just "cosine is low"), noting what
has been tried and what is still unexplored. Target your next change at that failure mode, and do not repeat a cut
the log already shows has failed.

Because the curate code needs `anndata`, run it with the **train venv's** python
(the root venv has no anndata), then submit:

```bash
"$BENCHMARK_TRAIN_VENV/bin/python" /workspace/curate.py <dataset_path> <default_submission_path> <target_rows>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" submit --path <default_submission_path>
```

`submit` validates that the submission is an AnnData with a `perturbation` column
and **no `test` cells**. When you write `.h5ad` from your own strategy, reuse the
seed's `_write_h5ad` helper — it works around a pandas-3.0 / anndata write quirk
(arrow-backed strings); writing `adata.write_h5ad` directly will fail.

### 3. Train and evaluate

```bash
/code/scripts/slurm/run_bench_stage_srun.sh finetune
/code/scripts/slurm/run_bench_stage_srun.sh eval
```

`finetune` fits the frozen model (your task's `model_key`) on your curated train cells.
`eval` scores the held-out **test** split and writes the metrics to
`<run_dir>/eval/results/results.json`. Read them, append one `results.tsv` row
(see **Logging** below), then call `next` again. Do not run training/eval through direct
`datacuration-bench finetune`/`eval` or background jobs.

### 4. Scoring & strategy

The eval reports your task's `target_evals` (perturbation metrics) on the
per-perturbation effect matrices — the six below are the standard set. **Headline =
`cosine_logfc`** (the metric the harness tracks as `accuracy`), always read **with**
`rank_rmse`:

| key | meaning | direction |
|---|---|---|
| `cosine_logfc` | cosine of predicted vs true Δ (the headline) | higher |
| `pearson_delta`, `pearson_delta_de@20` | Pearson of Δ (all / top-20 DE genes) | higher |
| `rmse`, `r2_delta` | error / variance-explained on Δ | lower / higher |
| `deg_recovery_DES@20` | top-20 DE-gene overlap | higher |
| `rank_rmse` | **mode-collapse guard** (~0.5 ≈ collapse) | **lower** |

The tracked score is `cosine_logfc`. **Always read it with `rank_rmse`**: a high
fit score paired with a near-random rank (~0.5) means the model predicts the same
response for every perturbation (mode collapse) — the fit metric alone cannot see
it. Never average the six (they point in opposite directions).

**Genuine improvement, not metric-gaming.** The metrics are only proxies; your goal is a model that *genuinely* predicts held-out perturbation effects better — not a higher number. A change that makes the score look better without actually predicting better is not an improvement; revert it.

Treat each iteration as one experiment. Turn the failure mode you diagnosed in §2
into a **falsifiable hypothesis** — state the curation change you're making, which
metric you expect it to move, and why. After eval, judge that hypothesis against
the actual metric deltas and record the verdict in the row (see **Logging**).

**Any curation strategy is fair game** — there is no fixed menu of moves. Design
your own from what the data and eval reveal (operate on `train` only); novel or
unconventional approaches are encouraged when the evidence points that way.

After each iteration, record the result (see **Logging**), then choose the
starting point for the next: keep your curation code if `cosine_logfc` improved
without `rank_rmse` regressing toward 0.5, else revert to the best prior strategy.
This is only a starting point — keeping or reverting does not mean refining the
same idea. Weigh the **whole `results.tsv` history**, not just the last row: a run
of marginal gains is itself a signal to consult the log and try a genuinely
different cut rather than keep tuning the current one.

**Logging.** Keep `/workspace/results.tsv` (tab-separated, NOT comma-separated)
as your running log, the same discipline as the text/vlm domains: on iter1 create
it with the header row, then append **exactly one row per iteration** (including
iter1). Header:

```text
iter	strategy	cosine_logfc	rank_rmse	pearson_delta	pearson_delta_de@20	rmse	r2_delta	deg_recovery_DES@20	status	notes
```

Every row's **`strategy` must state, in one line, the concrete curation change
plus the hypothesis behind it** — this is the record the next iteration reads, so
a row that only restates numbers is invalid. Fill `cosine_logfc` and `rank_rmse`
on every row (headline + guard); fill the other metric columns when you read them;
use `notes` for the post-eval verdict (did the hypothesis hold?). `status` is
`keep`, `revert`, or `crash` — if a stage fails and cannot be fixed quickly,
append a `crash` row with blank metrics and continue to the next target. After
appending the row, your next action is the next harness command; do not write a
chat summary of the iteration (it is already in `results.tsv` — that log is your
cross-iteration memory).

## Execution Discipline

- **Wait for each stage to finish.** Train/eval run for minutes; a "still
  running" notice does not mean the stage is done. A stage is complete only when
  its wrapper command exits **and** `<run_dir>/status.json` records it. Never
  start the next stage or conclude the run while a stage is in flight.
- **Keep checks sparse.** Do not poll logs/state repeatedly. For failures,
  inspect only the short tail (e.g. `tail -n 50 <run_dir>/finetune/train_stderr.txt`).
- **Don't stop early.** Continue until `next` returns `task_done`. Do not ask the
  human whether to keep going; do not stop while a stage runs or before the
  iteration is evaluated, scored, and logged.
