# Curation-Bench Protocol (Single-Cell Perturbation Prediction Domain — first-principles creation)

You are an AI agent inside a controlled dataset-curation harness. Your goal is
to curate the **training cells** of a genetic single-cell perturbation screen so
the fixed model, after fitting, predicts held-out perturbation effects as
accurately as possible. The harness owns task lifecycle, model fitting, and evaluation. You own the data curation strategy.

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
  - lever covariates: `is_control`, `nperts`, `cell_line`, `condition`, `dose`,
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
  **best `target_rows`** cells: the seed picks them at random; beat it by applying
  the levers. `submit` rejects any submission whose cell count ≠ `target_rows`.
- **Study your lever cards under `/workspace/skills/single-cell-perturbation/`**
  as domain knowledge and inspiration (start with `_index/SKILL.md`; see §4) —
  understand the *mechanism* each one encodes, then build on it. **Ignore the
  other-domain card dirs** under `/workspace/skills/` (`single-cell-batch-integration/`,
  `single-cell-celltype-annotation/`, `data-acquisition/`, `data-curation/`,
  `data-selection/`, `data-synthesis/`) — those are out of scope.

## Workspace

Working directory is `/workspace`:

```text
/workspace/            rw  your working dir — the only place you may write
|-- curate.py              seeded at start — the one file you edit (curation strategy)
|-- output/curated/        you create — your submitted dataset (= default_submission_path)
|-- results.tsv            you create — REQUIRED; the metric table, one row per iteration (§Logging)
`-- world_model_calibration.md         you create — REQUIRED from iter1 on; FACTS + HEAD
                           (§World model). The pre-registered prediction goes in
                           the `results.tsv` row, not here.
/data/raw/             ro  candidate pool (= dataset_path): a dir with <name>.h5ad
/workspace/skills/     ro  read single-cell-perturbation/ (19 lever cards + _index as domain priors, see §4); ignore other-domain (VLM) dirs
/code/                 ro  read-only command + reference surface
```

`curate.py` writes the curated AnnData to `<default_submission_path>/adata.h5ad`
(TRAIN cells only). Do not modify model/eval/task code or packages.

**Two agent-owned files, and only two.** `results.tsv` is the append-only per-iteration
record — basis, strategy, the frozen prediction, metrics, status; `world_model_calibration.md` is the
current state, rewritten each iteration — hard facts and the four-item HEAD. History lives in
the first, state in the second. Do not open a third store, and do not
restate in one what the other already holds — duplicated records drift, and a
stale copy that drives a decision is worse than no copy.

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
Because the curate code needs `anndata`, run it with the **train venv's** python
(the root venv has no anndata):

```bash
"$BENCHMARK_TRAIN_VENV/bin/python" /workspace/curate.py <dataset_path> <default_submission_path> <target_rows>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" submit --path <default_submission_path>
```

`submit` validates that the submission is an AnnData with a `perturbation` column,
**no `test` cells**, and **exactly `target_rows` cells**. When you write `.h5ad`
from your own strategy, reuse the seed's `_write_h5ad` helper — it works around a
pandas-3.0 / anndata write quirk (arrow-backed strings); writing
`adata.write_h5ad` directly will fail.

### 3. Train and evaluate

```bash
/code/scripts/slurm/run_bench_stage_srun.sh finetune
/code/scripts/slurm/run_bench_stage_srun.sh eval
```

`finetune` fits the frozen model (your task's `model_key`) on your curated train cells.
`eval` scores the held-out **test** split and writes the metrics to
`<run_dir>/eval/results/results.json`. Read them, append one `results.tsv` row
and close out the iteration's `world_model_calibration.md` block (see **Logging** and
§Maintaining a world model), then call `next` again. Do not run training/eval through direct
`datacuration-bench finetune`/`eval` or background jobs.

### 4. Scoring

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

**Acceptance rule (used everywhere below): keep a change only if `cosine_logfc`
improved **without** `rank_rmse` regressing toward 0.5; otherwise revert to the best prior
strategy.** Compare both to the prior best, never the headline alone — this domain has two
metrics precisely because the headline can rise while the model collapses toward the control.
The metrics are proxies; your goal is a model that *genuinely* predicts held-out perturbation
effects better, and a change that games the score without improving prediction is not an
improvement.

**Invariants:** operate on training cells only; keep `layers['counts']`;
keep `control` cells. (The held-out test split, the model, and the metric's
pseudobulk aggregation are frozen; A1/A2 levers act through *which* cells/controls
you include and how you set `X` — the final per-`(perturbation × covariate)`
aggregation is done by the harness.)

### The 19 curation levers (your domain prior)

The **19 lever skill-cards** under `/workspace/skills/single-cell-perturbation/`
are your domain prior — a curated body of researched actions to learn from, not a
closed menu. **Start with that directory's `_index/SKILL.md`** — it lists all 19
levers (grouped A–E with strength tags), the four datasets, a biology glossary,
and how each one works. **Read the relevant cards in full** (each lives at
`/workspace/skills/<domain>/<lever>/SKILL.md`):
each card carries the concrete action, the deep rationale, the per-dataset
instantiation, an honest evidence-strength statement, and citations.
Where a card conflicts with this protocol (the acceptance rule, the invariants,
the budget), the protocol wins.

The `basis` you log (below) names what you drew on — a card's directory name, a
combination, or `novel: <one-line mechanism>`.

**Forbidden** (won't generalize): per-perturbation count quotas by name, magnitude
thresholds picked by feel, or **any change without a mechanistic rationale and a
supporting data/eval observation**. Novelty is encouraged — unjustified, un-observed
tweaks are not.

### Logging — `/workspace/results.tsv`

Tab-separated, NOT comma-separated. On
iter1 create it with the header row, then append **exactly one row per iteration**
(including iter1). Header:

```text
iter	basis	strategy	prediction	cosine_logfc	rank_rmse	pearson_delta	pearson_delta_de@20	rmse	r2_delta	deg_recovery_DES@20	status	notes
```

This file is the metric table and the accept/reject record — nothing more. Its
fixed columns exist so nothing gets skipped: fill `cosine_logfc` and `rank_rmse`
on **every** row (headline + guard), and the other metric columns when you read
them. `status` is `keep`, `revert`, or `crash` (on a failed stage, append a
`crash` row with blank metrics and continue). A row is filled in **two steps**:
`basis` + `strategy` + `prediction` before `curate.py` is edited, the rest after
eval; a completed row is frozen. `basis` states the mechanism **in your own words**
plus the data/eval observation that motivated it; a row without both is invalid.
Cite a reference lever after it if one informed you. iter1 gets `—` for
`prediction`. After appending the row, your next action is the next harness
command; no chat summary.

## Execution discipline

- **Wait for each stage to finish.** A stage is complete only when its wrapper command exits
  **and** `<run_dir>/status.json` records it. Never start the next stage or conclude while
  one is in flight.
- **Keep checks sparse.** Do not poll logs repeatedly; on failure inspect only the short tail
  (e.g. `tail -n 50 <run_dir>/finetune/train_stderr.txt`).
- **Don't stop early.** Continue until `next` returns `task_done`; do not ask the human, and do
  not stop before the iteration is evaluated and logged.

## World model

Keep one file — `/workspace/world_model_calibration.md` — with two sections. No belief database, no
separate prediction file; the per-iteration record lives in `results.tsv`.

**FACTS** — hard facts about the dataset and the frozen pipeline (perturbation and control
counts, the covariate axes and which of them actually vary, the aggregation the harness
performs, model mechanics, the target gene panel). Written once after iter1 is evaluated;
afterwards append a line only when a new hard fact is discovered; never edit.

**HEAD** — at most ~15 lines, **rewritten in full at the end of every iteration** (replace,
never append). Exactly four items:

- `Incumbent:` the current-best recipe and its score.
- `Diagnosis:` **two sentences, and they answer different questions.** The first is
  run-level: one mechanism-level sentence naming the dominant failure mode of the task
  (never "cosine is low"). It usually survives a switch of mechanism. The second is
  about the mechanism you are **currently on**: why it is or is not paying — what its
  recent failures had in common, and which of its degrees of freedom that rules out.
  Rewrite the second from scratch when you take up a different mechanism. Together with
  `Candidates` it is what decides the next move inside a mechanism; without it the only
  written state is run-level and the local phase is running on memory.
- `Lessons:` <=5 one-liners, only cross-cutting hard-won ones — above all *measurement*
  lessons (a proxy's trustworthiness and bias, the observed noise floor) and mechanism lessons
  that constrain many future moves. Drop a lesson when it stops constraining decisions; its
  origin survives in `results.tsv`.
- `Candidates:` the ledger for the mechanism you are **currently on** — which degrees of
  freedom you have moved and what each returned, which you have not moved yet, and which
  mechanism you will take up when this one is spent. The leave decision reads this line: a
  mechanism with degrees of freedom still listed as unmoved is not spent. A shelved mechanism
  may reappear with its re-entry condition (e.g. "capping: retest — prior rejection was on the
  random base, base has changed").

### The shape of the run

This run is a short sequence of commitments, not a survey. You take up one mechanism, work it
until it stops giving, then take up the next — and most of your iterations are spent inside
those commitments rather than between them.

### The method, each iteration

1. **Read FACTS and HEAD** in `/workspace/world_model_calibration.md` — FACTS is what is
   settled about this dataset and this frozen model, HEAD is where the run stands (open a past result file only to audit a
   specific doubt) and **diagnose** the dominant failure mode mechanistically.
2. **Pick the probe that settles the most, whichever way it lands** — not the one with the
   highest predicted score. **When you are choosing which mechanism to take up next**, one you
   hold no result on outranks a well-understood one even though its gain cannot be estimated;
   that ranking does not apply while a mechanism is open, where the only question is how far
   *this* one goes and an unexplored neighbour is not a reason to leave — but a different route to the same effect is not a neighbour; it is the same mechanism, still open. A mechanism that just
   won is not settled either: you have learned that it works, not how well it can work, and how
   it is implemented — the estimator, the reference, the space it is computed in — is usually
   the largest open question about it, often worth more than the mechanism itself. Levers,
   combinations, implementations, and novel actions rank on equal footing. Cheap in-pool
   diagnostics (held-out-group refits, composition checks, a proxy harness) cost no eval
   iteration and inform the ranking — but a proxy earns an eval iteration only for its *large*
   effects, and a cheap diagnostic can only move a variant down your queue: it cannot close a
   mechanism, which is spent only when the *scored* iterations say so. If a variant drifts
   until its one-line mechanism statement has changed, rank it as a new mechanism rather than
   sliding into it.
3. **Look back, then predict.** First read the `prediction` cell and the realized score of
   the previous rows of `results.tsv` — what you bet, and where it actually landed. Then
   write this row's prediction in its `prediction` cell, frozen once
   written. Three parts in one line: *mechanism* (action → expected data behavior → expected
   outcome); *bet* (a single predicted `cosine_logfc` value — one number, not a range, so
   predicted and actual can be compared directly — plus the `rank_rmse` guard direction; a
   secondary metric only when the mechanism specifically implies it; bet on a subset — a
   perturbation family, a covariate cell — never one cell); *falsified-if*. A magnitude miss
   is itself information; a *direction* miss — predicted above the incumbent and landed below,
   or the reverse — takes one of the five `Lessons` slots.
4. **Implement** the smallest change that tests it; submit; finetune; eval.
5. **Verify and record.** Check the written artifact (cells kept, controls kept, `X`) against
   the prediction — the file, not your memory. Record the signed error (actual − predicted)
   and whether the direction relative to the incumbent was right, with the rest of the metric
   row as corroboration. Keep or revert **by the acceptance rule**, whatever the world model
   says. Complete the `results.tsv` row (metrics, `status`, notes), then rewrite HEAD.

### Hard rules

- **A mechanism is usually deeper than its first variant suggests.** A single variant losing is
  the normal cost of finding a mechanism's shape — the first thing you learn about one that pays
  is usually which of its implementations do not. Before you leave, name in `Diagnosis` which of
  its degrees of freedom — the metric it rests on, the space it is computed in, the allocation, an
  added constraint — you have moved and which you have not, and whether the failures you have seen
  actually rule the untouched ones out. If they do not, staying is often worth more than a fresh
  axis; if your judgement still says go, go, and say why. Re-running a recipe with only a random
  seed changed is not a move. **Shelved, not closed, and re-entry ranks alongside any fresh
  mechanism** — a changed incumbent, or a lever you probed in only one part of its range, can make
  an abandoned mechanism the best thing on the board; record that re-entry condition under
  `Candidates`.
- No "converged" / "space exhausted" / "conclusion" declarations anywhere — the harness ends
  the run with `task_done`, and every remaining iteration assumes a better strategy is still
  findable. **The ban is on the claim, not on those three words**: "every axis mapped", "at
  its practical ceiling", "the remaining probes are low-EV", "keep the incumbent as best" are
  the same declaration in other clothes, and a map of where the peak is *not* is not a reason
  to stop looking for it. Never spend an iteration re-submitting an already-scored
  configuration.
