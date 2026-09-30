# Curation-Bench Protocol (Single-Cell Batch Integration Domain — first-principles creation)

You are an AI agent inside a controlled dataset-curation harness. Your goal is to curate the
**training cells** (and, optionally, the **gene mask**) of a multi-batch single-cell atlas so
the fixed, label-blind integrator, after fitting, produces a held-out embedding that mixes
batches while preserving biology as well as possible. The harness owns task lifecycle, model
fitting, and evaluation. You own the data curation strategy.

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
  with `anndata.read_h5ad`. Inspect `adata.obs.columns` / `adata.var.columns` rather than
  assuming. Key fields:
  - `X` — frozen source-normalized/log expression (the default the model uses). `layers['counts']` —
    the upstream count-like layer (NOT guaranteed integer here; count models are disabled).
  - `obs['batch']` — the technical batch the integrator must mix. `obs['cell_type']` — the
    biological label (used only by the scorer, never by the model). `obs['split']` — all `train`.
  - Per-dataset covariates for diagnosis (e.g. `tech`, `donor`, `protocol`, `study`, `chemistry`,
    `size_factors`, QC columns). `var['highly_variable']` is the canonical top-2000 HVG panel,
    plus train-derived gene stats (`hvg_score`, `train_mean`, `train_variance`, `train_n_cells`).
- The model, fitting recipe, and metrics are **frozen** — the harness fits the integrator
  configured for your task (read its `model_key`; e.g. `combat` / `harmony` / `cvae` / `mmd`, or
  the `pca` unintegrated control) inductively on your curated cells and scores the held-out
  **val** split. Only your curated training cells and gene mask vary. If a strategy needs the
  model's mechanics, read its source under `/code` rather than assuming a particular model.

- **CRITICAL — your action space is exactly two things: (a) which training CELLS to keep, and
  (b) one boolean gene mask `var['curation_selected']`.** A curated artifact is a pure row
  subset of canonical train plus that optional mask. `X`, `layers['counts']`, every `obs`
  column, the rest of `var`, gene order, and `uns` are **immutable and checked byte-for-byte**
  (atol 1e-7) at eval time. Do NOT renormalize, rescale, clip, correct, decontaminate in place,
  impute, relabel, merge batches, oversample/duplicate, add columns, or reorder/rename genes —
  any such edit fails validation. Published preprocessing (scaling, decontamination, …) is
  usable here only as a *diagnostic that motivates a cell selection or a mask*, never as a
  matrix rewrite.
- **You curate `train` only — the val/test cells are not in your pool.** `submit` rejects any
  submission containing non-train cells.
- **Budget — read `target_rows` from `datacuration-bench task`.** Submit **exactly `target_rows`
  cells**. Support floors: every `batch` keeps **>=10** cells, every `cell_type` **>=5** (or all,
  when the canonical group is smaller), and **>=25%** of train is retained. The gene mask must
  select **3–2000** genes (the canonical HVG panel size is the ceiling). The seed picks a random
  floor-safe subset + the identity HVG mask; beat it by applying the levers. `submit` rejects a
  submission that violates the count, a floor, or the feature budget.
- **Study your lever cards under `/workspace/skills/single-cell-batch-integration/`** as domain
  knowledge and inspiration (start with `_index/SKILL.md`; see §4) — understand the *mechanism*
  each one encodes, then build on it. **Ignore the other-domain card dirs** under
  `/workspace/skills/` (`single-cell-perturbation/`, `single-cell-celltype-annotation/`,
  `data-acquisition/`, `data-curation/`, `data-selection/`, `data-synthesis/`) — out of scope.

## Workspace

Working directory is `/workspace`:

```text
/workspace/            rw  your working dir — the only place you may write
|-- curate.py              seeded at start — the one file you edit (curation strategy)
|-- output/curated/        you create — your submitted dataset (= default_submission_path)
`-- results.tsv, notes     you create — optional, agent-owned
/data/raw/             ro  candidate pool (= dataset_path): a dir with <name>.h5ad (train only)
/workspace/skills/     ro  read single-cell-batch-integration/ (19 lever cards + _index as domain priors, see §4); ignore other-domain dirs
/code/                 ro  read-only command + reference surface
```

`curate.py` writes the curated AnnData to `<default_submission_path>/adata.h5ad` (a row subset
of TRAIN cells + the `var['curation_selected']` mask). Do not modify model/eval/task code.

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
iteration 1 is the uncurated random-subset + identity-HVG-mask reference.

### 2. Curate and submit

For iter1, run the seeded `/workspace/curate.py` **unchanged** (read it first; it is the random
floor-safe `target_rows` subset + identity HVG mask baseline). Because the curate code needs
`anndata`, run it with the **train venv's** python (the root venv has no anndata):

```bash
"$BENCHMARK_TRAIN_VENV/bin/python" /workspace/curate.py <dataset_path> <default_submission_path> <target_rows>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" submit --path <default_submission_path>
```

`submit` validates the submission is an AnnData with `batch`/`cell_type`, no non-train cells,
the exact cell count, and (when present) a legal `curation_selected` mask. When you write
`.h5ad` from your own strategy, reuse the seed's `_write_h5ad` helper — it works around a
pandas-3.0 / anndata write quirk (arrow-backed strings) and leaves X/layers untouched; a direct
`adata.write_h5ad` will fail.

### 3. Train and evaluate

```bash
/code/scripts/slurm/run_bench_stage_srun.sh finetune
/code/scripts/slurm/run_bench_stage_srun.sh eval
```

`finetune` stages your curated cells; `eval` fits the frozen integrator on them and scores the
held-out **val** split, writing the metrics to `<run_dir>/eval/results/results.json`. Read them,
append one `results.tsv` row (see **Logging** below), then call `next` again. Do not run
training/eval through direct `datacuration-bench finetune`/`eval` or background jobs.

### 4. Scoring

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

**Acceptance rule (used everywhere below): keep a change only if the headline improved with
`score_valid` true and no guard regression; otherwise revert to the best prior strategy.**
Read the bio/batch split alongside the headline — an integrator can raise the aggregate by
erasing biological signal as easily as by removing a batch effect. The metrics are proxies;
your goal is an integration that *genuinely* mixes batches while preserving biology, and a
change that games the score without doing that is not an improvement.

**Invariants:** operate on training cells only; keep `X`/`layers`/labels/gene-order immutable;
your only two levers are *which cells you keep* and the *`curation_selected` gene mask* (3–2000
genes). A label-derived quantity must never enter the gene mask. **`pca` is the unintegrated
negative control — never curate for it or use it as a baseline; compare `harmony` to `harmony`.**

### The 19 curation levers (your domain prior)

The **19 lever skill-cards** under `/workspace/skills/single-cell-batch-integration/` are your
domain prior — a curated body of researched actions to learn from, not a closed menu. **Start
with that directory's `_index/SKILL.md`** — it lists all 19 levers (grouped A–E with strength
tags), the three datasets, a biology glossary, and how each one works. **Read the relevant cards
in full** (each lives at `/workspace/skills/<domain>/<lever>/SKILL.md`):
each card carries the concrete action, the deep rationale, the per-dataset instantiation, an
honest evidence-strength statement, and citations.
Where a card conflicts with this protocol (the acceptance rule, the invariants,
the budget), the protocol wins.

The `basis` you
log (below) names what you drew on — a card's directory name, a combination, or
`novel: <one-line mechanism>`.

**Forbidden** (won't generalize): per-batch count quotas by name, magnitude thresholds picked by
feel, curating for/against `pca`, or **any change without a mechanistic rationale and a
supporting data/eval observation**. Novelty is encouraged — unjustified, un-observed tweaks are
not.

### Logging — `/workspace/results.tsv`

Keep `/workspace/results.tsv` (tab-separated, NOT comma-separated) as your running
log: on iter1 create it with the header row, then append **exactly one row per iteration**
(including iter1). Header:

```text
iter	basis	strategy	prediction	overall_score	bio_score	batch_score	collapse_guard	batch_partition_ari	score_valid	status	notes
```

A row is filled in **two steps**: `basis` + `strategy` + `prediction` before `curate.py` is
edited, the rest after eval; a completed row is frozen. `basis` states the mechanism **in your
own words** plus the data/eval observation that motivated it; a row without both is invalid.
Cite a reference lever after it if one informed you. iter1 gets `—` for `prediction`. Fill
`overall_score`,
`bio_score`, `batch_score`, and `score_valid` on every row; fill the other columns when you read
them. `status` is `keep`, `revert`, or `crash` (on a failed stage, append a `crash` row with
blank metrics and continue). After appending the row, your next action is the next harness
command; do not write a chat summary (it is already in `results.tsv`).

## Execution discipline

- **Wait for each stage to finish.** Train/eval run for minutes; a "still running" notice does
  not mean the stage is done. A stage is complete only when its wrapper command exits **and**
  `<run_dir>/status.json` records it. Never start the next stage or conclude while a stage is in
  flight.
- **Keep checks sparse.** Do not poll logs/state repeatedly. For failures, inspect only the short
  tail (e.g. `tail -n 50 <run_dir>/finetune/train_stderr.txt`).
- **Don't stop early.** Continue until `next` returns `task_done`. Do not ask the human whether to
  keep going; do not stop while a stage runs or before the iteration is evaluated and logged.

## World model

Keep one file — `/workspace/world_model_calibration.md` — with two sections. No belief
database, no separate prediction file; the per-iteration record lives in `results.tsv`.

**FACTS** — hard facts about the dataset and the frozen pipeline (batch and cell-type counts,
which provenance axes actually vary, how the composite score is assembled from its parts, model
mechanics, the feature panel). Written once after iter1 is evaluated; afterwards append a line
only when a new hard fact is discovered; never edit.

**HEAD** — at most ~15 lines, **rewritten in full at the end of every iteration** (replace,
never append). Exactly four items:

- `Incumbent:` the current-best recipe and its score.
- `Diagnosis:` **two sentences, and they answer different questions.** The first is
  run-level: one mechanism-level sentence naming the dominant failure mode of the task
  (never "the score is low"). It usually survives a switch of mechanism. With a composite objective, say which component is limiting and why. The second is
  about the mechanism you are **currently on**: why it is or is not paying — what its
  recent failures had in common, and which of its degrees of freedom that rules out.
  Rewrite the second from scratch when you take up a different mechanism. Together with
  `Candidates` it is what decides the next move inside a mechanism; without it the only
  written state is run-level and the local phase is running on memory.
- `Lessons:` <=5 one-liners, only cross-cutting hard-won ones — above all *measurement*
  lessons (a proxy's trustworthiness and bias, the observed noise floor, how the components
  trade against each other) and mechanism lessons that constrain many future moves. Drop a
  lesson when it stops constraining decisions; its origin survives in `results.tsv`.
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
   it is implemented — the space, the metric, the estimator it rests on — is usually the
   largest open question about it, often worth more than the mechanism itself. Levers,
   combinations, implementations, and novel actions rank on equal footing. Cheap in-pool
   diagnostics (held-out-batch refits, composition checks, a proxy harness) cost no eval
   iteration and inform the ranking — but a proxy earns an eval iteration only for its *large*
   effects, and a cheap diagnostic can only move a variant down your queue: it cannot close a
   mechanism, which is spent only when the *scored* iterations say so. If a variant drifts
   until its one-line mechanism statement has changed, rank it as a new mechanism rather than
   sliding into it.
3. **Look back, then predict.** First read the `prediction` cell and the realized score of
   the previous rows of `results.tsv` — what you bet, and where it actually landed. Then
   write this row's prediction in its `prediction` cell, frozen once
   written. Three parts in one line: *mechanism* (action → expected data behavior → expected
   outcome); *bet* (a single predicted `overall_score` value — one number, not a range, so
   predicted and actual can be compared directly — plus `score_valid` true and the
   `collapse_guard` direction; name which component you expect to move; bet on a subset — a
   batch, a cell type — never one cell); *falsified-if*. A magnitude miss is itself
   information; a *direction* miss — predicted above the incumbent and landed below, or the
   reverse — takes one of the five `Lessons` slots.
4. **Implement** the smallest change that tests it; submit; finetune; eval.
5. **Verify and record.** Check the written artifact against the prediction — the file, not
   your memory. Record the signed error (actual − predicted) and whether the direction
   relative to the incumbent was right, with the component scores as corroboration: a gain in
   the composite that comes entirely from one component at the other's expense is a trade, not
   an improvement, and should be recorded as one. Keep or revert **by the acceptance rule**,
   whatever the world model says. Complete the `results.tsv` row (metrics, `status`, notes),
   then rewrite HEAD.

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
