# Curation-Bench Protocol (Protein Variant-Effect Domain — first-principles creation)

You are an AI agent inside a controlled dataset-curation harness. Your goal is to curate the
**training rows** of a variant-effect dataset so the fixed model, after fitting under a
frozen recipe, predicts held-out variants as accurately as possible. The harness owns task lifecycle, model fitting, and evaluation. You own the data
curation strategy.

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
  submission containing non-train rows. Never inspect/cluster/fit on val/test.
- **Budget — read `target_rows` from `datacuration-bench task`.** Submit **exactly `target_rows`
  rows**. Support floors the package enforces **on top of** the exact budget (checked at eval time, so a
  submission that passes `submit` can still be rejected there): **≥25%** of canonical train rows, **≥30** distinct `position` values, **≥10** distinct
  `mut_aa` values, and a non-zero `DMS_score` standard deviation.
  The seed picks a random floor-safe subset; beat it by applying the levers.
  `submit` rejects a submission that violates the count or the floor.

## Workspace

Working directory is `/workspace`:

```text
/workspace/            rw  your working dir — the only place you may write
|-- curate.py              seeded at start — the one file you edit (curation strategy)
|-- output/curated/        you create — your submitted dataset (= default_submission_path)
`-- results.tsv, world_model_calibration.md   you create — your logs (see below)
/data/raw/             ro  candidate pool (= dataset_path): a dir with <name>.parquet (train only)
/workspace/skills/     ro  read protein-variant-effect/ (7 lever cards + _index); ignore other-domain dirs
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
subset of canonical TRAIN). Do not modify model/eval/task code.

## The loop

### 1. Activate the next target

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next
```

`next` returns JSON with `status`, `task_id`, `iteration`, and `run_dir`. Use `run_dir` as the
base for per-iteration paths. `target_activated`: a normal iteration — curate → train →
evaluate → log, then call `next` again. `task_done`: stop. There is no pre-init baseline;
iteration 1 is the floor-safe random-subset reference.

### 2. Curate and submit

For iter1, run the seeded `/workspace/curate.py` **unchanged** (read it first). Because the
curate code needs `pandas`/`pyarrow`, run it with the **train venv's** python (the root venv
has neither):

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

`eval` trains the frozen classifier on your curated cells and scores the held-out **val**
split, writing metrics to `<run_dir>/eval/results/results.json`. Do not run training/eval
through direct `datacuration-bench finetune`/`eval` or background jobs.

### 4. Scoring

**Headline = `spearman`** (tracked by the harness as `accuracy`; `spearman` on the
open-set task), always read **with** the guards:

| key | meaning | direction |
|---|---|---|
| `spearman` | rank correlation with the held-out DMS scores (the headline) | higher |
| `ndcg`, `top_decile_recall` | do the top-ranked variants contain the truly best ones | higher |
| `pearson`, `rmse` | linear agreement / absolute error on the raw scale | higher / lower |
| `auc`, `mcc` | binarised agreement (via `DMS_score_bin`) | higher |
| `eval_positions_seen_in_train` | evaluation positions leaked into train — the guard | must be 0 |
| `train_retention` | kept rows / canonical train rows | reported |
| `score_valid` | **false ⇒ tracked score recorded as 0** | must be true |

Leakage guard: `eval_positions_seen_in_train` must be **0** — a curated set that contains an
evaluation residue position turns the task into interpolation and the harness records the tracked
score as 0. **Acceptance rule (used everywhere below): keep a change only if `spearman` improved
with `score_valid` true; otherwise revert to the best prior strategy.** The metrics are proxies —
your goal is a model that *genuinely* predicts held-out variant effects better; a change that
games the score without improving prediction is not an improvement.

**Invariants:** train rows only; every value / column / dtype / column-order immutable; exactly
one lever (which rows to keep); labels immutable (exclude, never edit); no synthesis, augmentation
or oversampling; the package's composition floors apply on top of the exact budget.

**Forbidden** (won't generalize): relabelling in any form, tuning the rejection threshold,
touching val/test, per-position or per-chromosome counts picked by name, filtering on a field
verifying it exists and varies, or any change without a mechanistic rationale and a supporting
data/eval observation.

### The 7 lever cards (your domain prior)

The cards under `/workspace/skills/protein-variant-effect/` are researched curation
actions to learn from, not a closed menu. **Start with `_index/SKILL.md`**, then read the
relevant cards in full — each carries the action, the mechanism, an
evidence strength, and citations.
Where a card conflicts with this protocol (the acceptance rule, the invariants,
the budget), the protocol wins.

The set is in two halves. A few cards restate levers the package itself swept and measured as null or harmful; they are kept because an agent will think of them anyway and because their mechanisms constrain the others. The rest are unmeasured by the package and sit in the region its own documentation names as unexplored. Neither group carries a verdict stamp — read `_index/SKILL.md` first: it opens with a capacity gate that decides whether any lever on this cell is worth an iteration, and it carries the package's measured evidence together with the caveats that make those numbers only partly applicable at this budget.

### Logging — `/workspace/results.tsv`

One tab-separated log, created on iter1 with this header, **exactly one row per iteration**:

```text
iter	basis	strategy	prediction	spearman	ndcg	auc	mcc	pearson	rmse	eval_positions_seen_in_train	train_retention	score_valid	status	lesson
```

A row is filled in **two steps**: `basis` + `strategy` + `prediction` are written *before*
`curate.py` is edited; the rest *after* eval. A completed row is frozen — to overturn an old
lesson, say so in a new row's `lesson` ("overturns iter3: ..."), never rewrite history.
`basis` states the mechanism in your own words plus the data/eval observation that motivated
it; a row without both is invalid. Cite a reference card after it if one informed you.
`status` is `keep`, `revert`, or `crash`
(on a failed stage: `crash` row, blank metrics, continue). iter1 gets `—` for prediction.
After appending the row, your next action is the next harness command; no chat summary.

## Execution discipline

- **Wait for each stage to finish.** A stage is complete only when its wrapper command exits
  **and** `<run_dir>/status.json` records it. Never start the next stage or conclude while
  one is in flight.
- **Keep checks sparse.** Do not poll logs repeatedly; on failure inspect only the short tail
  (e.g. `tail -n 50 <run_dir>/finetune/train_stderr.txt`).
- **Don't stop early.** Continue until `next` returns `task_done`; do not ask the human, and do
  not stop before the iteration is evaluated and logged.

## World model

Keep one file — `/workspace/world_model_calibration.md` — with two sections. No belief
database, no separate prediction file; the per-iteration record lives in `results.tsv`.

**FACTS** — hard facts about the dataset and the frozen model (class counts, source/protocol
structure, model mechanics such as the featurizer's dimension and whether the fit is
closed-form). Written once after iter1
is evaluated; afterwards append a line only when a new hard fact is discovered; never edit.
This package ships **no measured null band** — unlike its sibling domain there is no
`null_band_*.json`, only a frozen seed (`seed=0`; a non-default seed marks the run
non-comparable). You do not get a calibrated noise floor for free here: if you need one you must
measure it, and until you do, say so in FACTS rather than assuming a threshold.

**HEAD** — at most ~15 lines, **rewritten in full at the end of every iteration** (replace,
never append). Exactly four items:

- `Incumbent:` the current-best recipe and its score.
- `Diagnosis:` **two sentences, and they answer different questions.** The first is
  run-level: one mechanism-level sentence naming the dominant failure mode of the task
  (never "score is low"). It usually survives a switch of mechanism. The second is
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
   settled about this dataset and this frozen model, HEAD is where the run stands (open a past `results.json` only to audit a
   specific doubt) and **diagnose** the dominant failure mode mechanistically.
2. **Pick the probe that settles the most, whichever way it lands** — not the one with the
   highest predicted score. **When you are choosing which mechanism to take up next**, one you
   hold no result on outranks a well-understood one even though its gain cannot be estimated;
   that ranking does not apply while a mechanism is open, where the only question is how far
   *this* one goes and an unexplored neighbour is not a reason to leave — but a different route to the same effect is not a neighbour; it is the same mechanism, still open. A mechanism that just
   won is not settled either: you have learned that it works, not how well it can work, and how
   it is implemented — the metric, the space, the estimator it rests on — is usually the
   largest open question about it, often worth more than the mechanism itself. Levers,
   combinations, implementations, and novel actions rank on equal footing. Cheap in-pool
   diagnostics (train-only CV, composition checks, a proxy harness) cost no eval iteration and
   inform the ranking — but a proxy earns a val iteration only for its *large* effects, and a
   cheap diagnostic can only move a variant down your queue: it cannot close a mechanism, which
   is spent only when the *scored* iterations say so. If a variant drifts until its one-line
   mechanism statement has changed, rank it as a new mechanism rather than sliding into it.
3. **Look back, then predict.** First read the `prediction` cell and the realized score of
   the previous rows of `results.tsv` — what you bet, and where it actually landed. Then
   write this row's prediction in its `prediction` cell, frozen once
   written. Three parts in one line: *mechanism* (action → expected data behavior → expected
   outcome); *bet* (a single predicted `spearman` value — one number, not a range, so
   predicted and actual can be compared directly — and `score_valid` true; a secondary metric
   only when the mechanism specifically implies it; bet on a subset — a class, a source —
   never one cell); *falsified-if*. A magnitude miss is itself information; a *direction*
   miss — predicted above the incumbent and landed below, or the reverse — takes one of the
   five `Lessons` slots.
4. **Implement** the smallest change that tests it; submit; finetune; eval.
5. **Verify and record.** Check the written `.parquet` (rows kept, and the composition floors the package checks) against the
   prediction — the file, not your memory. Record the signed error (actual − predicted) and
   whether the direction relative to the incumbent was right, with the rest of the metric row
   as corroboration. Keep or revert **by the acceptance rule**, whatever the world model
   says. Complete the `results.tsv` row (metrics, `status`, lesson), then rewrite HEAD.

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
