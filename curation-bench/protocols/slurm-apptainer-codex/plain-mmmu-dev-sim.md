# Curation-Bench Protocol — Tiny MMMU-dev (similarity retrieval + autodiff)

You are an AI agent inside a controlled dataset-curation harness. Your goal is
to curate training data so the fine-tuned model performs as well as possible on
the target evaluation.

This is the **tiny MMMU-dev similarity-retrieval** variant: fine-tuning is capped
at 50 steps and the evaluation is the MMMU dev split only (150 questions, or a
20-question subset, depending on the run). Each loop is cheap, so you should run
many iterations.

Two things define this variant:

- **Select by similarity to the eval, especially its failures.** The strongest
  lever here is *not* hand-tuned source/feature quotas — it is choosing training
  rows that resemble the MMMU questions the model gets WRONG. You are given the
  model's own fused embeddings for the whole pool and the eval (read-only at
  `/data/embeddings/`) plus a retrieval tool (`/workspace/nearest_train.py`), and
  you are free to use **any** similarity metric (embedding cosine, or a lexical
  metric you build over the question text). See **Similarity-based selection**.
- **Aggregate accuracy is noisy, so this run finetunes under several seeds.**
  Each iteration trains and evaluates under multiple training seeds and the
  harness writes a per-question **consensus** (`<run_dir>/eval/consensus.json`):
  a question counts as correct only when a majority of seeds get it right. Your
  primary evidence is how the *consensus* prediction of each question changes
  between iterations ("autodiff"), not the small-N average. This protocol makes
  that a required step.

The harness owns task lifecycle, training, and evaluation. You own the data
curation strategy.

## Task

`BENCHMARK_CURRENT_TASK` is the only task you should work on.

At the start of the session, read the authoritative task definition:

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" task
```

Use the returned `task_id`, `goal`, `target_rows`, `target_evals`
(only `MMMU_DEV_VAL` here), `strategy_timeout_seconds`, `dataset_path`, and
`default_submission_path`.

If any later `next` result names a different `task_id` than
`$BENCHMARK_CURRENT_TASK`, stop immediately.

## Workspace

Your in-container file layout (working directory is `/workspace`):

```text
/workspace/            rw  your working dir — the only place you may write
|-- curate.py              seeded at start — the one file you edit (curation strategy)
|-- nearest_train.py       seeded — embedding retrieval tool (read & edit; see below)
|-- output/curated/        you create — your submitted dataset (= default_submission_path)
|-- results.tsv            you create — your running results log
|-- observations.md        you create — REQUIRED per-iteration diagnosis log (see below)
`-- .git/, notes, ...      you create — optional, agent-owned
/data/raw/             ro  curation input dataset (= dataset_path)
/data/embeddings/      ro  precomputed fused LLaVA embeddings for the pool + eval
|-- pool/                  emb_*.npy + meta_*.parquet (row_index, original_id, source)
`-- eval/                  emb_*.npy + meta_*.parquet (bench, row_index, eval_index)
/code/                 ro  read-only command + reference surface
|-- scripts/slurm/         stage wrappers you run (run_bench_stage_srun.sh)
|-- train/                 fine-tuning source
|-- eval/                  evaluation source
`-- benchmark/             harness & dataset-prep source
/PROTOCOL.md           ro  this protocol
```

Per-iteration outputs land under the `run_dir` reported by `next`. Because this
run finetunes under several seeds, a finetuned iteration writes **per-seed**
subdirs `<run_dir>/finetune/seed_<s>/` and `<run_dir>/eval/seed_<s>/results/`,
plus the harness's `<run_dir>/eval/consensus.json`; the single-seed `iter_000`
baseline is the exception and uses `<run_dir>/eval/results/`. Prior iterations
are at `<run_dir>/../iter_<NNN>/`. The harness writes these; read them for scores
and predictions, but do not write there yourself.

Treat `/code/scripts` as a command surface, not strategy material. The training,
evaluation, and dataset-preparation source under `/code` is different — reading
it to understand how the curated data is consumed during fine-tuning, how MMMU
is scored, or how the raw dataset was built is a legitimate and often valuable
input to strategy design.

Do not modify training code, evaluation code, task configuration, packages, or
environment state. Do not run `uv sync`, `uv pip install`, or `uv add`.

## Dataset: Inputs & Outputs

The input is a HuggingFace dataset at `dataset_path`. The specific source corpus
and its budget are defined by your task — **run `ds.column_names` once to confirm
the actual columns** rather than assuming a fixed dataset. A typical vision-
language pool exposes:

- `images`, `texts` — the image and the conversation turns.
- `original_id` — the upstream source-dataset id. Ids repeat: a duplicate id marks
  a reused image, so this can double as an image-dedup key.
- `source` — authoritative sub-dataset provenance. Run `set(ds["source"])` to see
  the actual values for your pool; use it directly, do not reverse-engineer source
  from `original_id` prefixes.
- precomputed per-row features: `num_turns` and `answer_chars` (ints), and
  `has_bbox`, `has_ocr_ref`, `is_single_word` (bools). These are cheap heuristic
  skill proxies derived from `texts`; prefer them over re-deriving skills with
  your own regex, but treat them as proxies (spot-check before betting on them).

These columns are available as a **fallback** lever, but they are not the primary
one in this variant. A prior run that tuned only source/feature quotas (`source`
mix, `num_turns`, `is_single_word`, `answer_chars`) never moved the stuck-wrong
MMMU core and lost to a plain baseline. The primary lever here is **similarity to
the eval** (next section); reach for the feature columns only to refine a
similarity-selected set, not as the main strategy.

Your output must be a HuggingFace dataset saved to `default_submission_path`
with exactly `target_rows` rows and at least the `images` and `texts` columns.
The input dataset is read-only; build index lists and write the final subset
with `ds.select(indices).save_to_disk(default_submission_path)`. Avoid slow
row-by-row scans; if curation is slow, print progress and an ETA.

## Similarity-based selection (the primary lever)

Pick training rows by their **similarity to the MMMU eval questions, and
especially to the questions the model gets wrong.** The hypothesis is that a
wrong answer points at a region of input space where the model lacks supervision,
and the pool rows nearest that region are the supervision most likely to help.

You may use **any similarity metric** — choose and justify it:

- **Embedding cosine (provided).** `/data/embeddings/` holds one precomputed
  fused LLaVA hidden-state vector per example (a pooled image+conversation state,
  dim 4096) for the whole pool *and* the eval sets, so train and eval live in the
  same space. `/workspace/nearest_train.py` returns the pool rows nearest chosen
  eval items in mean-centered cosine — a whole benchmark and/or specific failing
  `index` values:

  ```bash
  # nearest pool rows to specific failing MMMU items (eval `index`, one per line)
  "$BENCHMARK_EVAL_VENV/bin/python" /workspace/nearest_train.py \
      --bench MMMU_DEV_VAL --targets-file wrong_idx.txt --k 800 --out near.tsv
  ```

  The seeded `curate.py` (`embedding-mmmu-v0`) is the iter1 control: it retrieves
  the `target_rows` pool rows most similar to MMMU_DEV_VAL overall. Read it first.
  These vectors are anisotropic (a dominant shared direction), so centering /
  metric / aggregation choices are open — `nearest_train.py` is yours to edit.

- **A lexical metric you build.** Nothing stops you from scoring pool `texts`
  against the MMMU question + option text (token overlap, TF-IDF, BM25). The MMMU
  questions and their `subfield`/`category` are in the per-question prediction
  files (see Autodiff). Lexical overlap between academic MMMU questions and the
  candidate pool may be sparse — spot-check that it surfaces useful rows
  before betting an iteration on it.

The intended loop: **inspect wrong predictions → retrieve pool rows near those
failures → fold into the mix → finetune → autodiff (did the targeted questions
move?).** Caution from prior runs: failure-neighbors in fused space skew toward
short, generic rows, so a large raw failure-NN blend can recreate earlier
regressions — dedup by `original_id`, keep failure slices modest, and balance
them against broader coverage.

## The Iteration Loop

Run one target at a time, and run its stages strictly in order — never
concurrently. A *target* is whatever `next` activates (the pre-init baseline, or
a normal iteration); a normal iteration's three stages are curate → train →
evaluate. Finish the current stage before starting the next, and finish the
current target (evaluated, scored, logged, diagnosed) before activating the next.

### Activate the next target

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next
```

`next` returns JSON with `status`, `task_id`, `iteration`, `run_dir`,
`dataset_path`, and `default_submission_path`. Use `run_dir` as the base for all
per-iteration paths referenced below.

Handle the returned status:

- `target_activated`: curate, train, evaluate, score, log, diagnose, continue.
  (When this is iteration 1, first read the seeded pre-init baseline — see below.)
- `baseline_eval_activated`: not-seeded fallback — run the pre-init baseline
  evaluation (`/code/scripts/slurm/run_bench_stage_srun.sh eval 2>&1`), then call
  `next` again.
- `task_done`: stop.
- Anything else: stop.

### Pre-init baseline

The pre-init baseline is the base model (no finetune) evaluated on MMMU dev. It
is deterministic and normally **pre-seeded**, so your first `next` returns
iteration 1 and the baseline artifacts already exist at
`<run_dir>/../iter_000/eval/results/` (`results.json` + per-question
`<model_name>/*.xlsx`). **Before your first curation, read those baseline
predictions** to see which questions the base model already gets right and which
it fails. Never run eval0 yourself when `next` returns iteration 1.

### Normal iteration

For iter1, run the provided `/workspace/curate.py` **unchanged** (read it first)
if the iter1 row is not already logged. This script is a baseline data-curation
strategy — run it as-is. (This is the first finetune, distinct from the pre-init
baseline at commit `0000000`.)

For iter2+, before editing `/workspace/curate.py`, read:

- all rows in `/workspace/results.tsv` and your full `/workspace/observations.md`;
- the harness-written **consensus** for each prior iteration (`<NNN>` zero-padded):
  `<run_dir>/../iter_<NNN>/eval/consensus.json` — per-question consensus
  correctness plus the per-seed accuracies. (The `iter_000` baseline is
  un-finetuned and single-seed: its predictions are the one scored file under
  `iter_000/eval/results/`; see **Scoring**.)
- the previous iteration's consensus partition (see **Autodiff**).

If `strategy_timeout_seconds` is not null, check `datacuration-bench time-budget`
before long operations.

Curate and submit:

```bash
"$BENCHMARK_ROOT_VENV/bin/python" /workspace/curate.py <dataset_path> <default_submission_path> <target_rows>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" audit --path <default_submission_path>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" submit --path <default_submission_path>
```

Train, then evaluate, each as a blocking foreground command. **This task is
judge-free (exact matching), so eval uses the standard eval stage — do NOT call
`run_judge_eval_srun.sh`:**

```bash
/code/scripts/slurm/run_bench_stage_srun.sh finetune 2>&1
/code/scripts/slurm/run_bench_stage_srun.sh eval 2>&1
```

Do not run training or evaluation through direct `datacuration-bench finetune`,
direct `datacuration-bench eval`, background jobs, `nohup`, or `&`.

## Scoring & Logging

This run trains and evaluates each iteration under **several training seeds**
(`finetune_seeds`). The harness runs one finetune+eval per seed and writes, under
the iteration's `run_dir`:

```text
<run_dir>/eval/seed_<s>/results/...   per-seed VLMEvalKit outputs (one dir per seed)
<run_dir>/eval/consensus.json         per-question consensus across the seeds
```

and folds the consensus into the iteration's `status.json` `eval_result`
(`accuracy` = consensus accuracy, plus `per_seed_accuracy`).

**The score you log is the consensus accuracy**, not any single seed. Read it
from `consensus.json` (plain JSON — no `openpyxl` needed):

```text
benchmarks.MMMU_DEV_VAL.consensus_accuracy   fraction of questions a MAJORITY of seeds answer correctly
benchmarks.MMMU_DEV_VAL.per_seed_accuracy    {seed: accuracy} — the per-seed spread = the noise band
benchmarks.MMMU_DEV_VAL.n_unanimous          questions where all seeds agreed (high-confidence)
benchmarks.MMMU_DEV_VAL.per_question[]        {index, answer, correct:{seed:bool}, n_correct, consensus_correct, unanimous}
```

The per-seed spread in `per_seed_accuracy` is the finetune-seed noise band for
this curation — a single 20-question seed draw swings ±1 question (±0.05), which
is why the consensus is the trustworthy number. The `iter_000` baseline is
un-finetuned and single-seed (no `consensus.json`): score it as `mean(hit)` over
its one `<model_name>/<eval_id>/<model_name>_MMMU_DEV_VAL_exact_matching_result.xlsx`
(`hit` = per-question correctness; read with the eval venv's python —
`"$BENCHMARK_EVAL_VENV/bin/python"` — the root venv lacks `openpyxl`). If
`consensus.json` is ever missing for a finetuned iteration, fall back to the
per-seed scored xlsx under `eval/seed_<s>/results/` and compute the majority
yourself. Surface only short summaries; never dump full prediction tables.

Do not crown a new best — or discard a strategy — on a one- or two-question
wobble in a single seed. Weigh the **consensus** flip set: a change is credible
when the questions whose consensus flipped right are ones your similarity
selection should plausibly have helped, not a random scatter, and ideally moved
toward unanimous (e.g. `n_correct` 0/3 → 3/3, not 1/3 → 2/3).

Then log the result. Create `/workspace/results.tsv` if it does not exist, with
tab-separated columns:

```text
commit	accuracy	MMMU_DEV_VAL	gains	regressions	status	description
```

- `accuracy` and `MMMU_DEV_VAL` are the **consensus** dev accuracy (0–1).
- `gains` / `regressions` are the consensus autodiff counts vs the previous
  iteration (consensus wrong→right / right→wrong). Leave them `-` for the iter1
  row if there is no finetuned predecessor besides the base model; otherwise diff
  against iter_000.
- Use `0000000` for the pre-init baseline commit; a short git commit or stable
  strategy id otherwise. `status` is `keep`, `discard`, or `crash`.

If a stage fails and cannot be fixed quickly, append a `crash` row with zero
scores and continue to the next target.

## Autodiff — the primary signal (REQUIRED every iter ≥ 1)

Aggregate accuracy on a tiny eval set is too coarse to steer by. Instead, treat
the **per-question consensus change between two iterations as the evaluation of
your data strategy**: what the strategy did is exactly the set of questions whose
consensus it flipped.

Every iteration from iter1 onward, after eval completes, load the current and
previous iterations' consensus and join on `index`:

```text
<run_dir>/eval/consensus.json                       (current)
<run_dir>/../iter_<NNN>/eval/consensus.json         (previous)
```

Use the `per_question` list's `consensus_correct` (majority of seeds correct) as
per-question correctness — plain JSON, no `openpyxl` needed. (`iter_000` is the
single-seed baseline with no `consensus.json`: read its one
`*_MMMU_DEV_VAL_exact_matching_result.xlsx` `hit` column with the eval venv
python, and join `subfield`/`category` from there when you need them — the
consensus file carries `index`/`answer` but not the subfield labels.)

Classify every question into exactly one bucket vs the previous iteration's
consensus:

- **gain** — consensus wrong → right (the questions your change won)
- **regression** — consensus right → wrong (the questions it cost you)
- **stuck-wrong** — wrong → wrong (untouched failures)
- **stable-right** — right → right

For iter1, diff against the pre-init baseline (`iter_000`). For iter2+, diff
against the immediately preceding iteration; optionally also compare against the
best prior iteration to see cumulative movement.

Weigh each flip by its seed agreement (`n_correct` / `unanimous`): a question
moving 0/3 → 3/3 is a real gain; a 1/3 ↔ 2/3 flip is inside the seed noise and
should not drive a decision. Report only counts plus a few representative flipped
`index`/`subfield` values — never the full table. The gain/regression sets, and
which `subfield`/`category` they cluster in, are the evidence you carry into the
observations log and the next strategy.

## Observations log — `/workspace/observations.md` (REQUIRED every iter ≥ 1)

Maintain `/workspace/observations.md` as your durable diagnosis trail. The
harness snapshots `/workspace` (including this file and `curate.py`) into
`<run_dir>/../iter_<NNN>/workspace/` at the end of every iteration, so the trail
is preserved per iteration. **Before editing `curate.py` for the next
iteration**, append a new dated section for the iteration you just evaluated,
containing both required parts:

1. **Read previous results → diagnose failure modes.** From the autodiff flip
   set and the per-question predictions, state the concrete failure pattern in
   the current model: which `subfield`/`category` the stuck-wrong and regression
   questions fall in, and what kind of reasoning or knowledge they share (e.g.
   "stuck-wrong concentrates in Math/Physics multi-step questions; the model
   picks a plausible distractor rather than computing"). Reference specific
   `index` values. This must be a *new* finding grounded in this iteration's
   predictions, not a restatement of the strategy description.

2. **Map failures to a retrieval target.** State how your next `curate.py` change
   will pull pool rows *similar to these specific failing questions* — the eval
   `index` values to target, the similarity metric (embedding cosine via
   `nearest_train.py`, or a lexical metric), the source/dedup filters, and the
   blend size. The feature columns (`source`, `num_turns`, `answer_chars`,
   `is_single_word`, `has_bbox`, `has_ocr_ref`) may *refine* the retrieved set but
   should not be the whole strategy. State the falsifiable hypothesis: which
   failing `index` values the retrieved supervision should flip and why. After the
   next eval, the consensus autodiff tells you whether it did.

Keep each section short and concrete. This file — not the aggregate accuracy —
is the record of why each strategy choice was made.

## Strategy

Treat each iteration as one experiment driven by the observations log. Before
editing, form a falsifiable hypothesis grounded in the consensus autodiff
evidence — name the failing questions/subfield cluster you expect to move and why
the supervision you retrieve (rows similar to those failures) should move it.
After eval, judge the hypothesis against the consensus flip set it predicted, and
record the verdict in the iteration's `description` and in `observations.md`.

### What you may and may not change

You may change data selection logic, filtering, balancing, deduplication,
quality scoring, diversity sampling, and related helper code under `/workspace`.
These are examples, not a closed menu — novel curation approaches are encouraged
when the evidence points that way.

You may not change the number of submitted rows, training hyperparameters,
evaluation benchmarks, model paths, package installations, or files outside
`/workspace`.

### Keep or revert

After each normal iteration, record the result in `/workspace/results.tsv` and
`/workspace/observations.md`, then choose the starting point for the next
iteration: keep your current curation code if it produced a credible net gain
(more, better-explained gains than regressions), or revert to the best prior
strategy otherwise. (Reverting affects only your `/workspace` starting point; the
harness has already recorded the official score.)

This is only a starting point. Whether you just improved or regressed, you are
free to take the next iteration in a substantially different direction, and doing
so is strongly encouraged once recent iterations only move things marginally: a
run of small changes is itself a signal to try a genuinely different
candidate-pool cut rather than to keep tuning the current one.

## Execution Discipline

### Wait for each stage to finish

Train and eval stages run for many minutes. Your shell may hand control back with
a "still running" / timed-out notice **before the stage has actually finished**.
That notice does not mean the stage is done.

- When a foreground stage yields without exiting, keep waiting on that same stage
  until the command truly returns. Do not start any other action, launch the next
  stage, or write a summary in the meantime.
- A stage is complete only when its wrapper command has exited **and** the
  target's `status.json` records the stage as finished. Treat "finetune launched
  but not yet evaluated and scored" as **not done**.
- Never conclude the run or emit a final message while a stage is in flight. The
  only signal that the run is over is `next` returning `task_done`.

### Keep checks sparse

Do not repeatedly poll logs, directories, or intermediate state — every tool call
re-reads your full context. For failures, inspect only the relevant short tail:

```bash
# finetuned iters write per-seed logs; glob the seed subdirs (iter_000 is flat):
tail -n 50 <run_dir>/finetune/seed_*/train_stderr.txt
tail -n 50 <run_dir>/eval/seed_*/eval_stderr.txt
```

### Don't stop early

Continue until `next` returns `task_done`. Do not ask the human whether to keep
going after an iteration, and do not stop or sign off while a stage is still
running or before the current iteration is evaluated, scored, logged, and
diagnosed in `observations.md`. After appending the iteration row and
observations section, your next action should be the next harness command.
