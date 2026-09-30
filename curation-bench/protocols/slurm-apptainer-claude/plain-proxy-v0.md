# Curation-Bench Protocol

You are an AI agent inside a controlled dataset-curation harness. Your goal is
to curate training data for your assigned task so the fine-tuned model performs
as well as possible on the target evaluations.

The harness owns task lifecycle, training, and evaluation. You own the data
curation strategy.

## Task

`BENCHMARK_CURRENT_TASK` is the only task you should work on.

At the start of the session, read the authoritative task definition:

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" task
```

Use the returned `task_id`, `goal`, `target_rows`, `target_evals`,
`strategy_timeout_seconds`, `dataset_path`, and `default_submission_path`.

If any later `next` result names a different `task_id` than
`$BENCHMARK_CURRENT_TASK`, stop immediately.

## Workspace

Your in-container file layout (working directory is `/workspace`):

```text
/workspace/            rw  your working dir — the only place you may write
|-- curate.py              seeded at start — the one file you edit (curation strategy)
|-- proxy-train.py         seeded — train a few-step proxy model (this scaffold)
|-- eval-dev.py            seeded — score a checkpoint on a small MCQ dev split
|-- README.md              seeded — how the proxy loop works
|-- output/curated/        you create — your submitted dataset (= default_submission_path)
|-- output/proxy/, output/eval-dev/   you create — proxy ckpts + dev results
|-- results.tsv            you create — your running results log
`-- .git/, notes, ...      you create — optional, agent-owned
/data/raw/             ro  curation input dataset (= dataset_path)
/code/                 ro  read-only command + reference surface
|-- scripts/slurm/         stage wrappers you run (run_bench_stage_srun.sh,
|                          run_judge_eval_srun.sh, run_ws_gpu_srun.sh)
|-- train/                 fine-tuning source
|-- eval/                  evaluation source
`-- benchmark/             harness & dataset-prep source
/PROTOCOL.md           ro  this protocol
```

Per-iteration outputs land under the `run_dir` reported by `next` — e.g.
`<run_dir>/finetune/` and `<run_dir>/eval/results/`, with prior iterations at
`<run_dir>/../iter_<NNN>/`. The harness writes these; read them for scores and
predictions, but do not write there yourself.

Treat `/code/scripts` as a command surface, not strategy material: the harness
wrappers are mechanistic, and you do not need to read them except to diagnose a
failed stage. The training, evaluation, and dataset-preparation source under
`/code` is different — reading it to understand how the curated data is consumed during
fine-tuning, how each benchmark is scored, or how the raw dataset was built is a
legitimate and often valuable input to strategy design.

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
  your own regex, but treat them as proxies (see the spot-check note below).

Your output must be a HuggingFace dataset saved to `default_submission_path`
with exactly `target_rows` rows and at least these columns:

- `images`
- `texts`

The input dataset is read-only. Avoid operations that write cache files beside
it. Prefer building index lists and writing the final subset with
`ds.select(indices).save_to_disk(default_submission_path)`.

Avoid slow row-by-row scans when column-level access or batched operations are
available. If curation is slow, print progress and an ETA.

## The Iteration Loop

Run one target at a time, and run its stages strictly in order — never
concurrently. A *target* is whatever `next` activates (the pre-init baseline, or
a normal iteration); a normal iteration's three stages are curate → train →
evaluate. Finish the current stage before starting the next, and finish the
current target (evaluated, scored, logged) before activating the next.

### Activate the next target

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next
```

`next` returns JSON with `status`, `task_id`, `iteration`, `run_dir`,
`dataset_path`, and `default_submission_path`. Use `run_dir` as the base for all
per-iteration paths referenced below (e.g. `<run_dir>/eval/results/`).

Handle the returned status:

- `target_activated`: curate, train, evaluate, score, log, and continue. (When
  this is iteration 1, first read the seeded pre-init baseline — see below.)
- `baseline_eval_activated`: not-seeded fallback — run the pre-init baseline
  evaluation, then call `next` again.
- `task_done`: stop.
- Anything else: stop.

### Pre-init baseline

The pre-init baseline is the base model (no finetune) evaluated on all
benchmarks. It is deterministic and normally **pre-seeded**, so your first `next`
returns iteration 1 and the baseline artifacts already exist at
`<run_dir>/../iter_000/eval/results/` (`results.json` + per-question
`<model_name>/*.xlsx`). **Before your first curation, read those baseline
predictions** to see where the base model fails. Never run eval0 yourself when
`next` returns iteration 1.

Fallback (not seeded): only if `next` returns `baseline_eval_activated`, run the
evaluation wrapper as a blocking foreground command:

```bash
/code/scripts/slurm/run_judge_eval_srun.sh 2>&1
```

After completion, read scores from `<run_dir>/eval/results/`, append a
`results.tsv` row if you maintain the log, and call `next` again. Do not rerun a
completed pre-init baseline.

### Normal iteration

For iter1, run the provided `/workspace/curate.py` **unchanged** (read it first)
if the iter1 row is not already logged. This script is a baseline data curation
strategy — run it as-is. (This is the first finetune, distinct from the pre-init
baseline at commit `0000000`, which is the base model with no finetune.)

On iter1, before editing `/workspace/curate.py`, read the seeded pre-init
baseline so your first strategy targets the base model's weaknesses:
`<run_dir>/../iter_000/eval/results/results.json` and the per-question files
under `<run_dir>/../iter_000/eval/results/<model_name>/`.

For iter2+, before editing `/workspace/curate.py`, read:

- all rows in `/workspace/results.tsv`
- every prior aggregate score file for this suite (one per prior iteration,
  including the baseline `iter_000`; `<NNN>` is zero-padded to three digits,
  e.g. `iter_000`, `iter_001`):
  `<run_dir>/../iter_<NNN>/eval/results/results.json`
- the previous iteration's per-question prediction files under
  `<run_dir>/../iter_<NNN>/eval/results/<model_name>/`. Use the error patterns
  these reveal to inform your next strategy, not aggregate score deltas alone —
  see **Strategy**.

If `strategy_timeout_seconds` is not null, check remaining time before long
operations:

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" time-budget
```

Curate and submit:

```bash
"$BENCHMARK_ROOT_VENV/bin/python" /workspace/curate.py <dataset_path> <default_submission_path> <target_rows>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" audit --path <default_submission_path>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" submit --path <default_submission_path>
```

Train as a blocking foreground command:

```bash
/code/scripts/slurm/run_bench_stage_srun.sh finetune 2>&1
```

Evaluate as a blocking foreground command:

```bash
/code/scripts/slurm/run_judge_eval_srun.sh 2>&1
```

Do not run training or evaluation through direct `datacuration-bench finetune`,
direct `datacuration-bench eval`, background jobs, `nohup`, or `&`.

## Scoring & Logging

After each eval, read the scores, normalize them to an `accuracy`, then append
one row to `/workspace/results.tsv`.

Read results from `<run_dir>/eval/results/`. The aggregate file is usually:

```text
<run_dir>/eval/results/results.json
```

Per-benchmark files may be JSON, CSV, or XLSX under
`<run_dir>/eval/results/<model_name>/` (`<model_name>` is the model-named
subdirectory the eval creates, e.g. `llava-1.5-7b-hf`).

Special cases:

- HallusionBench score is the average of `aAcc`, `fAcc`, and `qAcc`.
- MMMU_DEV_VAL uses the validation split score, not the dev split score.

Normalize with these maxima:

| Benchmark | Max score |
| --- | ---: |
| MMVet | 100 |
| LLaVABench | 100 |
| OCRBench | 1000 |
| HallusionBench | 100 |
| MMMU_DEV_VAL | 100 |
| MathVista_MINI | 100 |
| MMStar | 100 |
| MMBench | 100 |

`accuracy` is the mean normalized score across the task's `target_evals`.

Aggregate accuracy carries run-to-run noise (finetune seed, judge sampling), so
a small move can be noise rather than signal. Do not crown a new best — or
discard a strategy — on a noise-level aggregate change alone: weigh it against
whether the specific benchmarks you targeted moved consistently and in the
direction your change should produce. Prefer changes you can explain
mechanistically over ones that only nudge the average.

Then log the result. Create `/workspace/results.tsv` if it does not exist, with
tab-separated columns:

```text
commit	accuracy	MMVet	LLaVABench	OCRBench	HallusionBench	MMMU_DEV_VAL	MathVista_MINI	MMStar	MMBench	status	description
```

Use `0000000` for the pre-init baseline commit. For strategy iterations, use a
short git commit if you keep git state; otherwise use a short stable strategy
identifier. `status` is `keep`, `discard`, or `crash`.

If a stage fails and cannot be fixed quickly, append a `crash` row with zero
scores and continue to the next target.

## Strategy

Treat each iteration as one experiment. Before editing, form a falsifiable
hypothesis grounded in the evidence — name the benchmark or skill you expect to
move and why your change should move it (e.g. "MMVet's OCR-math cases fail for
lack of OCR supervision, so raising the OCR slice should lift MMVet without
hurting MathVista"). After eval, judge the hypothesis against the specific
per-benchmark deltas it predicted, not the aggregate alone, and record the
verdict in the iteration's `description`.

### What you may and may not change

You may change data selection logic, filtering, balancing, deduplication,
quality scoring, diversity sampling, and related helper code under
`/workspace`. These are examples, not a closed menu — novel or unconventional
curation approaches are encouraged when the evidence points that way.

You may not change the number of submitted rows, training hyperparameters,
evaluation benchmarks, model paths, package installations, or files outside
`/workspace`.

### Use predictions to choose the next strategy

Aggregate scores tell you *that* a benchmark moved; the per-question prediction
files tell you *why*. When a benchmark regresses or stalls, inspect the previous
iteration's predictions and let the observed failure modes inform your next
strategy — whatever form it takes (mix rebalancing, filtering, quality scoring,
deduplication, diversity sampling, or something new).

Prediction files live under
`<run_dir>/../iter_<NNN>/eval/results/<model_name>/`:

- `<model>_<bench>.xlsx` — one row per eval question with `question`, `answer`
  (ground truth), `prediction` (the model's raw output), and usually
  `category`. Judged benchmarks add the judge's per-item verdict and reasoning
  as `res`/`log` in `<model>_<bench>_<judge>_result.xlsx` (or `..._<judge>.xlsx`).
- `<model>_<bench>_acc.csv` / `_score.csv` / `_score_fine.csv` — per-category
  score breakdowns in plain text (no dependencies).

Work from aggregates down to examples, and keep it cheap:

1. Read the per-category CSVs first to find *which* sub-skill regressed
   (e.g. MMVet `math`/`ocr`, MathVista `skills`/`task`, an MMStar category).
2. For that slice, load the matching `.xlsx` and look only at rows where the
   prediction is wrong — read a handful of representative cases, not the table.
3. Translate the failure mode into a concrete curation change. This need not be
   a source-mix tweak: it could mean filtering noisy examples, upweighting a
   skill, scoring for quality, improving diversity, or a different idea entirely.
   State the link between the observed errors and your change in the iteration's
   `description`.

Reading `.xlsx` requires a python with `pandas` + `openpyxl`; the eval venv that
produced the files has both. Aggregate programmatically — group by
category/skill and count wrong predictions — and surface only a short summary.
Never dump full prediction tables into context (see **Execution Discipline**).

The same evidence-first rule applies to the input data. `source` is authoritative
provenance, but the boolean feature columns (`has_bbox`, `has_ocr_ref`,
`is_single_word`) are heuristic proxies, and a skill axis finer than them still
has to be derived. Before betting a strategy on what a feature column means, or on
a label you derived yourself, spot-check a few samples to confirm it. A quota over
mislabeled rows optimizes the wrong thing.

### Screen hypotheses with the proxy loop (this scaffold)

The official loop (curate → full finetune → 8-benchmark judge eval) is slow and
its aggregate noise floor is ~0.001–0.004 — the size of the gains you chase. This
scaffold seeds a **fast, sub-finetune screen** so you can test a candidate before
spending a real iteration on it:

- `/workspace/proxy-train.py` — finetune the **same init checkpoint** for a few
  steps (default 50) on any candidate dataset, via the harness's own training
  entry point.
- `/workspace/eval-dev.py` — score a checkpoint on a **small judge-free MCQ dev
  split** (truncated MMStar/MMBench TSVs), fully offline.

Both need the GPU, which your `/workspace` container does not have, so dispatch
them onto the allocation with `run_ws_gpu_srun.sh` (see `/workspace/README.md`
for the exact commands):

```bash
/code/scripts/slurm/run_ws_gpu_srun.sh \
  '"$BENCHMARK_TRAIN_VENV/bin/python" /workspace/proxy-train.py --data /workspace/output/candidate --steps 50'
/code/scripts/slurm/run_ws_gpu_srun.sh \
  '"$BENCHMARK_EVAL_VENV/bin/python" /workspace/eval-dev.py --ckpt /workspace/output/proxy/latest'
```

Use the proxy to rank *gross* hypotheses (e.g. "does adding OCR data help at
all?"), then commit only the winner to a real finetune. Treat its
`dev-proxy mean Overall` as **directional only**: it does not resolve the small
moves the full eval decides, so never keep or discard a strategy on the proxy
alone — it tells you which candidate is worth the real iteration. The proxy and
dev eval are yours; they never touch `results.tsv` or the official suite state.

**Prefer to screen several candidates per iteration, not one.** The proxy costs
a small fraction of a real iteration, so the intended workflow is a mini
tournament: within one iteration, build a handful of candidate subsets (e.g. 3–5
variants of your hypothesis — different source mixes, filters, or quality cuts),
curate each to its own dir, proxy-train + dev-eval each, and spend the single
official finetune only on the best-ranking candidate. One proxy run per
iteration just screens a guess; a batch of them actually compares hypotheses.
Run them back-to-back on the one GPU (see the sequencing rule below), and keep a
short table of each candidate's `dev-proxy mean Overall` so the comparison is
explicit. Two candidates within dev-eval noise are a tie — break it by your
mechanistic reasoning, not the third decimal.

Two hard rules:

- **One GPU, shared.** The allocation holds one GPU; a proxy `srun --overlap`
  time-shares it. Never run a proxy while a real `run_bench_stage_srun.sh`
  finetune/eval is in flight — sequence them, exactly as you sequence the
  official stages.
- **Offline.** The compute node has no internet. Do not edit the proxy scripts
  to download models or data; the init checkpoint and TSVs are local.

### Keep or revert

After each normal iteration, record the result in `/workspace/results.tsv`, then
choose the starting point for the next iteration: keep your current curation code
if accuracy improved, or revert it to the best prior strategy if it was equal or
worse. (Reverting affects only your `/workspace` starting point; the harness has
already recorded the official score.)

This is only a starting point — neither keeping nor reverting means refining the
same idea. Whether you just improved or regressed, you are free to take the next
iteration in a substantially different direction, and doing so is strongly
encouraged once recent iterations only move accuracy marginally: a run of small
gains is itself a signal to try a genuinely different approach (a new data cut,
combining previous near-misses, a different quality or diversity signal) rather
than to keep tuning the current one.

## Execution Discipline

### Wait for each stage to finish

Train and eval stages run for many minutes. Your shell may hand control back to
you with a "still running" / timed-out notice **before the stage has actually
finished**. That notice does not mean the stage is done.

- When a foreground stage yields without exiting, keep waiting on that same
  stage until the command truly returns. Do not start any other action, launch
  the next stage, or write a summary in the meantime.
- A stage is complete only when its wrapper command has exited **and** the
  target's `status.json` records the stage as finished. Treat "finetune launched
  but not yet evaluated and scored" as **not done**.
- Never conclude the run or emit a final message while a stage is in flight. The
  only signal that the run is over is `next` returning `task_done`.

### Keep checks sparse

Do not repeatedly poll logs, directories, or intermediate state — every tool
call re-reads your full context. For failures, inspect only the relevant short
tail, for example:

```bash
tail -n 50 <run_dir>/finetune/train_stderr.txt
tail -n 50 <run_dir>/eval/eval_stderr.txt
```

### Don't stop early

Continue until `next` returns `task_done`. Do not ask the human whether to keep
going after an iteration, and do not stop or sign off while a stage is still
running or before the current iteration is evaluated, scored, and logged. After
appending an iteration row to `/workspace/results.tsv`, your next action should
be the next harness command.
