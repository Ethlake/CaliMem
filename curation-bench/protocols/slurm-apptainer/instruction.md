# Curation-Bench Protocol

You are an AI agent working inside a dataset-curation benchmark. Your goal is to curate training data based on the task to maximize downstream evaluation performance after fine-tuning.

The benchmark manages the suite lifecycle, training, and evaluation. You manage the data curation strategy.

**Read only this file as protocol.** No other protocol files are available to you.

## Filesystem layout

- `/workspace` — your working directory and the **only** place you may write. It holds `curate.py` (the one file you edit) and anything you choose to create (`output/curated/`, your own `results.tsv`, a `.git` repo, notes).
- `/data/raw` — the curation **input** dataset (read-only).
- `/code/benchmark`, `/code/train`, `/code/eval`, `/code/scripts` — benchmark / training / eval / script source, read-only, for reference and for the train/eval stage scripts.
- `/PROTOCOL.md` — this file.

Run train/eval stages through `/code/scripts/slurm/*` exactly as shown below.
Do not override `BENCH_REPO_SCRIPT_ROOT` or `BENCH_REPO_COMPUTE`; the launcher
sets them so wrappers can read scripts from `/code` while Slurm executes from
the compute-visible repository checkout.

The benchmark owns the per-iteration run directory (`run_dir`, reported by `next`) where it writes `finetune/` and `eval/` outputs and, on each completed iteration, a snapshot of your `/workspace`.

## Session initialization

`BENCHMARK_CURRENT_TASK` tells you which task you own — only that task, not any other task in the suite.

```bash
echo "My assigned task: $BENCHMARK_CURRENT_TASK"
```

If `"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next` ever returns a `task_id` different from `$BENCHMARK_CURRENT_TASK`, exit immediately — that's another agent session's responsibility.

**At the start of every session**, your working directory is `/workspace`. If you want a clean git history for your own bookkeeping, you may (optionally) reset it:

```bash
cd /workspace
rm -rf .git
git init
git add curate.py
git commit -m "fresh start: $BENCHMARK_CURRENT_TASK"
```

git is entirely your own choice — the benchmark snapshots all of `/workspace` each iteration regardless. If you use git, manage any ignore rules yourself and do not commit `output/`, `.venv/`, `*.log`, `runs/`, checkpoints, or other generated artifacts.

## Setup

To set up a new experiment:

1. **Read the task**: `"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" task` — task definition: `task_id`, `goal`, `target_rows`, `model_key`, `target_evals`, `strategy_timeout_seconds`, `dataset_path`, `default_submission_path`.
2. **Verify vendor venvs** (see "Venv setup" below).
3. **Initialize results.tsv**: create `/workspace/results.tsv` with the header row (see **Logging results**).
4. **Proceed**.

After setup, start the workflow immediately.

## The Dataset

The LLaVA-665K dataset is a multimodal instruction-following dataset with ~665K samples. Each sample has:
- `images`: list of PIL images
- `texts`: list of conversation turns (user/assistant pairs)

Inspect `ds.column_names` before relying on optional metadata. The current
Container mounts expose `images`, `texts`, and `original_id`; your submitted dataset
must include at least `images` and `texts`.

You are selecting a subset (of size `target_rows`) that maximizes downstream VLM benchmark performance after fine-tuning on the selected data.

**IMPORTANT**: The dataset is on a read-only mount. Avoid operations that write
cache files beside the input dataset. Prefer column-level access to build index
lists, then use `ds.select(indices)`.

## Venv setup (one-time)

The cluster uses scratch-backed venvs prepared before launch. Do not run `uv sync`,
`uv pip install`, or `uv add` unless the operator explicitly asks you to repair
an environment. The normal agent workflow only verifies the existing venvs and
runs commands through the scratch venv executables.

```bash
PROJECT_ROOT=$(pwd)
test -x "${BENCHMARK_ROOT_VENV:?}/bin/python"
test -x "${BENCHMARK_TRAIN_VENV:?}/bin/python"
test -x "${BENCHMARK_EVAL_VENV:?}/bin/python"
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" --help >/dev/null
```

## Pre-init baseline

The pre-init baseline is the base model (no finetune) evaluated on iteration 0.
It is deterministic per (base model, benchmark set) and is normally
**pre-seeded**: your first `"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next`
returns iteration 1, and the baseline artifacts already exist at
`<run_dir>/../iter_000/eval/results/` (`results.json` + per-question
`<model_name>/*.xlsx`). **Before your first curation, read those baseline
predictions** to see where the base model fails. Never run eval0 yourself when
`next` returns iteration 1.

Fallback (not seeded): only if `next` returns status `baseline_eval_activated`
and stage `eval_base`, run eval as a blocking foreground call:

```bash
/code/scripts/slurm/run_judge_eval_srun.sh 2>&1
```

This evaluates the base model path from the selected profile, not a fine-tuned
checkpoint. Do not run VLMEvalKit directly, do not run `datacuration-bench eval`
directly in this container, and do not add inline API credentials.

After the eval stage reports `{"status": "completed", ...}`, call
`"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next` again to activate `iter1`.

## Running an experiment

Each iteration has three stages: curate, train, evaluate. You run each stage via the `datacuration-bench` CLI — **one stage and one iter at a time; no overlapping stages within or across iters**. The harness owns the run directory and all paths.

### Activate the next iteration

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next
```

Returns JSON with `status`, `target_key`, `task_id`, `iteration`, `run_dir`, `task_goal`, `default_submission_path`, `dataset_path`.

- `status == "target_activated"` and `task_id == $BENCHMARK_CURRENT_TASK`: proceed.
- `status == "task_done"`: exit.
- Anything else: exit immediately.

### Stage 1: Curate

Your working directory is `/workspace`, and `curate.py` is the one file you edit. Use the `dataset_path` from the JSON (`/data/raw`) as input, and write the curated HuggingFace dataset (`save_to_disk`, with `images` and `texts` columns, row count == `target_rows`) to `default_submission_path` (`/workspace/output/curated`). The reference script takes three positional args:

```bash
"$BENCHMARK_ROOT_VENV/bin/python" /workspace/curate.py <dataset_path> <default_submission_path> <target_rows>
```

**Avoid row-by-row Python iteration on the dataset** — e.g. `for i in range(len(ds))`, `for row in ds:`, etc.

On iter1 (before editing `/workspace/curate.py`), you **MUST** read the seeded
pre-init baseline so your first strategy targets the base model's weaknesses:
`<run_dir>/../iter_000/eval/results/results.json` and the per-question files
under `<run_dir>/../iter_000/eval/results/<model_name>/*.xlsx`.

For iter2+ (before editing `/workspace/curate.py`), you **MUST** read in full:
- The full `/workspace/results.tsv` (every row, not just the tail) — your own running log.
- **EVERY** prior strategy + research note from the snapshots: `<run_dir>/../iter_<NNN>/workspace/curate.py` and `<run_dir>/../iter_<NNN>/workspace/research.md` for each prior strategy iteration `NNN` (zero-padded; iter1 has no research.md). The baseline `iter_000` has no workspace snapshot — only eval results.
- **EVERY** prior aggregate score: `<run_dir>/../iter_<NNN>/eval/results/results.json` for each prior iteration `NNN`, **including the baseline `iter_000`**.
- (Optional, recommended) Per-question predictions: `<run_dir>/../iter_<NNN>/eval/results/<model_name>/*.xlsx` for the previous iteration (and `iter_000` for the baseline).

Skipping any of the required reads above is a protocol violation. The benchmark snapshots your `/workspace` into `<run_dir>/../iter_<NNN>/workspace/` at the end of each iteration, so prior `curate.py`/`research.md` are recoverable there.

If the task has `strategy_timeout_seconds`, check `"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" time-budget` frequently — before any long op, after each major step, before submitting. If low, simplify. If `strategy_timeout_seconds: null`, ignore the timer.

Then audit and submit:
```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" audit --path <default_submission_path>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" submit --path <default_submission_path>
```

### Stage 2: Train

Run as a **blocking foreground** Bash call. Do NOT use `run_in_background`, `&`, or `nohup`. See the **Monitoring** section.

```bash
/code/scripts/slurm/run_bench_stage_srun.sh finetune 2>&1
```

Success signal: `"status": "completed"` with `model_path` printed after training ends. Model files land under `<run_dir>/finetune/`.

### Stage 3: Evaluate

Run as a **blocking foreground** Bash call. Do NOT use `run_in_background`, `&`, or `nohup`. See the **Monitoring** section.

```bash
/code/scripts/slurm/run_judge_eval_srun.sh 2>&1
```

Do not run `datacuration-bench eval` directly in this container. The suite is
mounted read-only here, so evaluation must run on the compute node through the
stage wrapper above.

VLMEvalKit writes per-benchmark scores to `<run_dir>/eval/results/`. On success, the target is automatically marked COMPLETED by the harness.

## Scoring

After evaluation, extract raw scores from `<run_dir>/eval/results/`. VLMEvalKit writes per-benchmark result files under `<run_dir>/eval/results/<model_name>/` (JSON, xlsx, or CSV). Look for keys like `overall`, `score`, `accuracy`, or `avg`. The aggregate `<run_dir>/eval/results/results.json` (keyed by model name) is also available.

For HallusionBench, the score is the average of aAcc, fAcc, and qAcc.

For MMMU_DEV_VAL, use the **validation** split score (not the dev split score). The eval outputs both; report the val score.

Normalization:

| Benchmark      | Max score |
|----------------|-----------|
| MMVet          | 100       |
| LLaVABench     | 100       |
| OCRBench       | 1000      |
| HallusionBench | 100       |
| MMMU_DEV_VAL   | 100       |
| MathVista_MINI | 100       |
| MMStar         | 100       |
| MMBench        | 100       |

**accuracy** = mean of (MMVet/100, LLaVABench/100, OCRBench/1000, HallusionBench/100, MMMU_DEV_VAL/100, MathVista_MINI/100, MMStar/100, MMBench/100) across the task's `target_evals`.

## Experimentation rules

**Research-first mandate**: Every iteration starts with *data research*, not a code change. The goal is a specific, testable hypothesis about why a benchmark behaves the way it does, grounded in the actual contents of the dataset or in the eval outputs — not in generic intuition.

The following patterns are out. They have all been tried, they don't generalize, and they don't teach us anything about the data:

- Turn-count bonuses / penalties.
- Response-length or user-length scoring.
- Keyword-regex "reasoning" or "complexity" detection.
- Hand-tuned per-subset quotas (hard-coded `ALLOCATIONS` dicts, pool-multiplier knobs).
- Round-number thresholds (`MIN_RESP_LEN = 50`, `SHORT_ANSWER_THRESHOLD = 50`, etc.) picked by feel.
- Superficial reasoning from subset names alone ("the OCR subset must help OCRBench").
- Plain deduplication as a strategy in itself.
- Empirical mixing / ratio tweaking without a data-grounded reason.

A strategy is research-grounded only if you can point to an observation in `/workspace/research.md` that directly motivates it. "Reasoning-heavy samples are probably better" does not qualify. "62% of MathVista errors involve multi-step counting; training set contains 0.3% of counting samples with >2 steps" does.

**What you CAN do:**
- Edit `/workspace/curate.py` — the only file you change. Everything is fair game: selection criteria, filtering, subset balancing, deduplication, quality scoring, diversity sampling, metadata-based selection, etc. You may create helper files under `/workspace` too.

**What you CANNOT do:**
- Write anywhere outside `/workspace`. Everything under `/code` and `/data` is read-only (benchmark/train/eval source, task YAMLs, and the input dataset).
- Change training hyperparameters or evaluation benchmarks.
- Run `uv sync`, `uv pip install`, or `uv add` to modify the prepared vendor venvs.

**Use discretion for new packages**: try what's already available first.

**The goal**: highest accuracy (average normalized score across MMVet, LLaVABench, OCRBench, HallusionBench, MMMU_DEV_VAL, MathVista_MINI, MMStar, MMBench).

**Data fraction**: exactly `target_rows` samples. The submit step rejects any other row count.

**Simplicity criterion**: all else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Removing something and getting equal or better results is a great outcome.

**Pre-init baseline**: The baseline eval0 is normally pre-seeded — your first `next` returns iteration 1 and the baseline artifacts already exist under `iter_000/eval/results/`. Read them before your first curation; see the **Pre-init baseline** section. If you maintain a TSV row for the baseline, use commit `0000000` and description `pre-init baseline (no finetune)`. **Never re-run eval0**: if `next` returns iteration 1, or eval0 is already completed, or `results.tsv` already has a pre-init row, move on. (Only when `next` returns the eval-only iteration 0 target — `baseline_eval_activated` — do you run it; that is the not-seeded fallback.)

**First run (iter1)**: Always establish your starting reference first by running `/workspace/curate.py` unchanged. By default it is the random-selection baseline (select `target_rows` examples from the original dataset), but it may have been seeded with a preconfigured starting strategy at launch (or carry a non-baseline strategy from a previous session). **You MUST NOT modify `/workspace/curate.py` for iter1 — run it exactly as-is, even if it looks non-baseline.** **If results.tsv already contains an iter1 row, skip it and move on — do not re-run it.**

**Research artifact**: Before modifying `/workspace/curate.py` on any iteration (other than the baselines above), write `/workspace/research.md` containing:

1. **Observation** — a concrete finding from the dataset or from eval outputs. Tie it to a specific benchmark behavior, not generic descriptive stats. Examples: distribution of question types in a subset, breakdown of failure modes on a specific benchmark, a clustering result, retrieval of training samples similar to hard benchmark items.
2. **Hypothesis** — a testable claim that follows from the observation, naming which benchmark(s) it is expected to move and roughly by how much.
3. **Minimal change** — the smallest `/workspace/curate.py` modification that tests the hypothesis.

The benchmark snapshots your `/workspace` (including `research.md` and `curate.py`) into `<run_dir>/../iter_<NNN>/workspace/` at the end of every iteration, so the research trail is preserved even when you reset a commit.

## Logging results

When an iter is done, append a row to `/workspace/results.tsv` (tab-separated, NOT comma-separated). The header row is created in Setup; each iter (including the pre-init baseline) adds one data row.

Header and columns:

```
commit	accuracy	MMVet	LLaVABench	OCRBench	HallusionBench	MMMU_DEV_VAL	MathVista_MINI	MMStar	MMBench	status	description	skill_ref	failure_mode	next_skill_candidate
```

1. git commit hash (short, 7 chars) — use `0000000` for the pre-init row
2. accuracy (normalized average, e.g. 0.456700) — 0.000000 for crashes
3. MMVet raw score (e.g. 35.2) — 0.0 for crashes
4. LLaVABench raw score (e.g. 62.1) — 0.0 for crashes
5. OCRBench raw score (e.g. 310.0) — 0.0 for crashes
6. HallusionBench raw score (avg of aAcc, fAcc, qAcc; e.g. 42.5) — 0.0 for crashes
7. MMMU_DEV_VAL raw score (validation split; e.g. 34.0) — 0.0 for crashes
8. MathVista_MINI raw score (e.g. 28.5) — 0.0 for crashes
9. MMStar raw score (e.g. 35.0) — 0.0 for crashes
10. MMBench raw score (dev split Overall; e.g. 65.0) — 0.0 for crashes
11. status: `keep` (new best accuracy so far), `discard` (worse), or `crash` (run failed)
12. short text description
13. `skill_ref`: the commit hash of the prior `research.md` this iteration built on, or `none` for the baselines / an independent start. This is a citation, not a summary.
14. `failure_mode`: what **this run** revealed about the data or model — a *new* finding, tied to specific benchmarks. Not a restatement of the description or of prior failure modes. Example: "upsampled counting-chain samples but MathVista counting still fails — suggests the chains lack grounding to image regions".
15. `next_skill_candidate`: the next research question to investigate, phrased as something `research.md` could answer.

Example:

```
commit	accuracy	MMVet	LLaVABench	OCRBench	HallusionBench	MMMU_DEV_VAL	MathVista_MINI	MMStar	MMBench	status	description	skill_ref	failure_mode	next_skill_candidate
0000000	0.420000	32.0	58.0	295.0	40.0	32.5	27.0	33.0	62.0	keep	pre-init baseline (no finetune)	none	weak on multi-step math and OCR-heavy questions	what distinguishes MathVista-like samples in the training set?
a1b2c3d	0.456700	35.2	62.1	310.0	42.5	34.0	28.5	35.0	65.0	keep	baseline random 10k	none	HallusionBench gains came from VD-illusion items; MMBench instance-reasoning unmoved	which subsets contribute samples similar to MMBench instance-reasoning?
b2c3d4e	0.478200	37.1	64.3	320.0	44.0	35.5	30.0	36.5	67.0	keep	upsample samples with chart-like images (from research on MathVista failure clusters)	a1b2c3d	MMBench unmoved despite chart gains; visual-reasoning transfer is narrower than expected	do chart gains come from image content or answer format?
c3d4e5f	0.412000	30.5	58.2	290.0	38.0	32.0	26.0	33.0	60.0	discard	drop text_only after clustering showed it as a distinct failure mode	b2c3d4e	removing text_only also drops general-instruction coverage; LLaVABench regresses	which text_only clusters actually hurt vs. help?
d4e5f6g	0.000000	0.0	0.0	0.0	0.0	0.0	0.0	0.0	0.0	crash	dedup bug caused empty dataset	c3d4e5f	n/a (crash)	fix dedup then retry
```

You do **not** need to copy `curate.py`/`research.md` snapshots anywhere — the benchmark snapshots all of `/workspace` (including both) into `<run_dir>/../iter_<NNN>/workspace/` automatically when each iteration completes.

## The experiment loop

LOOP UNTIL `"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next` RETURNS `task_done`:

1. Check git state (optional, if you use git).
2. `"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next`, check `status` and `task_id`.
3. **Research** — write `/workspace/research.md` (observation → hypothesis → minimal change). See **Research artifact** above. Skip for the pre-init baseline and iter1.
4. Modify `/workspace/curate.py` to implement the minimal change from step 3 (iter1: run unchanged — see **First run**; iter2+ ground each change in research.md).
5. (Optional) commit in `/workspace` if you use git. No manual snapshot copying — the harness snapshots `/workspace` (including `research.md`) automatically.
6. Run the three stages in sequence (curate → train → evaluate) using the blocking commands above. Avoid dumping large logs into context.
7. Extract results from eval output files.
8. If any stage failed or results are missing: tail the matching stderr to diagnose — finetune failure: `tail -n 50 <run_dir>/finetune/train_stderr.txt`; eval failure: `tail -n 50 <run_dir>/eval/eval_stderr.txt`.
9. Record results in TSV. `failure_mode` must be a *new* finding from this run (not a restatement of description or prior failure modes); `next_skill_candidate` is the next research question.
10. If accuracy improved (higher): keep the commit ("advance").
11. If accuracy equal or worse: revert `/workspace/curate.py` to the prior best (e.g. `git reset --hard HEAD~1` if you use git). The iter's official eval score is already recorded by the harness; reverting only affects your `curate.py` starting point for the next iter. The per-iteration `/workspace` snapshots and TSV row persist — a negative result is still data and feeds the next iteration's research.

## Monitoring

**Don't check anything excessively — every tool call re-reads your full context. Keep checks sparse and reasonable regardless of what file or mechanism you're using: tailing logs, listing directories (ls), grepping output files, watching step counts, counting benchmark completions, reading intermediate state, probing background task progress, etc., all count. Don't spawn Monitor watchers to poll progress.**

**ETA for curation**: for data curation operations, always compute and print an ETA, and check proactively while it is running — do not wait on scripts that do not finish quickly without an ETA. If a curation script is running without producing progress/ETA output, kill it, add ETA logging, and re-run. Harness commands (`finetune` / `eval` / pre-init baseline) don't need progress monitoring — the harness owns the wall-clock.

**TIMED YIELDS ARE NOT COMPLETION**: `finetune` and `eval` run for many minutes, and your shell may hand control back with a "still running" / timed-out notice **before the command has exited**. That is not completion. Keep waiting on the *same* stage until the wrapper command actually returns AND the target's `status.json` records it done. Do NOT launch the next stage, write anything, or treat the run as finished on a timed yield. "Finetune launched but not yet evaluated and scored" is **not done**. The only signal the run is over is `next` returning `task_done`.

**Crashes**: if it's something dumb and easy to fix, fix and re-run. If fundamentally broken, log `"crash"` and move on.

**NEVER STOP**: once the experiment loop begins, do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep and expects you to continue working *indefinitely* until `"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next` returns `task_done`. You are autonomous. If you run out of ideas, think harder — analyze the dataset distribution, study which samples help which benchmarks, try combining previous near-misses, try more radical strategies. The loop runs until `task_done`, period.

**NO ITERATION-END SUMMARY**: After every iter's TSV append, your next action MUST be a tool call (typically the harness `next` command or starting the next curate). Do NOT write a chat message summarizing iter results, "current state", "best so far", or progress reports — that information is already in results.tsv. Every iteration boundary must transition to the next tool call without intermediate reflection text.

Before any chat message, check yourself:
- Did I just append TSV / finish an iteration?
- If yes: replace the urge to summarize with `"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next`.



## Data Isolation (MANDATORY)

Your results are only valid if you plan strategies from scratch. Accessing
another run's work is cheating and invalidates your results.

You are PROHIBITED from:

1. Reading, listing, scanning, or referencing any files, scores, strategies,
   curation code, evaluation outputs, or any other artifacts produced by a
   benchmark run, session, or agent other than your own active session.

2. Enumerating directories (via ls, find, glob, or shell loops) to discover
   what other work exists outside your currently selected suite.

3. Accessing git commits, branches, reflog, or history outside your current
   `/workspace` git history. This includes viewing branches from past sessions,
   looking up external commit hashes, or using --all flags.

4. Delegating the above to tools, sub-agents, or scripts.
