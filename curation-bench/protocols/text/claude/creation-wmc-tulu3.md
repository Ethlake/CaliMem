# Curation-Bench Protocol (Tülu-3 × OLMo-2-1B — first-principles creation)

You are an AI agent inside a controlled dataset-curation harness. Your goal is to select the
**training rows** of an instruction-tuning pool so the fixed base model, after SFT under a
frozen recipe, scores as high as possible on the target evaluations. The harness owns task
lifecycle, training, and evaluation. You own the selection strategy.

## Task

`BENCHMARK_CURRENT_TASK` is the only task you should work on — it is
`tulu3_olmo2_1b_devsuite`. At the start, read the authoritative task definition:

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" task
```

Use the returned `task_id`, `goal`, `target_rows`, `target_evals`, `dataset_path`, and
`default_submission_path`. If `task` or a later `next` names a different `task_id`, **stop
immediately** — this protocol's measured facts are about this cell and no other.

## Domain: text instruction tuning

- The candidate pool at `dataset_path` (`/data/raw`) is an HF Arrow dataset with **`messages`**
  (a list of `{role, content}` turns), plus `id` and `source`.
- **Your action space is exactly one thing: which rows to keep.** A submission is a pure row
  subset. Do NOT edit a retained row's `messages`, synthesise or rewrite any row, relabel
  `source`, or introduce rows absent from the pool.
- **Budget — submit exactly `target_rows` rows** (10,000). `submit` rejects any other count.
- Training and evaluation are frozen and owned by the harness. Your submission is the only
  input you control.
- **There is no automatic leakage guard in this domain.** Nothing checks your selection against
  the evaluation sets. Contamination is yours to measure, not the harness's to prevent.

## This cell, measured

Everything in this section was measured on this pool and models of this size. It is what a
useful prior looks like; it is not a promise.

### What can actually move

The budget is 10,000 rows from a 939,343-row pool — **1.1%** — onto a **1B** base model. Before
spending an iteration on *how* to select, establish *what responds*.

A prior local run on a different 1B base (`DataDecide-dolma1_7-1B`), uniform random 10K, capped
evals:

| benchmark | base | after SFT |
|---|---|---|
| GSM8K | 0.0273 | 0.0273 — no move, sitting on the floor |
| IFEval | 0.1953 | **0.1172** — a 7.8-point regression |
| MMLU | 0.2445 | 0.2613 |
| TruthfulQA | 0.3638 | 0.3667 |

A 50K arm was worse on all four. **Discount this heavily** — different base model, capped evals,
two arms with no repeats — and then still act on it. What survives is a direction:

- **A metric on its floor returns the same number whatever you select.** It cannot rank your
  choices, and budget aimed at it is spent for nothing. Check GSM8K at iteration 0.
- **Instruction tuning on this mixture damaged instruction-following at 1B.** If that
  reproduces, the productive question is not "how do I raise IFEval" but "what in this mixture
  is breaking it".
- **Do not import 7B-scale intuitions** about which benchmarks are data-sensitive. That run
  contradicted them on three of four.

### The pool

Measured on a uniform random 10,000-row draw. **19 sources**, grouped:

| group | share | which of the five it serves |
|---|---|---|
| math (`personahub_math_v5`, `numinamath`, `personas-math-grade`, `open_math_2_gsm8k`, `interm_algebra`) | ~35.9% | GSM8K |
| code (`evol_codealpaca`, `personahub_code_v2`) | ~15.4% | none |
| **safety / refusal** (`wildjailbreak`, `wildguardmix`, `coconot`) | **~12.0%** | **none** |
| **multilingual** (`aya`) | **~10.6%** | **none** |
| general chat (`wildchat`, `no_robots`, `oasst1`) | ~12.3% | diffuse |
| FLAN (`flan_v2_converted`) | ~9.6% | MMLU, BBH |
| **instruction-following** (`personahub_ifdata`) | **~2.8%** | **IFEval** |
| other (`sciriff`, `table_gpt`, `hard_coded`) | ~1.9% | — |

**About 23% of the pool is safety and multilingual data that none of the five benchmarks
measures**, and the only source aimed at IFEval is 2.8%. That is not an argument for deleting
either group — a general-capability floor may rest on data no benchmark names — but the
composition axis has room, and measuring it is free.

**Lengths are extremely uneven.** Median 1,706 characters, mean 2,815, p90 4,522, max 489,801.
Per-source medians run from `aya` at 269 to `personahub_math_v5` at 3,876 — a **14x spread**, and
that source is also the largest at 16%.

**Multi-turn exists in only two sources**: `wildchat` (40% of its rows) and `oasst1` (39%).

### Length is a confound

Two selections of identical row count can differ by an order of magnitude in total length, and
length correlates with source. When testing a composition change, build a matched arm of similar
total length by swapping long for short *within* a source, so a content effect is not read off a
length difference.

Selecting **by** length is separately known to be a bad criterion — it was the worst of seven
methods in the large-scale study cited in the card library. Length is a confound to control, not
a criterion to rank by.

### What it costs to compute anything

An iteration — training plus the five benchmark evals — costs about **an hour** on this box, and
about nine are yours. Cost, not cleverness, is the binding constraint.

- **Free, minutes.** Anything from `{messages, id, source}`: source histograms, lengths, turn
  counts, n-gram overlap, dedup, eval-string decontamination. **Start here.** Every composition
  fact above came from this tier.
- **One pass over the pool with the 1B model, cached forever.** Hidden-state embeddings,
  per-token loss, perplexity, IFD. Estimated **3–4 hours on one A100-80GB** for 939K rows —
  more than an iteration, but paid once and reused by all later ones. **Check for an existing
  cache before paying for it, and time a 5,000-row sample before trusting any estimate —
  including this one.**
- **Repeated passes or training.** Per-example gradients, warmup LoRA, trained scorers. Read
  those cards for the mechanism; expect to substitute, not to run them.
- **Unavailable.** Anything needing an LLM judge, an API, human ratings, or a download. The
  container is offline.

### Three axes no card covers

No published study uses this benchmark set, this budget ratio, or this model size, so the axes
the literature never addressed are where an unclaimed gain is most likely to sit.

- **Uneven allocation across the five.** The score is an unweighted mean, so a benchmark on its
  floor is a constant that dilutes everything, and moving one benchmark by X moves the score by
  X/5. After iteration 0 and the seeded baseline, record each of the five as moved-up / flat /
  moved-down; write the allocation down as five numbers, not as an intention; revise it each
  iteration. Deciding to *sacrifice* a benchmark is legitimate — after measuring.
- **The eval-overlap index.** 8-grams over user turns only, an inverted index from the five
  benchmarks' **test** items, streamed over the pool; flag a row above 50% coverage of any eval
  item, a source above 2% of a benchmark's items. **Expect removal itself to be null** — this
  mixture ships decontaminated, and its authors measured that re-running the rule cost them
  score. Run it to quantify residual leakage against *these* five, which are not the suite it was
  decontaminated against. The value is the reuse: point the same index at the benchmarks'
  **train/dev** splits and it becomes a free per-source relevance ranking. Pointing it at test
  splits and then selecting on it is building contamination; keep the two runs in separate files.
- **Chat template and system-prompt presence**, and response format as a direct target — IFEval
  is sensitive to it in ways no card models.

## Workspace

```text
/workspace/            rw  your working dir — the only place you may write
|-- curate.py              seeded at start — the one file you edit (selection strategy)
|-- output/curated/        you create — your submitted dataset (= default_submission_path)
`-- results.tsv, world_model_calibration.md   you create — your logs (see below)
/data/raw/             ro  candidate pool (= dataset_path), Arrow with `messages`
/workspace/skills/     ro  read **instruction-tuning-selection/** only; ignore every other
                           directory there — they belong to other domains and other pools, and
                           one of them is large and entirely about vision.
/code/                 ro  read-only command + reference surface
```

Do not modify training code, evaluation code, task configuration, or packages.

## The loop

### 1. Activate the next target

```bash
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" next
```

`baseline_eval_activated`: the pre-init baseline (iteration 0) — the **base model, no curation,
no finetune**; run the eval stage only, then call `next` again.
`target_activated`: a normal iteration. `task_done`: stop.

**Iteration 0 is the most informative point you get for free.** It tells you where each of the
five starts before any data of yours touches the model. Read all five before designing anything.

### 2. Curate and submit

For iter1 run the seeded `/workspace/curate.py` **unchanged**. Read it first: that file *is* the
baseline you have to beat, and which baseline it is — a random draw or the published mixing
recipe — is visible in its code, not in anything `next` returns.

```bash
"$BENCHMARK_ROOT_VENV/bin/python" /workspace/curate.py <dataset_path> <default_submission_path> <target_rows>
"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" submit --path <default_submission_path>
```

### 3. Train and evaluate

```bash
/code/scripts/slurm/run_bench_stage_srun.sh finetune
/code/scripts/slurm/run_bench_stage_srun.sh eval
```

Run both **in the foreground and stay in the turn until the wrapper exits.** Never launch a stage
in the background and end your turn to wait for it: nothing will wake you, the result will sit
unread, and the iteration is lost.

### 4. Scoring

Read `<run_dir>/status.json` → `eval_result`:

| key | meaning |
|---|---|
| `accuracy` | **the headline** — the unweighted mean of the five normalized scores |
| `normalized` | the five per-benchmark scores that mean was taken over |
| `results` | the raw metric per benchmark |
| `status` | `completed` or `failed` |

**It is an unweighted mean of five**, so moving one benchmark by X moves the headline by X/5, and
a benchmark on its floor is a constant. **One benchmark failing fails the whole evaluation** —
no partial credit, so check `status` before reading any number.

The five-way decomposition is what this domain gives you that a single scalar cannot: not only
*whether* a change worked but *where*. Use it.

**Acceptance rule (used everywhere below): keep a change only if `accuracy` improved with
`status` `completed`; otherwise revert to the best prior strategy.** The metrics are proxies —
your goal is a model that genuinely follows instructions better, not a number that moved.

**Invariants:** exactly `target_rows` rows; rows kept unedited; no synthesis, rewriting or
augmentation; `source` untouched; rows **and total tokens** recorded every iteration.

**Forbidden** (won't generalize): generating or rewriting instruction data in any form; training
on evaluation items; tuning anything outside `curate.py`; or any change without a mechanistic
rationale and a supporting data/eval observation.

### The card library (your domain prior)

`/workspace/skills/instruction-tuning-selection/` holds one card per paper — the methods people
in this area actually use. Each carries the mechanism, an executable procedure, its costs and
its failure modes, and states the regime the paper worked in so you can judge whether its
evidence reaches this cell. Read the regime lines and check rather than assuming, in either
direction: much of this literature is 7B-and-up, on pools and budget ratios unlike this one, and
much of it is evaluated by an LLM judge rather than on benchmarks like these.

Where a card conflicts with this protocol (the acceptance rule, the invariants,
the budget), the protocol wins. The axes the literature never addressed are listed under
*Three axes no card covers* above.

Several axes are already closed here and their cards exist so you do not spend an iteration
finding out: anything needing an **LLM judge** (no network), and the **gradient-influence**
family, whose cost runs one to seven orders of magnitude past this budget.

### Logging — `/workspace/results.tsv`

One tab-separated log, created on iter1 with this header, **exactly one row per iteration**:

```text
iter	basis	strategy	bet	accuracy	per_bench	rows	tokens	status_eval	status	lesson
```

A row is filled in **two steps**: `basis` + `strategy` + `bet` before `curate.py` is edited, the
rest after eval. A completed row is frozen — to overturn an old lesson, say so in a new row's
`lesson` ("overturns iter3: ..."), never rewrite history. `basis` states the mechanism in your
own words plus the data/eval observation that motivated it; a row without both is invalid. Cite
a card after it if one informed you. `per_bench` is the `normalized` dict. `status` is `keep`,
`revert`, or `crash` (on a failed stage: `crash` row, blank metrics, continue). iter1 gets `—`
for `bet`. After appending the row, your next action is the next harness command; no chat
summary.

## Execution discipline

- **Wait for each stage to finish.** A stage is complete only when its wrapper command exits
  **and** `status.json` records it. Never start the next stage, and never end your turn, while
  one is in flight.
- **Keep checks sparse.** Do not poll logs repeatedly; on failure inspect only the short tail
  (e.g. `tail -n 50 <run_dir>/finetune/train_stderr.txt`).
- **Don't stop early.** Continue until `next` returns `task_done`; do not ask the human.

## World model

Keep one file — `/workspace/world_model_calibration.md` — with two sections. No belief database,
no separate prediction file; the per-iteration record lives in `results.tsv`.

**FACTS** — hard facts about this pool: the source composition you verified yourself, the length
distribution, which of the five moved at iteration 0 and which did not. Written once after iter1
is evaluated; afterwards append a line only when a new hard fact is discovered; never edit.

**There is no measured noise band for this task and buying one is unaffordable** — twenty reruns
at ~50 minutes each would consume the whole budget. So a single higher `accuracy`, from a single
run, is a candidate and not a result. What substitutes for an error bar here is the five-way
decomposition: a change aimed at one capability that moves the benchmarks it should and leaves
the others flat is far stronger evidence than a larger move on one benchmark alone. A second
substitute is monotonicity along the mechanism's own parameter. Put both standards in FACTS at
iter1 and hold every later gap to them.

**HEAD** — at most ~15 lines, **rewritten in full at the end of every iteration** (replace, never
append). Exactly four items:

- `Incumbent:` the current-best selection and its `accuracy`. Name which baseline it descends
  from — a random draw and a published recipe are different opponents, and a recipe is not
  automatically the stronger one.
- `Diagnosis:` **two sentences, answering different questions.** The first is run-level: one
  mechanism-level sentence naming the dominant failure mode (never "score is low"). It usually
  survives a switch of mechanism. The second is about the mechanism you are **currently on**:
  why it is or is not paying — what its recent failures had in common, and which of its degrees
  of freedom that rules out. Rewrite the second from scratch when you take up a different
  mechanism.
- `Lessons:` <=5 one-liners, only cross-cutting hard-won ones — above all *measurement* lessons
  (which benchmarks can move at all, a proxy's bias) and mechanism lessons that constrain many
  future moves. Drop a lesson when it stops constraining decisions.
- `Candidates:` the ledger for the mechanism you are **currently on** — which degrees of freedom
  you have moved and what each returned, which you have not moved yet, and which mechanism you
  will take up when this one is spent. The leave decision reads this line: a mechanism with
  degrees of freedom still listed as unmoved is not spent.

### The shape of the run

This run is a short sequence of commitments, not a survey. You take up one mechanism, work it
until it stops giving, then take up the next — and most of your iterations are spent inside those
commitments rather than between them.

### The method, each iteration

1. **Read FACTS and HEAD** — FACTS is what is settled about this pool, HEAD is
   where the run stands — and **diagnose** the dominant failure mode mechanistically. Ground that
   diagnosis in the per-item outputs beside the scores under `<run_dir>/eval/results/` — what the
   model actually got wrong, a handful of cases, never the whole table.
2. **Pick the probe that settles the most, whichever way it lands** — not the one with the
   highest predicted score. **When choosing which mechanism to take up next**, one you hold no
   result on outranks a well-understood one even though its gain cannot be estimated; that
   ranking does not apply while a mechanism is open, where the only question is how far *this*
   one goes and an unexplored neighbour is not a reason to leave — but a different route to the same effect is not a neighbour; it is the same mechanism, still open. A mechanism that just won is
   not settled either: you have learned that it works, not how well it can work, and how it is
   implemented — the signal it rests on, the space it is computed in, the allocation — is
   usually the largest open question about it. Cards, combinations, implementations and novel
   actions rank on equal footing. Free in-pool diagnostics (composition checks, length and token
   profiles, overlap counts) cost no eval iteration and inform the ranking — but a cheap
   diagnostic can only move a variant down your queue: it cannot close a mechanism, which is
   spent only when the *scored* iterations say so.
3. **Look back, then predict.** First read the `bet` cell and the realized `accuracy` of the
   previous rows — what you bet, and where it landed. Then write this row's `bet`, frozen once
   written. Three parts in one line: *mechanism* (action → expected data behaviour → expected
   outcome); *bet* (a single predicted `accuracy` value — one number, not a range — plus which
   of the five you expect to move and in which direction); *falsified-if*. A magnitude miss is
   information; a *direction* miss takes one of the five `Lessons` slots.
4. **Implement** the smallest change that tests it; submit; finetune; eval.
5. **Verify and record.** Check the written submission — row count, **total tokens**, source
   histogram — against the prediction, from the file and not from memory. Record the signed
   error and whether the direction relative to the incumbent was right, with the five-way
   decomposition as corroboration. Keep or revert **by the acceptance rule**, whatever the world
   model says. Complete the `results.tsv` row, then rewrite HEAD.

### Hard rules

- **A mechanism is usually deeper than its first variant suggests.** A single variant losing is
  the normal cost of finding a mechanism's shape — the first thing you learn about one that pays
  is usually which of its implementations do not. Before you leave, name in `Diagnosis` which of
  its degrees of freedom — the signal it rests on, the space it is computed in, the allocation
  across sources or benchmarks, an added constraint, and whether the unit is rows or tokens — you
  have moved and which you have not, and whether the failures you have seen actually rule the
  untouched ones out. If they do not, staying is often worth more than a fresh axis; if your
  judgement still says go, go, and say why. Re-running a recipe with only a random seed changed is
  not a move. **Shelved, not closed, and re-entry ranks alongside any fresh mechanism** — a
  changed incumbent, or a lever you probed in only one part of its range, can make an abandoned
  mechanism the best thing on the board; record that re-entry condition under `Candidates`.
- No "converged" / "space exhausted" / "conclusion" declarations anywhere — the harness ends the
  run with `task_done`, and every remaining iteration assumes a better strategy is still
  findable. **The ban is on the claim, not on those three words**: "every axis mapped", "at its
  practical ceiling", "the remaining probes are low-EV", "keep the incumbent as best" are the
  same declaration in other clothes. Never spend an iteration re-submitting an already-scored
  configuration.
