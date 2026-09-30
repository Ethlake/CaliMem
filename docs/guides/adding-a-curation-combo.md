# Adding a new (dataset, training, eval) curation combo

A **combo/setup** is `(raw dataset, training code, eval benchmarks)`. The harness
is built so each piece drops into an independent axis — you should never edit
shared orchestration code to add one. Convention: **one self-contained training
script per setup** (do not reuse another setup's `train_*.py`).

This guide is the checklist. Two existing setups are good worked examples to
read in the codebase:
- **Tülu-3** — text domain, *base* model, open-instruct eval.
- **OpenCodeInstruct** — a **new `code` domain**, *instruct* model,
  code-execution eval. Read this one if your setup needs a new domain and/or an
  instruct base model.

This guide is the step-by-step checklist for adding a setup, with the conventions
and hard-won operational rules inline.

## Setup vs. domain — which are you adding?

Most setups **reuse an existing domain** (`vlm` / `text` / `code`) and only drop
the three axes + glue below. A *domain* bundles the dataset schema, the eval
backend, the contamination audit, the training-method family, and the agent
asset defaults for one kind of curation task.

If the modality **or** the eval harness is genuinely new (e.g. the eval
benchmarks need a fundamentally different harness than the existing backends),
you are adding a **domain**, not just a setup. That is additive — you register a
new plugin, you do **not** edit the suite/session/CLI spine — but it is more
surface:

- `core/domain.py`: a `Domain` subclass (set `name`, `required_columns`,
  `default_scaffold`/`default_curate_seed`/`skills_dir`, and `benchmark_max`) +
  a `DOMAIN_REGISTRY` entry.
- usually a dedicated eval backend `tools/<domain>_evaluation.py` (mirroring
  `tools/text_evaluation`'s `run_evaluation(model_path, model_key, eval_config,
  output_dir, *, eval_data_dir)` signature and `{status, results, normalized,
  accuracy, error}` return contract), wired through the domain's
  `run_evaluation`.
- a per-domain **protocol root**
  `protocols/<domain>/slurm-apptainer/<scaffold>.md` — the launcher resolves the
  agent protocol under `protocols/<domain>/` for any non-`vlm` domain (the `vlm`
  domain keeps the flat `protocols/slurm-apptainer/` layout).

The model-registry entry's `domain` must equal the task YAML's `domain`
(validation enforces it). The rest of this guide (the three axes + glue) is the
same whether the domain is new or reused.

## The three axes

### 1. Dataset (declarative)
1. Materialize the pool as an HF Arrow dataset on disk (a `prepare_*_arrow.py`
   under `curation-bench/scripts/`). Text/code setups need a `messages` column
   (list of `{role, content}`); keep provenance/quality columns (`source` / `id`
   / domain-specific signals) so non-random baselines can use them later.
   **Run provisioning inside the SIF, not with a bare host `python`:** the vendor
   venvs' `python` is a symlink to the *container's* interpreter (it dangles on
   the host), so any builder that imports `datasets`/`huggingface_hub` must run
   via `apptainer exec --nv --bind $SCRATCH_ROOT:$SCRATCH_ROOT
   "$SIF" bash -lc "$TRAIN_VENV/bin/python prepare_*.py"`. Provision under the
   **main checkout's** `artifacts/` (the stage container binds only
   `$SCRATCH_ROOT`; a worktree has no `artifacts/`). For a
   multi-million-row source, make the builder **stream + cap** (`--max-rows` /
   `--smoke-rows`) so smoke provisioning stays cheap.
2. Register the path in a profile: `dataset_path_map.<dataset_id>: /abs/path`
   (`curation-bench/profiles/<profile>.yaml`).

### 2. Training (one script per setup)
1. Copy `curation-bench/vendor/curation-train/src/curation_train/train_template.py`
   → `train_<setup>.py`. Edit `DEFAULT_MODEL`, `TRAINING_ARGS`/`SCRIPT_DEFAULTS`
   (the recipe), and `encode_example` (row → `{input_ids, labels, attention_mask}`
   with non-supervised tokens masked to `-100`).
   - **Match the chat format to the base model's type.** For an *instruct* base
     model (e.g. Qwen2.5-Coder-Instruct) encode with the model's **own** chat
     template (`tokenizer.apply_chat_template`), supervising only the assistant
     span; the eval side must prompt with the **same** template
     (`eval.templates.create_prompt_with_huggingface_tokenizer_template`). For a
     *base* model with no template (e.g. OLMo-2) use the literal role-marker
     format the recipe expects
     (`train_tulu3_sft.encode_with_tulu_format`). Verify the mask **once** against
     the real tokenizer — only the assistant content + its end token should be
     supervised.
   - **Adapt batch/warmup to the curation budget** — the paper's full-data
     effective batch (e.g. 2048) can exceed the whole pool at a 1K budget; scale
     `gradient_accumulation_steps` and prefer `warmup_ratio` over a fixed warmup
     step count.
2. Register the method in `runner.py`:
   - add an alias group returning `"<setup>"` in `_resolve_method`;
   - add `elif method == "<setup>":` setting `train_script = .../train_<setup>.py`
     and `fixed_args = None` (config-json-driven — the script owns its recipe).
3. The script is launched as `--config_json <path> --output_dir <dir>`; it reads
   `{method, data_path, model_name_or_path, extra:{...}}` and writes a complete,
   loadable HF checkpoint to `output_dir` (merge LoRA first). The recipe lives in
   the script; per-task overrides come via the task YAML's `training_config.extra`.
   **Persist a greedy `generation_config`** after saving (generation-based evals
   call `generate(temperature=0)`; a checkpoint that inherited `do_sample=True`
   throws and returns empty — silent near-zero scores).

   > Legacy trainers (`llava`, `smolvlm`, `qwen`, `text-sft`) instead use a
   > non-`None` `fixed_args` dict + `HfArgumentParser` CLI flags. New setups
   > should use the config-json-driven template above.

### 3. Eval benchmarks (declarative)
Each benchmark is a `run_eval` module that follows a fixed contract — a
subprocess that writes `metrics.json` — plus a `_SPEC` entry in the **domain's
eval backend** (`tools/text_evaluation.py`, `tools/code_evaluation.py`, …) giving
its module/subdir/metric-path/scale/flags, and an entry in that domain's
`benchmark_max` (e.g. `TextDomain` / `CodeDomain`). List the chosen benchmarks in
the task's `target_evals` / `eval_config.benchmarks`.

- **Where the module comes from is open-ended:**
  - *In `open-instruct`* → vendor it under `vendor/open-instruct-eval/eval/` from
    a **version-matched** snapshot (keep `templates.py`/`utils.py` compatible) and
    re-apply the local patches (lazy `vllm`, offline switches). Record the source
    commit in `vendor/open-instruct-eval/VENDOR.md`.
  - *Not in `open-instruct`* (e.g. DROP/PopQA → `oe-eval`; AlpacaEval 2 / Tülu-3
    Safety → separate suites; LiveCodeBench / BigCodeBench → their own packages;
    or a brand-new metric) → port or hand-write a `run_eval` that follows the same
    CLI→`metrics.json` contract. If a benchmark needs a fundamentally different
    harness (different deps/orchestration), that is usually the signal you are
    adding a **new domain** with its own `tools/<domain>_evaluation.py` backend
    (see the setup-vs-domain note above) rather than forcing the open-instruct
    shape into an existing backend.
- **Match the eval prompting to the model type** (see axis 2): generation evals
  must prompt with the same chat template the model was trained with. A
  **base-model eval harness mis-prompts an instruct chat model** — line-stops cut
  a regenerated function, single-token stop strings collapse under `[1:]`
  encoding, and unreliable stop-matching leaves a trailing ```` ``` ```` fence
  that won't execute, so the harness silently returns *empty* completions
  (pass@1 = 0). Validate the prompting before trusting the score (see Validate).
- **Capabilities / nodes:** benchmarks needing a remote judge, code execution, or
  network must run on a capable node (visual node / code-exec), not the offline
  compute stage — document which (a "Tier B/C" in the task `goal`, as Tülu-3 and
  OpenCodeInstruct do). For offline compute nodes, pre-cache `evaluate`/`nltk`
  assets next to the eval data and point the env at them (`HF_MODULES_CACHE`,
  `NLTK_DATA`, `HF_EVALUATE_OFFLINE=1`). Confirm any smoke cap flag actually
  truncates.
- **VLM** benchmarks resolve through VLMEvalKit instead; see `tools/evaluation.py`.

## The glue (small, per-combo)
4. `core/model_registry.py`: a `ModelConfig` entry (`domain`, `finetuning_method`).
5. `src/benchmark/tasks/<task_id>.yaml`: `domain`, `model_key`, `dataset.dataset_id`,
   `target_rows`, `target_evals`, `training_config` (+ optional `extra` overrides),
   `eval_config`. Validation requires `task.domain == model.domain` and the
   `model_key` to exist.
6. `profiles/<profile>.yaml`: `dataset_path_map` + `model_path_map` + `eval_data_dir`.
7. `experiments/<name>.yaml`: `profile`, `tasks`, `iterations`, `preinit_eval`,
   `scaffold`, optional `initial_curate` (a baseline seed under `curation/<name>/`).
   For a new domain, also add `protocols/<domain>/slurm-apptainer/<scaffold>.md`.

## Per-task recipe overrides (`training_config.extra`)
`TaskSpec.TrainingConfig.extra` is a free-form dict forwarded into the training
script's `config_json["extra"]` (config-json-driven trainers only). Use it to
tune a setup's recipe per task without editing the script — e.g. a smoke task:

```yaml
training_config:
  max_steps: 4
  extra: { use_lora: true, max_seq_len: 512, gradient_accumulation_steps: 2 }
```

## Validate
- `pytest curation-bench/tests` (host-side).
  Also check the new registrations resolve: the domain, the model, both task
  YAMLs (`load_task_spec`), and `config resolve` emitting the right `BENCH_DOMAIN`.
- Do large/risky work on a worktree branch and **integrate by local merge**.
  `slurmlaunch` / `slurmbatchlaunch` and every `srun` stage run the **main
  checkout**, not a worktree, so the trainer and contained-agent paths are
  validated only by a real run **after merge**.
- **After merge, de-risk finetune AND eval as direct in-container probes** before
  the full agent smoke: a one-shot `srun --partition=ailab --gres=gpu:1 …
  apptainer exec --nv … "$SIF" bash -lc "$TRAIN_VENV/bin/python probe.py"` that
  calls `runner.run_finetune(method=…)` (capped LoRA → confirm a loadable greedy
  checkpoint) and the domain's `…_evaluation.run_evaluation` (base model, capped)
  catches trainer/extraction/metric/dependency bugs in minutes — the same
  main-checkout code the agent runs, without the Codex loop or queue. Gotcha:
  calling `runner.run_finetune` outside the stage wrapper, prepend
  `$TRAIN_VENV/bin` to `PATH` or `shutil.which("accelerate")` resolves a broken
  host binary. (The visual node's P100s lack bf16 — override `bf16:false` via
  `extra` there; the real run uses an A100/H200.)
- **A capped end-to-end smoke experiment on the cluster** (curate → finetune → eval),
  broadened to every eval the task will run. Then **read the numbers**: a 0 from a
  weak/short-trained model with *real attempts* in `predictions.jsonl` is healthy;
  a 0 from empty output or a crash is a bug. For generation evals, **open the raw
  completions, not just pass/fail** — an empty/truncated completion is the
  base-vs-instruct prompting trap above, not a weak model.
- Record decisions in `docs/plans/implementation/<date>-<topic>.md`, update the
  memory index, and add the experiment rows to the top-level `README.md` table.
