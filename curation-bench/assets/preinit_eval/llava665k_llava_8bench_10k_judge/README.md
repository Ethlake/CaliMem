# Pre-init eval0 seed — `llava665k_llava_8bench_10k_judge`

Tracked baseline eval(0) artifacts used to seed `iter_000` for the full
8-benchmark local-judge task. The base-model eval is deterministic per
`(base model, benchmark set)`, so it is captured once and reused as the eval0
seed instead of being re-run live each suite (`preinit_eval: true`). Suite init
copies `iter_000/eval/` here into the run's `iter_000/eval/`, marks it
`evaluated`, and the agent starts at iter1.

Referenced by `curation-bench/profiles/slurm-full.yaml` →
`preinit_eval_seed_map`. The resolver
(`benchmark.tools.suite._resolve_seed_eval_dir`) accepts this directory and
locates `iter_000/eval/results/results.json`.

## Provenance

- **Source run:** `artifacts/curation-bench/runs/20260616T011132_458750_codex/shared/iter_000/eval`
- **Base model:** `llava-1.5-7b-hf` (`llava-1.5-7b-init`)
- **Benchmark set (8):** MMBench, MMMU_DEV_VAL, MMStar, MathVista_MINI,
  HallusionBench, OCRBench, MMVet, LLaVABench
- **Judge:** local Qwen3.5-27B (LLaVABench scored via OpenAI judge)
- **Aggregate:** ~28.96 (comparable to the paper pre-init baseline 28.95)

## What is tracked here

- `iter_000/eval/results/results.json` — aggregate scores (read by the harness)
- `iter_000/eval/results/llava-1.5-7b-hf/**/*.xlsx`, `*.csv`, score `*.json` —
  per-question predictions and per-benchmark breakdowns (read by the agent)

## What was excluded

- `*.pkl` — VLMEvalKit intermediate judge caches (regenerable, unread once
  seeding is terminal)
- `eval_stdout.txt`, `eval_stderr.txt` — run logs

Flat result symlinks that VLMEvalKit writes under
`results/llava-1.5-7b-hf/` (absolute links into the timestamped working dir)
were dereferenced into real files so this asset is self-contained and survives
cleanup of `artifacts/`.
