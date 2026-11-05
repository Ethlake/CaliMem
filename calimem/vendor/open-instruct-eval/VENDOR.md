# Vendored: open-instruct eval (minimal subset)

Source: https://github.com/allenai/open-instruct (Apache-2.0), `eval/` package
at the parent of commit `cc6fd17df` ("Cleanup eval", which removed `eval/` from
main). Only the MMLU/BBH/TydiQA evaluators + shared helpers are vendored, to
match the on-disk LESS eval data (`GREATS/data/eval`). This is the harness the
LESS paper uses (open-instruct), chosen over lm-evaluation-harness because the
on-disk eval data is in this format and Slurm compute nodes are offline.

Vendored files: eval/{utils,templates,dispatch_openai_requests}.py,
eval/{mmlu,bbh,tydiqa}/run_eval.py, eval/mmlu/categories.py.

Notes:
- MMLU/BBH compute metrics in-process (offline-safe). TydiQA calls
  `evaluate.load("squad")` which fetches from the HF hub — pre-cache it for
  offline compute nodes, or restrict offline runs to MMLU/BBH.
- Run with HF generate (no vLLM); no top-level vllm import.

## Code-domain additions (OpenCodeInstruct setup, 2026-06-20)

- `eval/mbpp/{run_eval,evaluation,execution,mbpp}.py` — vendored from the SAME
  pinned commit (parent of `cc6fd17df`, i.e. `f7f3d3f172...`) for version
  compatibility. Local patches: lazy `vllm` import; a `--data_dir` option that
  loads the `evalplus/mbppplus` test split from a `save_to_disk` dir for offline
  compute nodes (else fetched from the HF hub); fixed the default
  `--chat_formatting_function` to the in-package `eval.templates.*`. In-process
  functional-correctness execution (requires `HF_ALLOW_CODE_EVAL=1`, set by
  `tools/code_evaluation`). `mbpp.py` is upstream's bigcode-style task wrapper —
  not on the `run_eval` path, kept for completeness.
- `eval/livecodebench/run_eval.py`, `eval/bigcodebench/run_eval.py` — NOT from
  open-instruct (those benchmarks ship their own packages). Thin local wrappers
  over the official `lcb_runner` / `bigcodebench` CLIs that emit the same
  `metrics.json` (`{"pass@1": ...}`) contract. Tier B: they fail loudly if the
  package/data is absent, and are validated on a code-exec-capable node (not the
  offline Tier-A smoke).
- HumanEval/HumanEval+ reuse the existing `eval/codex_humaneval` module (pass@1,
  native ChatML chat format) — no new vendoring.

## Text-domain (Tülu-3 dev suite) additions

`eval/{gsm,MATH,ifeval,truthfulqa}/run_eval.py` were vendored from the same
pinned commit for the Tülu-3 task and were not documented above. Two things
about them are worth knowing before touching generation cost:

- **`max_new_tokens` is hardcoded on the HF-generate path in every module**
  (gsm 512 → locally patched to 192, MATH 512, bbh 512, ifeval 2048). MATH has a
  `--max_new_tokens` argparse flag, but it reaches only the **vLLM** branch; the
  HF branch ignores it. So the CLI cannot change the budget for the path we run.
- **`--eval_batch_size` defaults to 1 in all twelve modules.** Upstream always
  supplies it from a shell script, or runs under `--use_vllm` where it is unused.
  `tools/text_evaluation._SPEC` is the caller here and must set it explicitly;
  it had been omitted for IFEval, which cost 4h34m per iteration (30.4 s/prompt,
  84% of the whole eval) until it was set to 16 on 2026-09-01.

Local patch, `eval/gsm/run_eval.py`: `max_new_tokens` 512 → 192. Rationale and
the supporting measurement are in the comment at the call site.
