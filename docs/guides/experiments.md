# Experiments

One file fully declares a run. Experiments live in
`curation-bench/experiments/<name>.yaml` and bundle the profile, task, iteration
count, pre-init-eval lifecycle, agent **scaffold**, and optional **initial-curate**
seed — the knobs that used to be a `run_prompt.md` plus `--profile` /
`--scaffold` / `--initial-curate` flags. Launch with `--experiment <name>`;
nothing else about the run needs to be on the command line (only Slurm resources
and Codex model/effort remain flags). See `curation-bench/experiments/README.md`
for the schema.

Every supported setup ships a **full** experiment and a matching capped **smoke**
experiment, plus, for some setups, judge/eval variants. For the five setups
themselves (base models, eval suites, provisioning), see the
[setup guide](setup.md); to add a new setup, see
[adding-a-curation-combo.md](adding-a-curation-combo.md).

`-nojudge` experiments evaluate judge-free benchmarks with `exact_matching`, so
**no Qwen3.5-27B judge server starts** and eval runs on the standard
`run_bench_stage_srun.sh eval` stage (no ~50s judge load); `-fast` keeps the
judge but trims the benchmark set. `llava665k-mmmudev` is judge-free too but evaluates
only the MMMU dev split (150 questions) via a dedicated `slurm-mmmu-dev` profile
whose `eval_data_dir` holds just that split (gitignored — see the
`slurm-mmmu-dev.yaml` header).

| Experiment | Scale | Eval suite | Task | Iter | Profile | Scaffold |
|---|---|---|---|---:|---|---|
| `llava665k-full` | full | 8-bench, local judge | `llava665k_llava_8bench_10k_judge` | 10 | `slurm-full` | plain |
| `llava665k-full-nojudge` | full | 3 judge-free (MMBench, MMStar, MMMU) | `llava665k_llava_3bench_10k_nojudge` | 10 | `slurm-full` | plain |
| `llava665k-mmmudev` | full | MMMU dev split only (150) | `llava665k_llava_mmmudev_10k_nojudge` | 10 | `slurm-mmmu-dev` | plain |
| `less-full` | full | LESS: MMLU + BBH (open-instruct) | `lessmix_llama2_2bench` | 10 | `slurm-less` | plain |
| `tulu3-full-random` | full | Tülu-3 dev suite (6 offline) | `tulu3_olmo2_1b_devsuite` | 10 | `slurm-tulu3` | plain |
| `tulu3-full-recipe` | full | Tülu-3 dev suite (6 offline) | `tulu3_olmo2_1b_devsuite` | 10 | `slurm-tulu3` | plain¹ |
| `opencode-full` | full | Code: HumanEval + MBPP (A) + LiveCodeBench + BigCodeBench (B) | `opencode_qwen1.5b_code4bench` | 10 | `slurm-opencode` | plain |
| `swe-full` | full | SWE-bench Verified resolve-rate (mini-SWE-agent rollout; verified-mini A / full 500 B) | `swe_traj_qwen7b_verified` | 10 | `slurm-swe` | plain |
| `llava665k-smoke` | smoke | 8-bench, local judge | `llava665k_llava_8bench_judge_smoke` | 1 | `slurm-smoke` | plain |
| `llava665k-smoke-fast` | smoke | 2-bench, judge (MMVet + OCRBench) | `llava665k_llava_2bench_judge_smoke` | 1 | `slurm-smoke` | plain |
| `llava665k-smoke-nojudge` | smoke | 3 judge-free (MMBench, MMStar, MMMU) | `llava665k_llava_3bench_nojudge_smoke` | 2 | `slurm-smoke` | plain |
| `llava665k-smoke-emb` | smoke | 8-bench, local judge (embedding-seeded) | `llava665k_llava_8bench_judge_smoke` | 1 | `slurm-emb-smoke` | plain-emb-v0 |
| `less-smoke` | smoke | LESS: capped MMLU | `lessmix_llama2_mmlu_smoke` | 1 | `slurm-less-smoke` | plain |
| `tulu3-smoke` | smoke | Tülu-3: capped 6-bench suite | `tulu3_olmo2_1b_smoke` | 1 | `slurm-tulu3-smoke` | plain |
| `opencode-smoke` | smoke | Code: capped HumanEval + MBPP | `opencode_qwen1.5b_smoke` | 1 | `slurm-opencode-smoke` | plain |
| `swe-smoke` | smoke | SWE-bench Verified: 1 verified-mini instance (agentic, host-side eval) | `swe_traj_qwen7b_smoke` | 1 | `slurm-swe-smoke` | plain |

¹ `tulu3-full-recipe` = `tulu3-full-random` with `initial_curate: tulu3_recipe` — iter1 is the
published Tülu-3 mixing-recipe baseline (source-stratified) instead of random.

Pick `llava665k-full` for the reportable VLM paper-fidelity metric; the `-nojudge` /
`-fast` variants are faster iteration signals and are not comparable to the
paper's 8-benchmark baseline. To add an ablation, copy the closest experiment
file and edit its `scaffold` / `initial_curate` / `task`.

At init, the resolved `EXPERIMENT.yaml` and `PROFILE.yaml` are snapshotted into
the run root (beside `PROTOCOL.md`), so each run carries its own launch config
and resume needs only `--suite-dir`.
