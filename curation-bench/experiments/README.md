# Experiments

Each `experiments/<name>.yaml` declares one benchmark run in a single file. It is
the only launch input: `slurmlaunch.sh` / `slurmbatchlaunch.sh` take
`--experiment <name>`, and `datacuration-bench init --experiment <name>` builds
the suite from it.

## Schema

```yaml
profile: slurm-full                 # registry name -> profiles/slurm-full.yaml
tasks:
  - llava665k_llava_8bench_10k_judge
iterations: 10
preinit_eval: true                  # seed/run the iter_000 pre-init baseline
preinit_eval_seed: null             # optional; overrides the profile's seed map
scaffold: plain                     # protocols/slurm-apptainer/<scaffold>.md
initial_curate: null                # optional curate.py file / curation/<dir> seed
```

- `profile` (required): machine registry resolved against `profiles/`.
- `tasks` (required): exactly one task per run.
- `scaffold` (default `plain`), `initial_curate` (default none): the agent
  prompt scaffold and the optional `/workspace` seed — the main ablation knobs.
- Descriptive prose is YAML comments only; it is documentation, not agent input.
  The agent's instructions come from the staged scaffold protocol.

Slurm resources (`--time/--partition/--gres`) are **not** here — they are launch
flags on `slurmbatchlaunch.sh`. Smoke runs use `--time 1:59:59`, full runs the
default `23:59:59`.

## Persistence

At suite creation, `init` snapshots the resolved `EXPERIMENT.yaml` and
`PROFILE.yaml` into the run root (`runs/<suite_id>/`, beside `PROTOCOL.md`), so a
run carries its own launch config. Resume (`--suite-dir`) reads scaffold /
initial-curate back from that snapshot via `datacuration-bench config resolve
--suite-dir <dir>`.

## Active experiments

| File | Intended use | Task | Iters | Profile | Scaffold |
|---|---|---|---:|---|---|
Naming convention: `<setup>-<scale>[-<variant>]`, where `setup` ∈
{`llava665k`, `less`, `tulu3`}, `scale` ∈ {`full`, `smoke`, `mmmudev`, …}, and
`variant` captures the eval/loop knob (`nojudge`, `judge`, `emb`, `proxy`,
`random`, `recipe`, `fast`).

| File | Intended use | Task | Iters | Profile | Scaffold |
|---|---|---|---:|---|---|
| `llava665k-full.yaml` | Full-scale 8-benchmark local-judge run (reportable metric) | `llava665k_llava_8bench_10k_judge` | 10 | slurm-full | plain |
| `llava665k-full-nojudge.yaml` | Full-scale judge-free, 3 benchmarks (MMBench, MMStar, MMMU) | `llava665k_llava_3bench_10k_nojudge` | 10 | slurm-full | plain |
| `llava665k-mmmudev.yaml` | Full-scale judge-free, MMMU dev split only (150) | `llava665k_llava_mmmudev_10k_nojudge` | 10 | slurm-mmmu-dev | plain |
| `less-full.yaml` | Full-scale LESS text run (MMLU + BBH) | `lessmix_llama2_2bench` | 10 | slurm-less | plain |
| `tulu3-full-random.yaml` | Full-scale Tülu-3 SFT, random iter1 baseline | `tulu3_olmo2_1b_devsuite` | 10 | slurm-tulu3 | plain |
| `tulu3-full-recipe.yaml` | Full-scale Tülu-3 SFT, published-recipe iter1 baseline | `tulu3_olmo2_1b_devsuite` | 10 | slurm-tulu3 | plain |
| `llava665k-smoke.yaml` | 8-benchmark local-judge launch-path smoke | `llava665k_llava_8bench_judge_smoke` | 1 | slurm-smoke | plain |
| `llava665k-smoke-fast.yaml` | Judge smoke trimmed to MMVet + OCRBench | `llava665k_llava_2bench_judge_smoke` | 1 | slurm-smoke | plain |
| `llava665k-smoke-nojudge.yaml` | Fastest judge-free smoke, 3 benchmarks | `llava665k_llava_3bench_nojudge_smoke` | 2 | slurm-smoke | plain |
| `llava665k-smoke-emb.yaml` | Embedding-seeded local-judge smoke | `llava665k_llava_8bench_judge_smoke` | 1 | slurm-emb-smoke | plain-emb-v0 |
| `less-smoke.yaml` | LESS text smoke (capped MMLU) | `lessmix_llama2_mmlu_smoke` | 1 | slurm-less-smoke | plain |
| `tulu3-smoke.yaml` | Tülu-3 capped 6-bench smoke | `tulu3_olmo2_1b_smoke` | 1 | slurm-tulu3-smoke | plain |

(The `llava665k-mmmudev-tiny*` experiments are cheap MMMU-dev autodiff variants;
see their file headers.)

To add an ablation, copy the closest file and change `scaffold` / `initial_curate`
/ `task` / `iterations`.
