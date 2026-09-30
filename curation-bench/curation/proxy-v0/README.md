# proxy-v0 seed — fast sub-finetune signal

Seeded into `/workspace` by `--initial-curate proxy-v0`. Three editable files
plus the baseline curator:

- `curate.py` — the baseline random curator (unchanged). Your real submission.
- `proxy-train.py` — train the **same init checkpoint** for a few steps
  (default 50) on a candidate curated subset.
- `eval-dev.py` — score a checkpoint on a **small judge-free MCQ dev split**.

All three are working baselines you may edit freely.

## Why

The official loop — curate → full finetune → 8-benchmark judge eval — costs
hours per iteration, and its aggregate noise floor (~0.001–0.004) is the size of
the gains you chase. The proxy loop trains far fewer steps on a smaller dev eval
so you can **screen a hypothesis in minutes** before spending a real finetune.

It is a **directional signal only**: it ranks gross differences ("does adding
OCR data help at all?"). It does **not** resolve the small moves the full eval
decides. Always confirm a promising candidate with a real
`run_bench_stage_srun.sh finetune` + eval before trusting it.

## Running (must go through srun — no GPU in your container)

`proxy-train.py`/`eval-dev.py` cannot use the GPU directly: your `/workspace`
container has none. Dispatch them onto the held allocation with the workspace GPU
helper, which binds `/workspace` and runs inside the benchmark image on one GPU:

```bash
# 1) build a candidate subset (edit curate.py first, or reuse your submission)
"$BENCHMARK_ROOT_VENV/bin/python" /workspace/curate.py /data/raw /workspace/output/candidate <target_rows>

# 2) train a 50-step proxy on it
/code/scripts/slurm/run_ws_gpu_srun.sh \
  '"$BENCHMARK_TRAIN_VENV/bin/python" /workspace/proxy-train.py --data /workspace/output/candidate --steps 50'

# 3) score it on the dev split
/code/scripts/slurm/run_ws_gpu_srun.sh \
  '"$BENCHMARK_EVAL_VENV/bin/python" /workspace/eval-dev.py --ckpt /workspace/output/proxy/latest'
```

`eval-dev.py` prints a `dev-proxy mean Overall` and per-benchmark accuracy.

The intended workflow is a **mini tournament, not a single check**: per iteration,
build several candidate subsets (3–5 variants — different source mixes, filters,
quality cuts), curate each to its own dir, proxy-train + dev-eval each, and spend
the one official finetune only on the best-ranking candidate. Keep a short table
of each candidate's `dev-proxy mean Overall`; treat ties (within dev noise) as
ties and break them with mechanistic reasoning. Run the proxies back-to-back on
the single GPU.

## Constraints

- **One GPU, shared.** The allocation holds one GPU by default; a proxy
  `srun --overlap` time-shares it. Do **not** run a proxy while a real
  `run_bench_stage_srun.sh` finetune/eval is in flight — sequence them.
- **Offline.** The compute node has no internet. The init checkpoint and
  benchmark TSVs are local; do not add anything that downloads.
- **Stay inside `/workspace`.** Proxy checkpoints and dev data are written under
  `/workspace/output/`. The suite is read-only.
- The proxy and dev eval are **yours, not the harness's** — they never touch
  `results.tsv` or the official suite state. Keep your own notes if you want to
  track them.
