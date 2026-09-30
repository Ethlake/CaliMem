# Curation-Bench v2

**Curation-Bench** is a benchmark for *data-curation agents*. An LLM agent is
given a raw training pool and a budget, and must select the subset that — after a
fixed training recipe — maximizes downstream evaluation. The harness drives the
loop end to end (curate → train → evaluate → score) across setups spanning
**vision-language, text-instruction, code, agentic-SWE, and biology**, so a
curation strategy can be scored on a common, reproducible footing.

## Lineage

This repository continues two earlier Apache-2.0 curation benchmarks (the license
carries over here); their links are withheld for anonymous review.

**This version adds a biology track** — five domains covering single-cell
transcriptomics and variant-effect prediction — plus the world-model agent
scaffold (`creation-wmc`) and a per-domain lever-card skill library.

## Running it

Two launch paths, depending on the setup:

- **`./locallaunch.sh`** — single-host Apptainer, no scheduler. This is how the
  biology domains run: every stage is CPU-bound or fits one local GPU.
- **`./slurmlaunch.sh` / `./slurmbatchlaunch.sh`** — **Slurm + Apptainer** HPC
  cluster. GPU stages execute via `srun` inside an Apptainer image while the
  curation agent runs on a network-capable node. Required for the VLM / text /
  code / SWE setups.

See [`docs/reference/benchmark-protocol.md`](docs/reference/benchmark-protocol.md)
for the canonical agent loop, scoring, and logging contract, and
[`docs/guides/setup.md`](docs/guides/setup.md) for installation and provisioning.

## Anonymized release

Machine-specific paths were replaced by variables. Set them before launching:

| Variable | Meaning |
| --- | --- |
| `CB_LLM_DATA` | root of the text / code / SWE datasets, models, venvs and caches (used by the `slurm-*` profiles and `configs/swe/*.yaml`) |
| `DATA_AGENT_ROOT` | repo root; profiles expand it (defaults to the checkout) |
| `CB_BIOTASK_ROOT`, `CB_TRAIN_ONLY_ROOT` | canonical single-cell packages and the train-only pools written by `scripts/prepare_biotask_train_only.py` |

Run logs, agent trajectories, datasets and result tables are not included.

## Setup

In a fully provisioned workspace the CLI venvs, datasets, models, eval data, and
SIF are already provisioned under `artifacts/`, so you can launch directly with
the commands below. For a fresh checkout, a new machine, or re-provisioning a
single setup, follow [`docs/guides/setup.md`](docs/guides/setup.md) — it covers
the shared host setup (`uv sync`, build the SIF, sync the vendor venvs) once and
then the per-setup data/model/eval provisioning for each of the five setups, up
to a launchable smoke run.

### Agent CLI versions

Three SIF images live under `artifacts/cache/curation-bench/sif/`:

| Image | Built from | Agent CLI | Used for |
| --- | --- | --- | --- |
| `curation-bench-codex.sif` | `apptainer/codex.def` | Codex 0.123.0 (frozen; never bumped) | every train/eval stage, and the base of the two below |
| `curation-bench-claude.sif` | `apptainer/claude.def` | Claude Code 2.1.190 | all Claude runs reported in the paper |
| `curation-bench-codex-agent.sif` | `apptainer/codex-agent.def` | Codex 0.155.1 | Codex runs (`run_codex_agent_apptainer.sh` defaults to it) |

`run_codex_agent_apptainer.sh` is generated from `run_claude_agent_apptainer.sh`
with only the agent-specific lines swapped (image, credentials, the `codex exec` /
`codex exec resume --last` inner commands, session-id and rate-limit detection), so
the no-Slurm dispatch, binds, and env forwarding stay identical between the two.
Select it with `./locallaunch.sh --agent codex ...` (`batch_codex.sh` mirrors
`batch_sonnet5.sh`). Codex credentials live in a bench-only home:
`CODEX_HOME=~/.codex-cb codex login --with-api-key` (never the shared `~/.codex`).

The two agent images derive from the compute image with `Bootstrap: localimage`,
so a CLI upgrade never changes the training or evaluation environment. The
Claude Code version is pinned to the one every reported run used (each run's
session log under `<run>/_agent/home/.claude/` records it); do not bump it
without re-running. To move Codex, edit the pin in `apptainer/codex-agent.def`
and rebuild that image only:

```bash
DEF=apptainer/codex-agent.def \
SIF=$PWD/../artifacts/cache/curation-bench/sif/curation-bench-codex-agent.sif \
scripts/slurm/build_codex_sif.sh
```

## Experiments

One file fully declares a run. Experiments live in
`curation-bench/experiments/<name>.yaml` and bundle the profile, task, iteration
count, pre-init-eval lifecycle, agent **scaffold**, and optional **initial-curate**
seed. Launch with `--experiment <name>`; nothing else about the run needs to be
on the command line (only Slurm resources and Codex model/effort remain flags).

The benchmark currently supports **five setups**, each a
`(raw dataset, training, eval)` combo with a **full** experiment and a matching
capped **smoke** experiment:

| # | Setup | Domain | Base model | Eval | Dataset paper |
|---|---|---|---|---|---|
| 1 | LLaVA-665K | vlm | LLaVA-1.5-7B | 8 vision benchmarks + local judge | [Liu et al. 2024](https://arxiv.org/abs/2310.03744) |
| 2 | LESS | text | Llama-2-7B | MMLU + BBH (open-instruct) | [Xia et al. 2024](https://arxiv.org/abs/2402.04333) |
| 3 | Tülu-3 mix | text | OLMo-2-1B | Tülu-3 dev suite (6 offline) | [Lambert et al. 2024](https://arxiv.org/abs/2411.15124) |
| 4 | OpenCodeInstruct | code | Qwen2.5-Coder-1.5B-Instruct | HumanEval + MBPP (pass@1) | [Ahmad et al. 2025](https://arxiv.org/abs/2504.04030) |
| 5 | SWE-smith-trajectories | swe | Qwen2.5-Coder-7B-Instruct | SWE-bench Verified resolve-rate | [Yang et al. 2025](https://arxiv.org/abs/2504.21798) |

### Biology track

Five further domains cover single-cell transcriptomics and variant-effect
prediction. They differ from the setups above in three ways: the training recipe
is a *frozen* classical model rather than an LLM finetune, every stage is
CPU-bound (so they launch through `./locallaunch.sh`), and one iteration takes
seconds to minutes rather than hours — which makes them the cheap testbed for
agent-scaffold research.

| Domain | Task | Datasets | Frozen models | Headline metric |
|---|---|---|---|---|
| `sccelltype` | cell-type annotation across technologies / protocols / an open set | `pancreas_crosstech`, `pbmc_crossprotocol`, `pbmc_open_set` | `svm`, `logistic`, `actinn`, `ssvae`, `majority` | `macro_f1` |
| `scpert` | perturbation-response prediction | `norman19`, `frangieh21`, `jiang24`, `mcfaline23` | `cpa`, `latent`, `sams`, `gears`, `biolord` | `cosine_logfc` |
| `scbatch` | batch integration | `immune`, `lung`, `pancreas` | `pca`, `combat`, `harmony`, `cvae`, `mmd` | `overall_score` (bio + batch) |
| `proteinvar` | protein variant effect, **position-disjoint** split | `blat_ecolx`, `cp2c9_human`, `tpmt_human`, `pten_human` | `esm2_ridge`, `aa_property_ridge`, `esm2_mlp` | `spearman` |
| `ncvar` | non-coding variant effect, **chromosome-disjoint** split | `clinvar_splice`, `mpra_hepg2`, `eqtl_grasp` | `dnabert_logistic`, `kmer_logistic` | `auprc` |

The action space is deliberately narrow, so a score change can only come from the
selection itself. `proteinvar` / `ncvar` / `scpert` give the agent exactly one
lever — which training rows (or cells) to keep, at an exact budget; `sccelltype`
and `scbatch` add a second, a boolean gene mask `var['curation_selected']`.
Leakage guards (`eval_positions_seen_in_train`, `train_eval_chromosome_overlap`)
zero the tracked score if a curated set reaches an evaluation position or
chromosome, and every value, column, and dtype outside the action space is
checked for immutability at eval time.

Each domain ships a directory of **lever cards** under `curation-bench/skills/`
(`single-cell-celltype-annotation`, `single-cell-perturbation`,
`single-cell-batch-integration`, `protein-variant-effect`,
`noncoding-variant-effect`) — one mechanism per card, with the conditions under
which it applies and the failure modes that kill it — plus an `_index` that opens
with a *capacity gate*: the ratio of kept rows to model feature dimension, which
decides whether curation can move a given cell at all before an iteration is
spent on it. Cards are advisory; the protocol always wins, and an action on no
card is equally admissible.

For the **full catalog of experiments** — every full/smoke/judge variant with its
exact experiment id, task, iteration count, profile, and scaffold — see
[`docs/guides/experiments.md`](docs/guides/experiments.md). For the schema, see
`curation-bench/experiments/README.md`.

To **add a new task/setup** (a new `(raw dataset, training, eval)` combo), follow
[`docs/guides/adding-a-curation-combo.md`](docs/guides/adding-a-curation-combo.md).

At init, the resolved `EXPERIMENT.yaml` and `PROFILE.yaml` are snapshotted into
the run root (beside `PROTOCOL.md`), so each run carries its own launch config
and resume needs only `--suite-dir`.

## Full-Scale Batch Launch

Use the batch supervisor for runs that need more than the interactive allocation
limit. One invocation launches one suite, one tmux supervisor, and one Slurm job.
To run another suite concurrently, start another invocation with a different
tmux session. Concurrent runs are safe on a shared node: each derives a
per-allocation loopback port for its judge vLLM server, so two `127.0.0.1`
judge servers no longer collide. Do **not** use `--exclusive` for this — it only
makes the holder much harder to schedule (a `--exclusive` holder can sit
`PENDING` for a long time and never start).

The supervisor waits indefinitely for the holder to start (queue time can be
long) and, on agent exit, waits up to `--drain-timeout` seconds (default 7200 =
120 min) for any in-flight `finetune`/`eval` step to finish before releasing the
allocation, so a stray agent exit cannot kill live training. Use
`--keep-allocation` to leave the holder up after the agent exits (release later
with `touch <run_root>/_launch/batch/holder-*.stop` or `scancel`).

```bash
cd ${DATA_AGENT_ROOT}
unset OPENAI_API_BASE

./slurmbatchlaunch.sh --tmux-session dataagent-llava665k-a \
  --new-suite \
  --time 23:59:59 \
  --partition ailab \
  --gres gpu:1 \
  --cpus-per-task 4 \
  --mem-per-cpu 16G \
  --experiment llava665k-full
```

The generated Slurm job only holds the compute allocation. The login-node
supervisor waits for it to run, smoke-checks `srun --jobid`, and then calls
`slurmlaunch.sh --suite-dir <suite_dir> --job-id <batch_jobid>`.

### Full-scale launch by setup

All four setups launch the same way — only `--experiment` (and the tmux session
name) changes. The `ailab` partition is H200, so the default `--gres gpu:1` is
correct; don't pin a GPU type. The example above is setup (1).

```bash
cd ${DATA_AGENT_ROOT}
unset OPENAI_API_BASE
COMMON="--new-suite --time 23:59:59 --partition ailab --gres gpu:1 --cpus-per-task 4 --mem-per-cpu 16G"

# (1) LLaVA-665K — VLM, 8-bench local judge, LLaVA-1.5-7B
./slurmbatchlaunch.sh --tmux-session llava665k-full   $COMMON --experiment llava665k-full

# (2) LESS — text instruction tuning, Llama-2-7B, eval MMLU + BBH
./slurmbatchlaunch.sh --tmux-session less-full        $COMMON --experiment less-full

# (3) Tülu-3 mix — text, OLMo-2-1B, Tülu-3 dev suite (6 offline benchmarks)
#     random baseline (iter1 = random):
./slurmbatchlaunch.sh --tmux-session tulu3-random     $COMMON --experiment tulu3-full-random
#     published-recipe baseline (iter1 = source-stratified Tülu-3 recipe):
./slurmbatchlaunch.sh --tmux-session tulu3-recipe     $COMMON --experiment tulu3-full-recipe

# (4) OpenCodeInstruct — code, Qwen2.5-Coder-1.5B-Instruct, 1K budget, pass@1
#     HumanEval + MBPP (Tier A); LiveCodeBench + BigCodeBench need a code-exec node:
./slurmbatchlaunch.sh --tmux-session opencode-full    $COMMON --experiment opencode-full
```

Each is a multi-hour run (eval0 + ~10 curation iterations + agent time). Run
concurrent setups in separate tmux sessions (as above) — each gets its own Slurm
job and loopback judge port.

### With the proxy loop (`plain-proxy-v0`)

To give the agent a fast, sub-finetune screen — train a few-step proxy model and
score it on a small judge-free MCQ dev split before spending a full finetune —
launch with the `plain-proxy-v0` scaffold and the `proxy-v0` seed. This seeds
`/workspace` with editable `proxy-train.py` + `eval-dev.py` and exposes the
`run_ws_gpu_srun.sh` GPU-dispatch helper.

```bash
cd ${DATA_AGENT_ROOT}
unset OPENAI_API_BASE

./slurmbatchlaunch.sh --tmux-session dataagent-proxy-a \
  --new-suite \
  --time 23:59:59 \
  --partition ailab \
  --gres gpu:1 \
  --cpus-per-task 4 \
  --mem-per-cpu 16G \
  --experiment llava665k-full-proxy
```

The proxy and dev eval are agent-owned (they never touch `results.tsv` or the
official suite state) and time-share the one allocation GPU via `srun --overlap`,
so the agent must sequence them against the official `finetune`/`eval` stages —
the scaffold spells this out. A proxy run is a directional signal only; the agent
still confirms a promising candidate with a real finetune.

### With the embedding retrieval loop (`plain-emb-v0`)

To let the agent select training data by similarity to the eval sets in the
model's own fused representation, launch with the `plain-emb-v0` scaffold and the
`embedding-v0` seed. The contained agent then sees precomputed fused embeddings
(a pooled LLaVA hidden state over image+conversation, for the full pool and all 8
eval sets) read-only at `/data/embeddings`, plus an editable
`/workspace/nearest_train.py` (retrieve pool rows nearest chosen/failing eval
items) and an `/workspace/curate.py` whose iter1 baseline is eval-coverage
retrieval rather than random.

```bash
cd ${DATA_AGENT_ROOT}
unset OPENAI_API_BASE

./slurmbatchlaunch.sh --tmux-session dataagent-emb-a \
  --new-suite \
  --time 23:59:59 \
  --partition ailab \
  --gres gpu:1 \
  --cpus-per-task 4 \
  --mem-per-cpu 16G \
  --experiment llava665k-full-emb
```

The `/data/embeddings` bind is gated to this seed, so other scaffolds are
unaffected; the embeddings are row-aligned to the enriched arrow that the
`llava665k-full-emb` experiment's `slurm-full` profile already uses. Retrieval and any
coverage screen are agent-owned hypotheses — embedding nearness is a proxy for
training influence, so the agent still lets the eval decide.

## Command Options

```bash
./slurmlaunch.sh --job-id JOBID (--new-suite | --suite-dir PATH) [options]
./slurmlaunch.sh JOBID (--new-suite | --suite-dir PATH) [options]
```

Common options:

- `--experiment NAME`: the experiment to launch — `experiments/<name>.yaml` (or
  a path). One file declares the profile, task, iterations, `scaffold`, and
  `initial_curate`. Required with `--new-suite`; not passed on resume (the run's
  saved `EXPERIMENT.yaml` is canonical). To vary scaffold / initial-curate / task,
  edit the experiment file or copy it to a new ablation.
- `--new-suite`: initialize a fresh suite before launching Codex.
- `--suite-dir PATH`: resume exactly this suite. You may also export
  `BENCHMARK_SUITE_DIR`.
- `--model NAME`: override the Codex model used by the contained agent.
- `--effort LEVEL`: override Codex reasoning effort.
- `--dry-run`: print the commands without mutating suite state or launching
  Codex.
- `--skip-srun-smoke`: skip the lightweight `srun hostname` allocation check.
- `--keep-openai-base`: preserve `OPENAI_API_BASE`; by default the launcher
  unsets it for OpenAI's official API.
- `--allow-missing-key`: skip the preflight check for `OPENAI_API_KEY`.

The `scaffold` field in an experiment maps directly to a protocol file. Domains
added later are namespaced by domain —
`curation-bench/protocols/<domain>/slurm-apptainer/<scaffold>.md` (e.g.
`protocols/proteinvar/slurm-apptainer/creation-wmc.md`); the original four
domains read `curation-bench/protocols/slurm-apptainer/<scaffold>.md`. Drop a new
`.md` in the right place to add an ablation. Built-ins:

- `plain`: canonical benchmark protocol only — the control arm.
- `instruction`: canonical protocol plus step-by-step operating guidance.
- `skill`: canonical protocol plus paper-derived skill cards that non-baseline
  strategies should cite and adapt.
- `creation`: first-principles curation — the agent derives its own mechanisms
  rather than picking from a menu.
- `creation-wmc`: `creation` plus a **world model**. The agent keeps one file
  (`world_model_calibration.md`; `world_model.md` in `scpert`) with a `FACTS` section (settled facts about the
  dataset and the frozen model, append-only) and a `HEAD` section rewritten in
  full every iteration (`Incumbent` / `Diagnosis` / `Lessons` / `Candidates`).
  Every iteration writes a *point-value* prediction of the headline metric before
  the run, then records the signed error — so predicted and realized are directly
  comparable. The protocol also fixes the shape of the search: commit to one
  mechanism, work it until its failures share a cause that rules out the moves
  not yet made, then take up the next.

`skill` and any scaffold whose name starts with `creation` bind the whole
`skills/` tree into the container read-only; the protocol tells the agent to read
only its own domain's subdirectory and ignore the rest.

The `initial_curate` field seeds `/workspace` for iter1 from a file or directory
under `curation-bench/curation/` (e.g. `curate.py`, the random baseline; or
`embedding-v0/`, which adds `nearest_train.py`) instead of the default baseline.
It applies on a fresh suite only; resume keeps the agent's existing workspace.

Examples:

```bash
# Fresh smoke-scale local-judge suite.
unset OPENAI_API_BASE
./slurmlaunch.sh 9694257 --new-suite --experiment llava665k-smoke

# Resume a suite (config read back from its EXPERIMENT.yaml snapshot).
./slurmlaunch.sh 9694257 \
  --suite-dir ${DATA_AGENT_ROOT}/artifacts/curation-bench/runs/<suite_id>/shared

# Validate what would run.
./slurmlaunch.sh 9694257 --new-suite --experiment llava665k-smoke --dry-run
```

## Artifacts And Logs

All runtime state is Git-ignored and lives under `artifacts/`. See
[`artifacts/README.md`](artifacts/README.md) for the full run-directory layout —
run root vs the read-only `shared/` subtree, per-iteration targets, the frozen
`_code/` snapshot, and the agent trajectory logs — plus how to select and inspect
a suite.
