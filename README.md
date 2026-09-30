# CaliMem

Code for **CaliMem**, a calibrated memory for data-curation agents.

An LLM agent receives a training pool and a fixed budget (50% of the pool). In each
iteration it writes a curated subset, the harness trains a fixed model on that subset
and evaluates it, and the agent sees the score. The loop runs for 15 iterations.

Two agents are compared on the same tasks:

| Agent | Scaffold | Protocol file |
|---|---|---|
| Basic Agent | `plain` | `curation-bench/protocols/<domain>/<cli>/plain.md` |
| Agent + CaliMem | `creation-wmc` | `curation-bench/protocols/<domain>/<cli>/creation-wmc.md` |

`<cli>` is `claude` (Claude Code) or `codex` (Codex CLI).

With CaliMem, the agent keeps one memory file, `world_model_calibration.md`
(`world_model.md` in `scpert`):

- `FACTS`: settled facts about the data and the model. Append-only.
- `HEAD`: rewritten every iteration (incumbent, diagnosis, lessons, candidates).
- Before each run, the agent writes its basis and a point prediction of the metric in
  `results.tsv`. After the run, it records the signed error (actual − predicted).

Ablations of CaliMem:

| Scaffold | Memory file | Basis before the run | Prediction |
|---|---|---|---|
| `creation-wmc-memonly` | yes | no | no |
| `creation-wmc-nopred` | yes | yes | no |
| `creation-wmc-nomem` | no | no | yes |

## Tasks

### Biology

| Domain | Task | Datasets | Models | Metric |
|---|---|---|---|---|
| `proteinvar` | protein variant effect | `blat_ecolx`, `cp2c9_human`, `tpmt_human`, `pten_human` | `esm2_ridge`, `aa_property_ridge`, `esm2_mlp` | Spearman |
| `ncvar` | non-coding variant effect | `clinvar_splice`, `mpra_hepg2`, `eqtl_grasp` | `dnabert_logistic`, `kmer_logistic` | AUPRC |
| `sccelltype` | cell-type annotation | `pancreas_crosstech`, `pbmc_crossprotocol`, `pbmc_open_set` | `svm`, `logistic`, `actinn`, `ssvae`, `majority` | macro-F1 |
| `scbatch` | batch integration | `immune`, `lung`, `pancreas` | `pca`, `combat`, `harmony`, `cvae`, `mmd` | scIB overall |
| `scpert` | perturbation response | `norman19`, `frangieh21`, `jiang24`, `mcfaline23` | `cpa`, `latent`, `sams`, `gears`, `biolord` | cosine |

The agent sees only the train split. The fixed models are trained on its subset and
scored by the harness.

### Language and vision

| Setup | Base model | Evaluation |
|---|---|---|
| Tülu-3 mix | OLMo-2-1B | Tülu-3 dev suite |
| LESS | Llama-2-7B | MMLU, BBH |
| OpenCodeInstruct | Qwen2.5-Coder-1.5B-Instruct | HumanEval, MBPP |
| SWE-smith trajectories | Qwen2.5-Coder-7B-Instruct | SWE-bench Verified |
| LLaVA-665K | LLaVA-1.5-7B | vision benchmarks |

## Repository layout

```
locallaunch.sh            launch one run on a single host (Apptainer)
slurmlaunch.sh            launch one run on a Slurm cluster
slurmbatchlaunch.sh       Slurm batch supervisor
batch_*.sh                run a grid of experiments
curation-bench/
  experiments/            one YAML per run: profile, task, iterations, scaffold
  protocols/              agent instructions per domain and scaffold
  profiles/               data, model and environment paths
  src/benchmark/          harness: CLI, suite state, evaluation wrappers
  vendor/curation-train/  training and evaluation code for every domain
  vendor/VLMEvalKit/      vision evaluation
  vendor/open-instruct-eval/  text and code evaluation
  curation/               iteration-1 seed curation scripts
  skills/                 domain reference cards
  apptainer/              container definitions
  scripts/                data preparation and stage runners
  tests/
docs/                     setup guide, experiment catalog, protocol reference
```

## Setup

Follow [`docs/guides/setup.md`](docs/guides/setup.md). Machine-specific paths are
variables:

| Variable | Meaning |
|---|---|
| `DATA_AGENT_ROOT` | repository root (default: this checkout) |
| `CB_LLM_DATA` | datasets, models, venvs and caches for the language setups |
| `CB_BIOTASK_ROOT` | canonical single-cell data packages |
| `CB_TRAIN_ONLY_ROOT` | train-only pools written by `scripts/prepare_biotask_train_only.py` |

Agent CLIs: Claude Code 2.1.190 (`apptainer/claude.def`) and Codex 0.155.1
(`apptainer/codex-agent.def`). Training and evaluation run in the image from
`apptainer/codex.def`.

## Running

One biology run:

```bash
./locallaunch.sh --new-suite --experiment ncvar-clinvar-splice-kmer-logistic-50pct-creation-wmc --model <model>
./locallaunch.sh --new-suite --experiment ncvar-clinvar-splice-kmer-logistic-50pct-plain --model <model>
```

Add `--agent codex` for the Codex CLI. Experiment names follow
`<domain>-<dataset>-<model>-50pct-<scaffold>`. `batch_sonnet5.sh` and `batch_codex.sh`
run the full biology grid.

Language and vision setups run on Slurm:

```bash
./slurmbatchlaunch.sh --new-suite --experiment tulu3-full-creation-wmc <slurm options>
```

The full list of experiments is in [`docs/guides/experiments.md`](docs/guides/experiments.md).

## Tests

```bash
cd curation-bench && uv run pytest tests
```
