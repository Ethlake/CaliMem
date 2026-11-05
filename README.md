# CaliMem

Code for **CaliMem**, a calibrated memory for data-curation agents.

An LLM agent receives a training pool and a fixed budget. In each iteration it writes a
curated subset, the harness trains a fixed model on that subset and evaluates it, and the
agent sees the score. Biology tasks select 50% of the pool for 15 iterations; the LLM
post-training tasks select 10,000 rows (1.1% / 3.7% / 0.2% of the pool) for 10 iterations,
preceded by an iteration 0 that evaluates the untrained base model.

Two agents are compared on the same tasks:

| Agent | Scaffold | Protocol file |
|---|---|---|
| Basic Agent | `plain` | `calimem/protocols/<domain>/<cli>/plain.md` |
| Agent + CaliMem | `calimem` | `calimem/protocols/<domain>/<cli>/calimem.md` |

`<cli>` is `claude` (Claude Code) or `codex` (Codex CLI). In the LESS and Tülu-3 setups
the CaliMem scaffold is `calimem-less` and `calimem-tulu3`. The OpenHands runs in the paper
are not covered by this repository.

With CaliMem, the agent keeps one memory file, `calibration.md`:

- `FACTS`: settled facts about the data and the model. Append-only.
- `HEAD`: rewritten every iteration (incumbent, diagnosis, lessons, candidates).
- Before each run, the agent writes its basis and a point prediction of the metric in
  `results.tsv`. After the run, it records the signed error (actual − predicted).

## Tasks

### Biology

| Domain | Task | Datasets | Models | Metric |
|---|---|---|---|---|
| `proteinvar` | protein variant effect | `blat_ecolx`, `cp2c9_human`, `tpmt_human`, `pten_human` | `esm2_ridge`, `aa_property_ridge`, `esm2_mlp` | Spearman |
| `ncvar` | non-coding variant effect | `clinvar_splice`, `mpra_hepg2`, `eqtl_grasp` | `dnabert_logistic`, `kmer_logistic` | AUPRC |
| `sccelltype` | cell-type annotation | `pancreas_crosstech`, `pbmc_crossprotocol`, `pbmc_open_set` | `svm`, `logistic`, `actinn`, `ssvae`, `majority` | macro-F1 |
| `scbatch` | batch integration | `immune`, `lung`, `pancreas` | `pca`, `combat`, `harmony`, `cvae`, `mmd` | scIB overall |
| `scpert` | perturbation response | `norman19`, `frangieh21` | `cpa`, `latent`, `sams`, `gears` (`gears` on `norman19` only) | cosine |

The paper's 55 dataset–model tasks are the `*-50pct-{plain,calimem}` experiments. Extra
perturbation datasets (`jiang24`, `mcfaline23`) and the `biolord` model ship in the
training package but are not part of the paper.

The agent sees only the train split. The fixed models are trained on its subset and
scored by the harness.

### LLM post-training

| Setup | Base model | Evaluation |
|---|---|---|
| Tülu-3 mix | OLMo-2-1B | MMLU, GSM8K, BBH, TruthfulQA, IFEval |
| LESS | Llama-2-7B | MMLU, BBH |
| OpenCodeInstruct | Qwen2.5-Coder-1.5B-Instruct | HumanEval+, MBPP+ |

A LLaVA-665K vision setup (LLaVA-1.5-7B, `llava665k-*` experiments) is also included; it
has a `plain` scaffold only and is not part of the paper.

## Repository layout

```
locallaunch.sh            launch one run on a single host (Apptainer)
slurmlaunch.sh            launch one run on a Slurm cluster
slurmbatchlaunch.sh       Slurm batch supervisor
batch_*.sh                run a grid of experiments
artifacts/                run outputs (git-ignored; layout in artifacts/README.md)
calimem/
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
```

## Setup

Host setup, from `calimem/` on a node with internet:

```bash
uv sync --extra dev                   # host CLI venv (`uv run calimem ...`)
scripts/slurm/build_codex_sif.sh      # Apptainer image (apptainer/codex.def; claude.def for Claude Code)
scripts/slurm/sync_vendor_venvs.sh    # vendor venvs under artifacts/cache/calimem/venvs/
```

Datasets, models and eval data are built by `scripts/prepare_*` and
`scripts/prepare_*_eval.sh`; each profile under `profiles/` points at where they
land. Machine-specific paths are variables:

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
./locallaunch.sh --new-suite --experiment ncvar-clinvar-splice-kmer-logistic-50pct-calimem --model <model>
./locallaunch.sh --new-suite --experiment ncvar-clinvar-splice-kmer-logistic-50pct-plain --model <model>
```

Add `--agent codex` for the Codex CLI. `--model` takes the CLI's model id (e.g.
`claude-sonnet-5`, `claude-haiku-4-5`, `gpt-5.3-codex`). Experiment names follow
`<domain>-<dataset>-<model>-50pct-<scaffold>`. `batch_sonnet5.sh` and `batch_codex.sh`
run the `ncvar`, `sccelltype` and `scbatch` grids (set `DOMAINS` for the others);
`batch_codex_llm.sh` runs the three LLM setups.

LLM setups run through the same launcher, one GPU per run:

```bash
./locallaunch.sh --new-suite --experiment tulu3-full-calimem --model <model>
```

`slurmlaunch.sh` / `slurmbatchlaunch.sh` launch on a Slurm cluster and support the Codex
agent only.

The full list of experiments is `calimem/experiments/` (schema in
`calimem/experiments/README.md`).

## Tests

```bash
cd calimem && uv run pytest tests
```

## License

Apache-2.0 (see `LICENSE`).
