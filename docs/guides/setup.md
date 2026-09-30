# Setup & Installation

This guide provisions the Data Agent benchmark from a fresh checkout to a
launchable run. A *setup* is a `(raw dataset, training script, eval benchmarks)`
combination; provision only the setups you intend to run — each section below is
self-contained.

To check that your installation is wired correctly end-to-end **without** a long
job, launch the matching **smoke** experiment — a one-iteration, capped variant
of the setup — and confirm it starts and produces a score. See
[Launch & verify](#launch--verify).

| # | Setup | Domain | Base model | Eval | Dataset paper | Experiments (full · smoke) |
|---|---|---|---|---|---|---|
| 1 | LLaVA-665K | vlm | LLaVA-1.5-7B | 8 vision benchmarks + local judge | [Liu et al. 2024](https://arxiv.org/abs/2310.03744) | `llava665k-full` · `llava665k-smoke` |
| 2 | LESS | text | Llama-2-7B | MMLU + BBH (open-instruct) | [Xia et al. 2024](https://arxiv.org/abs/2402.04333) | `less-full` · `less-smoke` |
| 3 | Tülu-3 mix | text | OLMo-2-1B | Tülu-3 dev suite (6 offline) | [Lambert et al. 2024](https://arxiv.org/abs/2411.15124) | `tulu3-full-random` · `tulu3-smoke` |
| 4 | OpenCodeInstruct | code | Qwen2.5-Coder-1.5B-Instruct | HumanEval + MBPP (pass@1) | [Ahmad et al. 2025](https://arxiv.org/abs/2504.04030) | `opencode-full` · `opencode-smoke` |
| 5 | SWE-smith-trajectories | swe | Qwen2.5-Coder-7B-Instruct | SWE-bench Verified resolve-rate | [Yang et al. 2025](https://arxiv.org/abs/2504.21798) | `swe-full` · `swe-smoke` |

> **Already provisioned?** If you are working in a checkout where the CLI venvs,
> datasets, models, eval data, and the SIF are already present under `artifacts/`,
> skip straight to [Launch & verify](#launch--verify). The steps below are for a
> fresh checkout, a new machine, or re-provisioning a single setup.

---

## Conventions

All generated runtime state lives under the (git-ignored) `artifacts/` tree of
your checkout. Throughout this guide, set:

```bash
REPO=$(git rev-parse --show-toplevel)            # absolute path to your checkout
LD="$REPO/artifacts/curation-bench/local_data"   # where provisioned data lands
```

The `prepare_*` scripts default their output paths to locations under
`$REPO/artifacts/curation-bench/local_data/`, so running them as shown lands the
data where the profiles expect it.

**Profiles hold machine-local absolute paths.** Each setup is launched through a
tracked profile (`curation-bench/profiles/slurm-*.yaml`) whose `dataset_path_map`,
`model_path_map`, and `eval_data_dir` are absolute paths specific to the machine
that created them. On a new machine, edit the profile for your setup so those
three keys point at where you placed the data — the dataset/model keys
(`dataset_id`, `model_key`) must still match the task YAML. If you keep the
default `artifacts/.../local_data/` layout, the only change needed is the leading
path prefix.

---

## Portability

All machine-specific roots are resolved through two environment variables, so the
repo is not pinned to any one cluster:

- **`DATA_AGENT_ROOT`** — the repository root. Defaults to the checkout location
  (profiles derive it from their own path; shell stages from
  `git rev-parse --show-toplevel`). Profiles reference it as `${DATA_AGENT_ROOT}`.
- **`SCRATCH_ROOT`** — the scratch tree bound into the container (HF cache, the
  Apptainer bind mount, external SWE tooling). Defaults to the parent of
  `DATA_AGENT_ROOT`.

Override either to run on your own cluster; nothing else is hardcoded. External
datasets that cannot be redistributed (e.g. LESS/GREATS) are provisioned by you
and pointed at via documented env vars / CLI flags.

---

## Prerequisites

- **Apptainer** — Docker is unavailable on the cluster; all GPU work runs in the
  Apptainer SIF.
- **[`uv`](https://docs.astral.sh/uv/)** — Python project manager (Python 3.12 is
  bootstrapped by `uv`).
- **Git**, **`jq`**.
- **At least one NVIDIA GPU.** VRAM by setup: ≥24 GB for the 7B targets
  (LLaVA-1.5-7B, Llama-2-7B, Qwen2.5-Coder-7B), ≥16 GB for the 1.5B/1B targets.
  The judge (setup 1) and the SWE rollout (setup 5) need a second GPU slice or a
  serial schedule on one GPU.
- **Ample disk.** Full pools dominate (LLaVA-665K, the 5M-row OpenCodeInstruct
  pool, model weights). The smoke variants are cheap (capped, see each section).
- **A Slurm cluster** for the GPU stages (this guide's launch commands target the
  `ailab` partition; adjust for your scheduler).
- **Codex credentials** for agent launches: `~/.codex/auth.json` (from
  `codex login`) plus `OPENAI_API_KEY` inherited in the launch shell. Not needed
  for manual/CLI-only validation.

Quick preflight:

```bash
uv --version && apptainer --version && jq --version && git --version
nvidia-smi -L
```

---

## Host setup (all setups)

Run on a node **with internet** (not an offline compute node). From the repo
root:

```bash
cd "$REPO/curation-bench"

# 1. Build the host CLI venv used to invoke `datacuration-bench`.
uv sync --extra dev

# 2. Build the Apptainer image (Codex agent + in-container vendor venvs).
scripts/slurm/build_codex_sif.sh

# 3. Create the scratch-backed vendor venvs (benchmark / train / eval),
#    pinned to the SIF's /usr/bin/python3.12.
scripts/slurm/sync_vendor_venvs.sh
```

This produces:

- `curation-bench/.venv` — host CLI (`uv run datacuration-bench ...`).
- `artifacts/cache/curation-bench/sif/curation-bench-codex.sif` — the SIF.
- `artifacts/cache/curation-bench/venvs/{curation-bench,curation-bench-host,curation-train,VLMEvalKit}`
  — the vendor venvs.

Validate the install. The three
container-pinned venvs' `python` entries are **symlinks** to the SIF's
interpreter — they resolve only inside the container and dangle on the host by
design — so check that the link exists (`test -L`), not that it is executable;
only `curation-bench-host` has a real host interpreter (`test -x`):

```bash
test -f "$REPO/artifacts/cache/curation-bench/sif/curation-bench-codex.sif"
test -L "$REPO/artifacts/cache/curation-bench/venvs/curation-train/bin/python"
test -L "$REPO/artifacts/cache/curation-bench/venvs/VLMEvalKit/bin/python"
test -L "$REPO/artifacts/cache/curation-bench/venvs/curation-bench/bin/python"
test -x "$REPO/artifacts/cache/curation-bench/venvs/curation-bench-host/bin/python"
```

> Many `prepare_*` scripts import `datasets`/`huggingface_hub`, which only exist
> in the **container's** interpreter (same reason as above). Those scripts must
> run **inside the SIF**. The eval-prep shell scripts (`prepare_*_eval.sh`)
> already do this for you; the per-setup notes call out when an Arrow builder must
> run in-container.

Common shell variables used below:

```bash
SIF="$REPO/artifacts/cache/curation-bench/sif/curation-bench-codex.sif"
TRAIN_VENV="$REPO/artifacts/cache/curation-bench/venvs/curation-train"
# Run a command inside the SIF, binding your checkout so artifacts resolve:
in_sif() { apptainer exec --nv --bind "$REPO" "$SIF" bash -lc "$*"; }
```

---

## Setup 1 — LLaVA-665K (VLM)

**Profiles:** `slurm-full` · `slurm-smoke` — **Tasks:**
`llava665k_llava_8bench_10k_judge` · `llava665k_llava_8bench_judge_smoke`

**Dataset.** Build the Arrow pool from the Hugging Face source:

```bash
cd "$REPO/curation-bench"
uv run python scripts/prepare_hf_llava665k_arrow.py \
  --repo-id csuhan/LLaVA-SFT-665K \
  --output-dir "$LD/llava665k_fresh_arrow" \
  --cache-dir "$LD/hf_datasets_cache"
# Quick smoke pool: add `--max-rows 8 --output-dir "$LD/llava665k_fresh_smoke_arrow"`.
```

(If you instead have the raw LLaVA JSON + images, `prepare_llava665k_arrow.py
--json-path … --image-root … [--missing-image-policy skip]` produces the same
layout — see `scripts/slurm/README.md`.) The `slurm-full` profile points at an
embedding-**enriched** variant of this pool (extra feature columns used by the
retrieval scaffold).

**Model.** Download the base into the profile's `model_path_map` path:

```bash
in_sif "huggingface-cli download llava-hf/llava-1.5-7b-hf \
  --local-dir $LD/models/llava-1.5-7b-init"
```

> The paper uses a weaker *pre-instruction-tuning* init checkpoint; the public
> `llava-hf/llava-1.5-7b-hf` release above is a usable fallback that **inflates
> the pre-init baseline** (see the comment in `profiles/slurm-full.yaml`).

**Eval data.** VLMEvalKit auto-downloads the eight benchmark TSVs into
`eval_data_dir` on first eval; prefetch them so the contamination audit can run
against all eight:

```bash
mkdir -p "$LD/LMUData"
LMUDATA="$LD/LMUData" scripts/slurm/prefetch_lmudata.sh
```

**Judge.** Three benchmarks (LLaVABench, MMVet, MathVista_MINI) need a model
judge; the profiles use a **local Qwen3.5-27B** served in-container by
`run_judge_eval_srun.sh`. Download the judge weights under `$LD/models/Qwen3.5-27B`,
or select a `-nojudge` experiment to skip the judge entirely. Benchmarks:
HallusionBench, LLaVABench, MMBench, MMMU_DEV_VAL, MMStar, MMVet, MathVista_MINI,
OCRBench.

---

## Setup 2 — LESS (text instruction tuning)

**Profiles:** `slurm-less` · `slurm-less-smoke` — **Tasks:**
`lessmix_llama2_2bench` · `lessmix_llama2_mmlu_smoke`

**Dataset.** The LESS 4-source mixture (flan_v2, cot, dolly, oasst1) is converted
from processed JSONL to Arrow:

```bash
cd "$REPO/curation-bench"
uv run python scripts/prepare_lessmix_arrow.py --out "$LD/lessmix_arrow"
# Quick smoke pool: add `--smoke-per-source 4 --out "$LD/lessmix_smoke_arrow"`.
```

`--source-root` (or `LESS_SOURCE_ROOT`) defaults to a repo-local placeholder
under `$LD/less_source`; provision the LESS/GREATS processed sources yourself and
point it there. Columns: `{messages, dataset, id}`.

**Model.** Llama-2-7B (key `llama-2-7b`):

```bash
in_sif "huggingface-cli download meta-llama/Llama-2-7b-hf \
  --local-dir $LD/models/llama-2-7b"
```

**Eval data.** Open-instruct/LESS format (`mmlu/`, `bbh/`, `tydiqa/`) plus
offline metric caches, provisioned in-container:

```bash
scripts/prepare_less_eval.sh
# Writes $LD/less_eval ; override the source via LESS_EVAL_SRC=...
```

---

## Setup 3 — Tülu-3 mix (text)

**Profiles:** `slurm-tulu3` · `slurm-tulu3-smoke` — **Tasks:**
`tulu3_olmo2_1b_devsuite` · `tulu3_olmo2_1b_smoke`

**Dataset.** Convert the Tülu-3 SFT mixture (`allenai/tulu-3-sft-mixture`,
~939K rows) to Arrow:

```bash
cd "$REPO/curation-bench"
# Make the HF parquet shards available (in-container), then convert:
in_sif "huggingface-cli download allenai/tulu-3-sft-mixture --repo-type dataset \
  --local-dir $LD/hf_datasets_cache/tulu-3-sft-mixture"
in_sif "$TRAIN_VENV/bin/python scripts/prepare_tulu3_arrow.py \
  --src $LD/hf_datasets_cache/tulu-3-sft-mixture/data \
  --out $LD/tulu3_sft_arrow"
# Quick smoke pool: add `--smoke-rows 256 --out $LD/tulu3_sft_smoke_arrow`.
```

Columns: `{messages, id, source}` (source-stratified; the `tulu3-full-recipe`
baseline uses the published mixing proportions).

**Model.** OLMo-2-1B (key `olmo2-1b`) — a *base* model with no chat template; the
trainer uses Tülu literal role markers:

```bash
in_sif "huggingface-cli download allenai/OLMo-2-0425-1B \
  --local-dir $LD/models/olmo2-0425-1b"
```

**Eval data.** Tülu-3 dev suite (MMLU, GSM8K, BBH, IFEval, …) with offline metric
and NLTK caches, provisioned in-container:

```bash
scripts/prepare_tulu3_eval.sh
# Writes $LD/tulu3_eval (reuses $LD/less_eval mmlu/bbh symlinks)
```

---

## Setup 4 — OpenCodeInstruct (code)

**Profiles:** `slurm-opencode` · `slurm-opencode-smoke` — **Tasks:**
`opencode_qwen1.5b_code4bench` · `opencode_qwen1.5b_smoke`

**Dataset.** Stream the `nvidia/OpenCodeInstruct` pool (~5M rows). The builder
caps to a bounded default pool; pass `--max-rows 0` for the full 5M:

```bash
cd "$REPO/curation-bench"
in_sif "$TRAIN_VENV/bin/python scripts/prepare_opencode_arrow.py \
  --out $LD/opencode_instruct_arrow"
# Quick smoke pool: add `--smoke-rows 64 --out $LD/opencode_instruct_smoke_arrow`.
```

Columns: `{messages, id, domain, ...}` with ChatML user/assistant turns.

**Model.** Qwen2.5-Coder-1.5B-**Instruct** (key
`qwen2.5-coder-1.5b-instruct`) — an instruct model; training and eval both use its
native ChatML template:

```bash
in_sif "huggingface-cli download Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --local-dir $LD/models/qwen2.5-coder-1.5b-instruct"
```

**Eval data.** HumanEval + MBPP (Tier A, offline pass@1), provisioned
in-container:

```bash
scripts/prepare_code_eval.sh
# Writes $LD/code_eval (codex_humaneval/, mbpp/, and a deferred Tier-B README)
```

LiveCodeBench + BigCodeBench (Tier B) need a code-execution node and are part of
the full eval only.

---

## Setup 5 — SWE-smith-trajectories (swe / agentic)

**Profiles:** `slurm-swe` · `slurm-swe-smoke` — **Tasks:**
`swe_traj_qwen7b_verified` · `swe_traj_qwen7b_smoke`

**Dataset.** The `ticks` split of `SWE-bench/SWE-smith-trajectories`. The builder
**must run inside the SIF** (it imports `datasets`):

```bash
cd "$REPO/curation-bench"
in_sif "$TRAIN_VENV/bin/python scripts/prepare_swesmith_trajectories_arrow.py \
  --out $LD/swesmith_trajectories_ticks_arrow"
# Quick smoke pool: add `--smoke-rows 64 --out $LD/swesmith_trajectories_ticks_smoke_arrow`.
```

Columns include `messages` (a JSON *string* the trainer parses), `instance_id`,
`resolved`, `model`, `traj_id`.

**Model.** Qwen2.5-Coder-7B-**Instruct** (key `qwen2.5-coder-7b-instruct`) —
ChatML instruct model, long (16K-token) agent trajectories:

```bash
in_sif "huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct \
  --local-dir $LD/models/qwen2.5-coder-7b-instruct"
```

**Eval data.** SWE-bench Verified manifest + the `verified-mini` Tier-A slice,
provisioned from a **network node**:

```bash
scripts/prepare_swebench_verified.sh
# Writes $LD/swe_eval (swebench_verified.json + verified_mini_instances.txt)
```

**SWE-specific gotchas.**

- Eval is a **3-stage host-side pipeline** (serve vLLM → mini-SWE-agent rollout →
  SWE-bench grading harness) run via `run_swe_eval_srun.sh`, **not** the standard
  `run_bench_stage_srun.sh eval`.
- Tier-A runnability requires per-instance pre-pulled rollout images **and**
  pre-built grading SIFs. No canonical SWE-bench Verified instance ships
  Tier-A-runnable out of the box, so the smoke slice falls back to a curated
  scikit-learn subset (capped). The script's output documents the per-instance
  rollout-image pull and grading-SIF build recipe; do that provisioning on a
  network node before the SWE eval.

---

## Launch & verify

Once a setup is provisioned, launch it on the `ailab` partition (H200; the
launcher defaults to `--gres gpu:1`, so do not pin a GPU type). See the top-level
[`README.md`](../../README.md) for the full launch reference.

Use the **full** experiment (`<setup>-full`) for a real run, or the **smoke**
experiment (`<setup>-smoke`) — a one-iteration capped variant — to verify the
installation quickly. The two differ only by `--experiment`.

**Batch supervisor (from a login/visual node):**

```bash
cd "$REPO"
unset OPENAI_API_BASE
./slurmbatchlaunch.sh --tmux-session verify-llava \
  --new-suite --time 1:59:59 --partition ailab --gres gpu:1 \
  --cpus-per-task 4 --mem-per-cpu 16G \
  --experiment llava665k-smoke      # full run: --experiment llava665k-full --time 23:59:59
```

**Existing interactive allocation:**

```bash
salloc --nodes=1 --gres=gpu:1 --cpus-per-task=4 --mem-per-cpu=16G \
  --partition=ailab --time=1:59:59
cd "$REPO"
unset OPENAI_API_BASE
./slurmlaunch.sh --job-id "$SLURM_JOB_ID" --new-suite --experiment llava665k-smoke
```

Validate what would run, without launching Codex or needing an allocation (the
job id is ignored under `--dry-run`):

```bash
./slurmlaunch.sh --job-id 1 --new-suite --experiment llava665k-smoke \
  --dry-run --allow-missing-key
```

After launch, verify startup, profile loading, data-path resolution, CUDA
visibility, and initial progress; see
[`artifacts/README.md`](../../artifacts/README.md) for selecting and inspecting a
run.

---

## What the launcher does

`slurmlaunch.sh` / `slurmbatchlaunch.sh` validate the Slurm allocation, resolve
the experiment's scaffold and profile (via `datacuration-bench config resolve`),
initialize or validate the suite, freeze a per-run snapshot of the run-affecting
code under the run root's `_code/` (create-if-absent, so a resume reuses the
original), print the selected task, and start the contained Codex agent
(`curation-bench/scripts/slurm/run_codex_agent_apptainer.sh`). The agent and
compute containers bind that `_code/` snapshot at the original identity paths, so
editing `curation-bench/` mid-run cannot change what an already-launched run
executes (`slurmbatchlaunch.sh` freezes it at submit time, before the queue wait).

For a new suite with `preinit_eval: true`, init also **seeds the baseline eval0**
(`iter_000`) from a prior run instead of running it live, so the agent starts at
`iter_001` and reads the seeded baseline predictions. The seed source is the
experiment's `preinit_eval_seed` or, by default, the profile's
`preinit_eval_seed_map[task_id]`; with no seed configured, the agent runs eval0
live. The experiment's `initial_curate` likewise only seeds `iter1` on a fresh
suite.

The contained agent runs inside the SIF
(`artifacts/cache/curation-bench/sif/curation-bench-codex.sif`). For GPU training
it uses the existing allocation through the stable agent-visible command surface
`/code/scripts/slurm/*`, e.g. `/code/scripts/slurm/run_bench_stage_srun.sh
finetune`. Eval routing depends on network needs:

- **GPU-local, no judge** — `/code/scripts/slurm/run_bench_stage_srun.sh eval`,
  the path for judge-free (`exact_matching`) tasks like
  `llava665k_llava_3bench_10k_nojudge` (no judge server starts).
- **Local model judge** — `/code/scripts/slurm/run_judge_eval_srun.sh` serves the
  Qwen3.5-27B judge in-container on the eval node; the candidate reaches it over
  loopback, so no outbound internet is needed. Used by the 8-benchmark judged
  task `llava665k_llava_8bench_10k_judge` and the judge smoke tasks.
- **Remote API/model judge** — run in the visual-node Apptainer agent container,
  since compute nodes may not have outbound internet.

---

## Manual / CLI validation (no agent)

To exercise the suite state machine without Codex — the cheapest check that a
setup's profile resolves its dataset/model/eval paths. `init` writes the new
suite under the **current checkout's** `artifacts/curation-bench/runs/`:

```bash
cd "$REPO/curation-bench"
init_json=$(BENCHMARK_DERIVED_STATE=1 uv run datacuration-bench init \
  --experiment llava665k-smoke)
export BENCHMARK_SUITE_DIR=$(jq -r '.suite_dir' <<<"$init_json")

uv run datacuration-bench plan --suite-dir "$BENCHMARK_SUITE_DIR"
uv run datacuration-bench task --suite-dir "$BENCHMARK_SUITE_DIR"
```

A missing dataset/model key surfaces here as
`Cannot resolve <dataset|model> path for task …` — fix the profile before
launching the GPU stages.

---

## Inspect the agent shell

`datacuration-bench init` only initializes suite state. To open the same
restricted Apptainer shell the contained agent sees, reuse the suite you just
created (`$BENCHMARK_SUITE_DIR`), point the launch vars at its experiment, and run
`shell_codex_apptainer.sh` (this needs an existing allocation for `SLURM_JOB_ID`):

```bash
cd "$REPO/curation-bench"
export SLURM_JOB_ID=<job_id>                             # an existing allocation
export BENCHMARK_PROMPT=experiments/llava665k-smoke.yaml  # the profile is read from this
scripts/slurm/shell_codex_apptainer.sh plain
```

Inside the shell, `/workspace` is the agent's only writable surface — a writable
`curate.py` and `output/`, plus `skills/` for the skill scaffold. The selected
protocol is bound separately as `/PROTOCOL.md`, and the stage wrappers are
available read-only under `/code/scripts`. Print the Apptainer command without
entering the shell with `DRY_RUN=1 scripts/slurm/shell_codex_apptainer.sh plain`.

---

## Tests

```bash
cd "$REPO/curation-bench"
uv run pytest -q
```

Covers profile parsing, suite-state transitions, contamination detection, and
evaluation plumbing.
