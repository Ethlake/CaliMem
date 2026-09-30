# Slurm Launch Helpers

These scripts support running Curation-Bench on the cluster, where Docker is
unavailable and expensive GPU work must run on Slurm compute nodes.

## Paths

Defaults use workspace-local artifact state ignored by Git:

```text
../artifacts/cache/curation-bench/
```

This directory is intended for SIF files, converted datasets, LMUData TSVs,
vendor virtualenvs, and other large or generated runtime state.
Benchmark runs, per-suite logs, profiles, and repo-local smoke data live under
`../artifacts/curation-bench/`. New suites default to
`../artifacts/curation-bench/runs/` when the repo is used inside this workspace.
Existing suite commands require `--suite-dir` or `BENCHMARK_SUITE_DIR`.

## Host Setup

From the repository root:

```bash
uv sync --extra dev
scripts/slurm/prefetch_lmudata.sh
scripts/slurm/build_codex_sif.sh
scripts/slurm/sync_vendor_venvs.sh
```

`sync_vendor_venvs.sh` creates scratch-backed benchmark, training, and eval
venvs without changing the vendor checkout. Run this on a login or visual node
with internet access, not on a compute node. It pins the generated venvs to the
Apptainer image's `/usr/bin/python3.12`, then validates the root, train, and eval
venvs under a contained Apptainer view so hidden host-home Python paths cannot
leak into launch artifacts.

To validate only the training venv used by Slurm stages:

```bash
CHECK_ONLY=1 scripts/slurm/sync_vendor_venvs.sh
```

If the repository or artifact root moved and generated console scripts still
point at the old venv path, recreate the generated venvs:

```bash
RECREATE=1 scripts/slurm/sync_vendor_venvs.sh
```

## LLaVA-665K Arrow Data

For a fresh Hugging Face dataset with embedded image bytes:

```bash
uv run python scripts/prepare_hf_llava665k_arrow.py \
  --repo-id csuhan/LLaVA-SFT-665K \
  --output-dir ../artifacts/curation-bench/local_data/llava665k_fresh_arrow \
  --cache-dir ../artifacts/curation-bench/local_data/hf_datasets_cache
```

Convert the raw LLaVA JSON and local images into the benchmark Arrow layout:

```bash
uv run python scripts/prepare_llava665k_arrow.py \
  --json-path /path/to/llava_dataset/llava_v1_5_mix665k.json \
  --image-root /path/to/llava_dataset \
  --output-dir ../artifacts/cache/curation-bench/llava665k_arrow
```

The converter fails by default if any referenced image is missing. For a
COCO/text-only smoke dataset only:

```bash
uv run python scripts/prepare_llava665k_arrow.py \
  --json-path /path/to/llava_dataset/llava_v1_5_mix665k.json \
  --image-root /path/to/llava_dataset \
  --output-dir ../artifacts/cache/curation-bench/llava665k_available_arrow \
  --missing-image-policy skip
```

## Compute Stages

After `datacuration-bench init`, `next`, `audit`, and `submit`, export the
selected suite and launch compute stages with:

```bash
export BENCHMARK_SUITE_DIR=${DATA_AGENT_ROOT}/artifacts/curation-bench/runs/<suite_id>/shared
DRY_RUN=1 scripts/slurm/submit_bench_stage.sh finetune
scripts/slurm/submit_bench_stage.sh finetune

DRY_RUN=1 scripts/slurm/submit_bench_stage.sh eval
scripts/slurm/submit_bench_stage.sh eval
```

Eval stages that use a remote model judge require inherited `OPENAI_API_KEY`.
Judge-free evals use `judge_model: exact_matching` and can run without
a key or outbound internet.

Slurm compute nodes may not have outbound internet. For OpenAI-API smoke evals,
run the eval stage on a visual node with GPU and network access:

```bash
scripts/slurm/run_bench_stage_local.sh eval
```

Use Slurm for training; use the local runner only for short smoke/debug stages.

## Container Identity And Caches

All Apptainer launch paths keep `--cleanenv`. To make Python, torch,
triton, and shell tools resolve the current uid anyway, the launch helpers
generate suite-local NSS files and bind them over `/etc/passwd` and
`/etc/group` inside the container. The generated files copy the static
passwd/group entries visible in the current launch namespace, then append or
preserve an in-container `agent` entry for the host uid/gid with home
`/home/agent`. This keeps scheduler identities such as `slurm` and `munge`
resolvable for Slurm client tools while also covering cluster users that resolve
through LDAP/SSSD without being present in the static file. The scripts also
export `USER`, `LOGNAME`, `USERNAME`, and `LNAME` as `agent`.

Nested stage launchers also unset inherited `APPTAINER_BIND`,
`APPTAINER_BINDPATH`, `SINGULARITY_BIND`, and `SINGULARITY_BINDPATH` before
starting the compute-node container. This prevents bind paths from the contained
agent view, such as `/workspace`, from leaking into the Slurm-launched
container.

Container home and cache locations are role-specific. In the derived-state layout
they live at the **run root** (`<run_root>`), one level above the read-only
`shared/` suite subtree (`<run_root>/shared`):

```text
<run_root>/_agent/home              Codex agent home   (hidden from the agent; via --home)
<run_root>/_agent/nss               Codex agent passwd/group files
<run_root>/_agent/cache/            Codex agent torch/triton caches
<run_root>/_agent/play-*            interactive shell home/nss/cache
<run_root>/_launch/_stage/home      train/eval stage home    (agent-writable; bound rw)
<run_root>/_launch/_stage/nss       train/eval stage passwd/group files
<run_root>/_launch/_stage/cache/    train/eval stage torch/triton caches
<run_root>/_launch/_slurm/logs/     srun stdout/stderr logs
```

The Slurm scripts compute `RUN_ROOT = dirname(SUITE_DIR)` when `SUITE_DIR`'s base
name is `shared`, and fall back to `SUITE_DIR` for the flat legacy layout.
The contained agent mounts `<run_root>/shared` **read-only** (results, tamper-proof)
and `<run_root>/_launch` **read-write** (compute-launch scaffolding it must prepare
to run the srun stages — no secrets, no results). `<run_root>/_agent` (Codex
home/logs/creds) is never bound at its identity path. The judge model directory
(`<data_root>/models`) is bound **read-only** so the local-judge stage's host-side
prep (model check + no-think chat-template generation) works in the agent
container.

Quick identity checks inside any launched container:

```bash
id -un
python -c 'import getpass; print(getpass.getuser())'
python -c 'import pwd, os; print(pwd.getpwuid(os.getuid()).pw_name)'
python -c 'import os; print(os.environ.get("TORCHINDUCTOR_CACHE_DIR"))'
python -c 'import os; print(os.environ.get("TRITON_CACHE_DIR"))'
```

## Contained Codex Agent With Existing Allocation

This mode keeps Codex itself inside the Apptainer image while using an allocation
that you requested manually with `salloc`.

Request a node first:

```bash
salloc --nodes=1 --ntasks=1 --time=0:59:59 --gres=gpu:1 --partition=mig
```

From the same shell that owns `SLURM_JOB_ID`, initialize or resume the suite:

```bash
cd ${DATA_AGENT_ROOT}/curation-bench
uv run datacuration-bench plan || true
uv run datacuration-bench task
```

Launch the contained Codex agent:

```bash
cd ${DATA_AGENT_ROOT}
curation-bench/scripts/slurm/run_codex_agent_apptainer.sh plain
```

The scaffold argument is optional and defaults to `plain`. Valid values are
`plain`, `instruction`, and `skill`.

The launcher selects the matching tracked protocol from
`protocols/slurm-apptainer/<scaffold>.md`, stages it to the active run as
`PROTOCOL.md`, and passes only that staged file to Codex. It exports
`BENCHMARK_CURRENT_TASK` for the single task read from the `suite_state.json`
manifest. The agent then derives its current iteration in-container from
per-iteration `status.json` markers via `next` (no persisted "active" target).

### Allowlisted agent filesystem surface

Rather than binding the whole repo at `/workspace` and the whole scratch prefix,
the launcher stages an **allowlisted** workspace and binds only what the protocol
needs. The agent sees:

```text
/workspace/             persistent agent working dir (read-write) — the ONLY
                        writable surface; seeded with curate.py, plus the agent's
                        output/curated/, results.tsv, .git, notes
/workspace/skills/      skill cards (read-only, skill scaffold only)
/data/raw/              curation input dataset (read-only)
/code/benchmark         src/ (read-only, inspection)
/code/train             vendor/curation-train (read-only)
/code/eval              vendor/VLMEvalKit (read-only)
/code/scripts           scripts/ incl. slurm stage wrappers (read-only)
/PROTOCOL.md            selected staged protocol (read-only; the agent's prompt)
```

`/workspace` is bound from `<run_root>/_agent/workspace`; it persists across all
iterations and is snapshotted into `<run_root>/shared/iter_NNN/workspace/` when
each iteration completes. The curated dataset the agent writes to
`/workspace/output/curated` is consumed in place by the training stage (the
harness translates the path to its host location for the srun container). The
suite subtree (`<run_root>/shared`, holding `suite_state.json` + `iter_NNN/`) is
bound **read-only** at its identity path; the agent's CLI never writes there. The
per-iteration output dirs (`iter_NNN/{finetune,eval,status.json}`) are written by
the compute-node stages, which have their own read-write scratch bind.

Benchmark implementation (`src/`, `vendor/curation-train`, `vendor/VLMEvalKit`)
is also bound **read-only at its identity path** so the editable venvs import (in
addition to the friendly `/code/*` aliases above), but it is never writable. The single **selected profile** YAML (`profiles/<profile>.yaml`)
is likewise bound read-only at its identity path — the CLI re-loads it on every
suite reload to resolve the task — but no other profile is exposed. Everything
else in the repo (`apptainer/`, other `profiles/`, `tests/`, repo junk) is simply
not staged.

Enforcement detail: the launcher runs Apptainer with `--contain`. Apptainer's site
config auto-mounts the whole scratch filesystem, so simply dropping the blanket
`--bind` is not enough — `--contain` suppresses the default host mounts so only the
explicit binds below are visible. (`/tmp` and `/dev/shm` remain available.)

The blanket `$SCRATCH_ROOT` bind is replaced by narrow binds: the
selected `shared/` suite directory (read-only), the run root's `_launch/`
directory (read-write), the scratch venvs (read-only), the selected profile's
dataset/model/eval-data paths (model hub repos bound whole so HF blob symlinks
resolve), the HF cache, and the Slurm client. The SIF is bound read-only (only
for the stage script's preflight), so the agent cannot poison the image used by
the next training stage. The agent no longer sees other suites or unrelated
workspaces.

The agent's `/workspace` is seeded once from the repo baseline `curation/curate.py`
(copied to `<run_root>/_agent/workspace/curate.py` if absent) and is otherwise
owned by the agent across the whole run. This replaces the older per-task
`<suite_dir>/<task_id>/curation` work tree that was mounted over
`/workspace/curation`.

To inspect the same restricted container view without launching Codex:

```bash
scripts/slurm/shell_codex_apptainer.sh plain
```

The scaffold argument is optional and accepts the same `plain`, `instruction`,
or `skill` values. The helper stages the selected `PROTOCOL.md`, seeds
`/workspace/curate.py` if absent, and opens an interactive Apptainer shell with
the identical allowlist. Inside the shell, run `cd /workspace` to inspect the
agent's benchmark workspace, and check that `src/`/`vendor/` are read-only and
other suites are not visible.

The agent container receives Slurm client binds and can call:

```bash
/code/scripts/slurm/run_bench_stage_srun.sh finetune
```

`BENCH_REPO` is `/workspace` for the agent's convenience. The launchers also
export `BENCH_REPO_SCRIPT_ROOT=/code` and `BENCH_REPO_COMPUTE=<host checkout>`.
The stage wrappers use the former for agent-visible helper lookup and the latter
for `srun --chdir` plus the compute-node container's `BENCH_REPO`. Agents should
not override these variables. Pre-init eval(0), when enabled by the prompt, uses
the same stage eval path as normal iteration evals.

`run_bench_stage_srun.sh` requires `SLURM_JOB_ID`, runs blocking foreground
`srun`, and writes logs under the selected run root's `_launch/_slurm/logs/`
directory.
Validate without starting work:

```bash
DRY_RUN=1 /code/scripts/slurm/run_bench_stage_srun.sh finetune
```

Eval routing depends on network needs:

- Use `/code/scripts/slurm/run_bench_stage_srun.sh eval` only for GPU-local
  evals that do not need a remote model judge or outbound API access.
- For local-judge evals with loopback `judge_api_base`, use
  `/code/scripts/slurm/run_judge_eval_srun.sh`; it serves the judge in-container on
  the eval node and does not need outbound internet.
- For remote model-judge/API eval, run
  `"$BENCHMARK_ROOT_VENV/bin/datacuration-bench" eval` in the visual-node
  Apptainer agent container because compute nodes may not have internet.
