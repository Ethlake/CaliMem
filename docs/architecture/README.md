# Container Bind Mount Architecture

This note summarizes the Apptainer bind surfaces used by the benchmark
launch path.

Sources:

- [`run_codex_agent_apptainer.sh`](../../curation-bench/scripts/slurm/run_codex_agent_apptainer.sh):
  launches the Codex agent container.
- [`shell_codex_apptainer.sh`](../../curation-bench/scripts/slurm/shell_codex_apptainer.sh):
  opens an interactive shell intended to inspect the same agent view.
- [`run_bench_stage_srun.sh`](../../curation-bench/scripts/slurm/run_bench_stage_srun.sh):
  launches finetune/eval stages on the compute node.
- [`run_judge_eval_srun.sh`](../../curation-bench/scripts/slurm/run_judge_eval_srun.sh):
  launches judge-backed eval on the compute node.
- [`apptainer_identity.sh`](../../curation-bench/scripts/slurm/apptainer_identity.sh):
  creates generated home, passwd, and group bind files.
- [`code_snapshot.sh`](../../curation-bench/scripts/slurm/code_snapshot.sh):
  creates/binds the per-run frozen code snapshot (`_code/`).
- [`assert_code_isolation.sh`](../../curation-bench/scripts/slurm/assert_code_isolation.sh):
  in-container preflight that aborts if the live tree leaks past the snapshot.

## Path Variables

These are the conceptual host paths the scripts resolve. Some are real
environment-overridable variables (`ARTIFACT_ROOT`, `DATA_ROOT`, `LAUNCH_ROOT`,
`AGENT_WS`, and `SUITE_DIR` via `BENCHMARK_SUITE_DIR`/`SUITE_DIR`); others are
computed and not overridable (`WORKSPACE_ROOT`, `RUN_ROOT`).

```text
WORKSPACE_ROOT = outer data-agent checkout (computed)
curation-bench = WORKSPACE_ROOT/curation-bench (the launchers' internal ROOT)
ARTIFACT_ROOT  = WORKSPACE_ROOT/artifacts
DATA_ROOT      = ARTIFACT_ROOT/cache/curation-bench
SUITE_DIR      = ARTIFACT_ROOT/curation-bench/runs/<suite_id>/shared
RUN_ROOT       = dirname(SUITE_DIR) when SUITE_DIR is the shared/ subtree
LAUNCH_ROOT    = RUN_ROOT/_launch
AGENT_WS       = RUN_ROOT/_agent/workspace
```

`BENCH_REPO` is not a host path variable in these launchers. It exists only as
an in-container environment value: `/workspace` for the agent container and the
compute-side `curation-bench` checkout (`COMPUTE_ROOT`) for the srun stages.

## Per-Run Code Snapshot (`_code/`)

The containers do **not** bind the live `curation-bench/` checkout. At init the
launchers freeze the run-affecting code into `CODE_ROOT = RUN_ROOT/_code/`
(create-if-absent, so a resume reuses the original; `slurmbatchlaunch.sh` freezes
it at submit time). Manifest: `src`, `vendor/curation-train`, `vendor/VLMEvalKit`,
`scripts`, `profiles`, `skills`, `protocols`, `curation`. Symlinks are resolved so
the snapshot is self-contained; `_code/SNAPSHOT.txt` records the git commit, dirty
status, and Apptainer version.

Every code bind sources from `$CODE_ROOT/<rel>` but keeps the **original
destination** — both the `/code/*` aliases and the host `curation-bench/<rel>`
identity paths — so the editable venvs' `.pth` entries (which name the live
`curation-bench/src` etc.) resolve to the frozen copy. Each overlaid subtree
carries a `.code_snapshot` sentinel containing the snapshot id; the in-container
`assert_code_isolation.sh` preflight aborts (exit 97) if a sentinel is missing or
mismatched (the live tree leaking through). Editing `curation-bench/` mid-run
therefore cannot change what an already-launched run executes. Derived layout
only — the helper fails explicitly if `SUITE_DIR` is not a `shared/` subtree.

## Agent Container

The Codex agent container runs on the login or visual node. It is launched with
`apptainer exec --nv --cleanenv --contain`, so the visible filesystem is the
explicit allowlist below, plus the container image contents.

All code bind SOURCES are the frozen `_code/` snapshot, never the live
`curation-bench/` checkout. Identity destinations are the host
`curation-bench/<rel>` paths the editable venvs import from.

```text
WORKSPACE_ROOT/artifacts/
|-- curation-bench/runs/<suite_id>/
|   |-- _code/                          (frozen snapshot = bind SOURCE for all code)
|   |   |-- src/                     -> /code/benchmark:ro  +  curation-bench/src:ro (identity)
|   |   |-- vendor/curation-train/   -> /code/train:ro      +  curation-bench/vendor/curation-train:ro
|   |   |-- vendor/VLMEvalKit/        -> /code/eval:ro       +  curation-bench/vendor/VLMEvalKit:ro
|   |   |-- scripts/                 -> /code/scripts:ro
|   |   |-- profiles/<selected>.yaml -> curation-bench/profiles/<selected>.yaml:ro (identity)
|   |   `-- skills/                  -> /workspace/skills:ro  (skill scaffold only)
|   |-- PROTOCOL.md                  -> /PROTOCOL.md:ro  (copied from _code/protocols/ at launch)
|   |-- shared/                      -> identity path:ro
|   |   |-- suite_state.json
|   |   `-- iter_NNN/
|   |-- _agent/
|   |   |-- workspace/               -> /workspace:rw
|   |   |-- home/                    -> /home/agent via --home
|   |   `-- nss/
|   |       |-- passwd               -> /etc/passwd:ro
|   |       `-- group                -> /etc/group:ro
|   `-- _launch/                     -> identity path:rw
|-- cache/apptainer/                 -> identity path:rw
`-- cache/curation-bench/
    |-- sif/curation-bench-codex.sif -> identity path:ro
    |-- venvs/curation-bench/        -> identity path:ro
    |-- venvs/curation-train/        -> identity path:ro
    |-- venvs/VLMEvalKit/            -> identity path:ro
    |-- models/                      -> identity path:ro
    `-- LMUData or eval_data_dir      -> identity path:rw

selected dataset                         -> /data/raw:ro (abstracted; real path hidden)
HF_HOME                                  -> identity path:rw
profile-resolved model/data paths        -> identity path:ro, except eval_data_dir
Codex auth/config                        -> /home/agent/.codex/*:ro
Slurm and Munge client files             -> /usr/local/bin, /usr/lib64, /etc, /run:ro
```

Key properties:

- `/workspace` is the only regular writable work area for the agent. It holds
  `curate.py`, `output/curated/`, optional notes, optional git state, and
  `results.tsv`.
- `/data/raw` is the selected task dataset, mounted read-only and abstracted
  away from its real scratch path.
- `/code/scripts/slurm/*` is the stable command surface for launching stages.
- The suite `shared/` subtree is read-only in the agent container. The agent can
  inspect state but must use the stage wrappers to produce finetune/eval outputs.
- `_launch/` is writable so the agent can create stage scaffolding and Slurm
  logs before calling `srun`.
- The broad scratch prefix is not mounted into the production agent container.
- All code (`/code/*` and the `curation-bench/<rel>` identity paths) is the frozen
  `_code/` snapshot, not the live checkout. The agent's `bash -lc` runs
  `/code/scripts/slurm/assert_code_isolation.sh` before `codex exec`; a missing or
  mismatched `.code_snapshot` sentinel aborts the launch (exit 97).
- The launcher exports `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` pointing
  at `RUN_ROOT/_agent/cache/{torchinductor,triton}`, but those directories are
  **not** among the agent binds (only `_agent/workspace`, `_agent/home`, and
  `_agent/nss` are mounted). Under `--contain` the agent cannot write those
  caches; compile caching is effectively a no-op in the agent container. The
  compute-node stages, which actually compile, bind these caches under
  `LAUNCH_ROOT/_stage/cache/` via the blanket scratch mount.

### Agent's In-Container File Layout

What the agent sees from inside the container (CWD is `/workspace`). Two kinds of
paths coexist: **abstracted** container-absolute mount points, and **identity**
paths that appear at their real host `/scratch/...` locations (the editable venvs
import through the latter). With `--contain` the broad scratch is hidden — only
the explicitly bound subpaths exist; everything else is the SIF base image.

```text
/                                    SIF base OS image (/usr, /bin, /lib, base python, …)
|-- workspace/              rw   CWD; curate.py, output/curated/, results.tsv,
|                                optional .git, skills/ (skill scaffold)
|-- data/raw/               ro   curation input dataset (abstracted; real path hidden)
|-- PROTOCOL.md             ro   the scaffold protocol = the agent's prompt
|-- code/                   ro   frozen snapshot; command + inspection surface
|   |-- benchmark/               = src
|   |-- train/                   = vendor/curation-train
|   |-- eval/                    = vendor/VLMEvalKit
|   `-- scripts/slurm/*          run_bench_stage_srun.sh, run_judge_eval_srun.sh,
|                                assert_code_isolation.sh, …
|-- home/agent/             rw   .codex/{auth.json,config.toml}
|-- etc/{passwd,group}      ro   generated; + etc/slurm, run/munge
|-- usr/local/bin/          ro   srun, squeue, sacct, scontrol, scancel
`-- scratch/gpfs/PMITTAL/tianhao/        identity paths (real host locations):
    |-- data-agent/curation-bench/
    |   |-- src/  vendor/*/            editable-venv import targets (= snapshot, ro)
    |   `-- profiles/<selected>.yaml   selected profile only (ro)
    |-- data-agent/artifacts/curation-bench/runs/<suite_id>/
    |   |-- shared/                    suite state (ro)
    |   `-- _launch/                   stage scaffolding the agent writes (rw)
    |-- data-agent/artifacts/cache/curation-bench/{venvs/*, models, sif/…}   (ro)
    |-- data-agent/artifacts/cache/apptainer/                                (rw)
    `-- hf_home/ + profile-resolved model/data (ro, eval_data_dir rw)
```

Env abstractions the harness reports to the agent: `BENCH_REPO=/workspace`,
`BENCH_REPO_SCRIPT_ROOT=/code`, dataset `=/data/raw`, submission
`=/workspace/output/curated`.

Not visible from inside: live working-tree edits (the identity paths show the
**snapshot**, not the live checkout); the run root's `_agent/` and `_code/` as
directories (workspace/home are remapped, and the snapshot is mounted at `/code`
+ the identity paths, never as `_code/`); other profiles; and the broad scratch
prefix.

### Interactive Shell Note

`shell_codex_apptainer.sh` is intended to mirror the production agent view for
inspection. One current difference is that the production launcher skips the
selected dataset when adding profile-resolved identity binds, so the dataset is
visible only as `/data/raw`; the shell script does not apply that skip in its
profile loop. Use the production launcher dry run for the authoritative Codex
agent bind list.

## Compute-Node Stage Container

Training and eval stages are launched from inside the agent with `srun` and then
run `apptainer exec --nv --cleanenv` on the allocated compute node. These stage
containers intentionally use a broader filesystem surface so all benchmark,
venv, dataset, model, run, and cache paths resolve identically on host and
inside the container. The live code under that broad bind is then **overlaid** by
the `_code/` snapshot at the identity paths, so the stage imports the frozen code.

```text
Compute-node Apptainer stage
|-- LAUNCH_ROOT/_stage/home            -> /home/agent via --home
|-- LAUNCH_ROOT/_stage/nss/passwd      -> /etc/passwd:ro
|-- LAUNCH_ROOT/_stage/nss/group       -> /etc/group:ro
|-- $SCRATCH_ROOT/     -> $SCRATCH_ROOT/:rw
|   |-- data-agent/curation-bench/
|   |-- data-agent/artifacts/
|   |   |-- curation-bench/runs/<suite_id>/  (incl. _code/)
|   |   `-- cache/curation-bench/
|   `-- hf_home/
`-- _code/ overlays (layered AFTER the broad bind, shadowing the live paths):
    |-- _code/src                    -> curation-bench/src:ro
    |-- _code/vendor/curation-train  -> curation-bench/vendor/curation-train:ro
    |-- _code/vendor/VLMEvalKit      -> curation-bench/vendor/VLMEvalKit:ro
    |-- _code/scripts                -> curation-bench/scripts:ro
    `-- _code/profiles               -> curation-bench/profiles:ro
```

The overlay-after-broad-bind ordering is load-bearing (Apptainer mounts the
child-path bind on top of the already-bound parent; verified on 1.4.5). The
stage's `INNER` runs `assert_code_isolation.sh` before `datacuration-bench`, so an
ordering regression aborts the stage (exit 97) instead of silently importing live
code. `COMPUTE_ROOT`/`BENCH_REPO` stay the host `curation-bench` path — the
overlays cover what is imported/read.

The stage wrappers clear inherited `APPTAINER_BIND`, `APPTAINER_BINDPATH`,
`SINGULARITY_BIND`, and `SINGULARITY_BINDPATH` before launching nested
Apptainer. That prevents the outer agent container's `/workspace` and `/code`
binds from leaking into the compute-node container.

## Practical Inspection Commands

Under `DRY_RUN=1` the snapshot is not created, so the code binds appear only if
`_code/` already exists (e.g. from a prior real launch of that suite); on a fresh
suite the `_code/*` sources are skipped in the printed list.

Print the production agent bind list:

```bash
cd curation-bench
BENCHMARK_SUITE_DIR=/path/to/runs/<suite_id>/shared \
DRY_RUN=1 \
scripts/slurm/run_codex_agent_apptainer.sh plain
```

Print the interactive shell bind list:

```bash
cd curation-bench
BENCHMARK_SUITE_DIR=/path/to/runs/<suite_id>/shared \
DRY_RUN=1 \
scripts/slurm/shell_codex_apptainer.sh plain
```

Print the compute-node stage command:

```bash
cd curation-bench
BENCHMARK_SUITE_DIR=/path/to/runs/<suite_id>/shared \
SLURM_JOB_ID=<job_id> \
DRY_RUN=1 \
scripts/slurm/run_bench_stage_srun.sh finetune
```
