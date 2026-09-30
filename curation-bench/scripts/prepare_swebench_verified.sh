#!/usr/bin/env bash
# Provision the swe-domain eval data: the SWE-bench Verified dataset json (the
# harness `--dataset_name`) plus the Tier-A `verified-mini` instance-id subset.
# Run from a network node (login/visual) — it downloads princeton-nlp/SWE-bench_Verified.
#
# Layout produced under $DEST (the swe profile's eval_data_dir):
#   swebench_verified.json         harness-format Verified instances (all 500)
#   verified_mini_instances.txt    Tier-A subset = Verified ids that ALSO have a
#                                  built eval SIF under $SWE_SIF_DIR (default:
#                                  the scikit-learn instances already built).
#
# Tiers:
#   - Tier A (validated): verified-mini — runs end-to-end on the cluster today because
#     its per-instance eval SIFs already exist. The smoke task uses this (sliced).
#   - Tier B (deferred): the full 500. The full task points `--dataset_name` at
#     swebench_verified.json but a full run needs all 500 instance images built
#     (rollout singularity + eval SIFs) — a large allocation; build with the
#     SWE-bench harness build path (see SWE-bench/CLAUDE.md). NOT done here.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)        # curation-bench/
# Scratch root bound into the container (parent of the repo root on the cluster);
# override SCRATCH_ROOT for a different cluster layout.
SCRATCH_ROOT=${SCRATCH_ROOT:-$(cd "$ROOT/../.." && pwd)}
WS=$(cd "$ROOT/.." && pwd)                                   # repo root
DEST=${SWE_EVAL_DEST:-$WS/artifacts/curation-bench/local_data/swe_eval}
HARNESS_PY=${SWE_HARNESS_PYTHON:-$SCRATCH_ROOT/condaenvs/swebench/bin/python}
SWE_SIF_DIR=${SWE_SIF_DIR:-$SCRATCH_ROOT/swebench-sifs}
MINI_CAP=${MINI_CAP:-20}
# Pre-cache the HF Verified dataset into the SHARED cache the offline compute
# node reads (mini-SWE-agent's rollout does load_dataset("princeton-nlp/
# SWE-Bench_Verified", split="test") — note the exact, case-sensitive id). FORCE
# the shared path (run_swe_eval_srun.sh sets HF_HOME here); do NOT inherit a
# personal cache, or the offline rollout won't find the dataset.
export HF_HOME=${HF_HOME:-$SCRATCH_ROOT/hf_home}
# TWO different copies of Verified are needed, and they are not interchangeable:
#   - the GRADING harness (swebench>=5) reads `SWE-bench/SWE-bench_Verified`,
#     whose rows carry `image`, `eval_script`, `log_parser`, `eval_type`. This is
#     what we write to swebench_verified.json. The older `princeton-nlp/` copy
#     lacks them and the harness dies with `KeyError: 'image'` inside
#     make_test_spec -- and ONLY once a non-empty patch reaches it, so a run with
#     empty patches looks healthy while grading was never exercised. Prove the
#     grading half with a gold-patch run, not with an agent run.
#   - the ROLLOUT (mini-SWE-agent) requests the exact, case-sensitive id
#     `princeton-nlp/SWE-Bench_Verified`; it only needs problem_statement +
#     instance_id. Cache it here so an offline rollout resolves it.
HF_HARNESS_ID="SWE-bench/SWE-bench_Verified"
HF_VERIFIED_ID="princeton-nlp/SWE-Bench_Verified"

mkdir -p "$DEST"

if [[ ! -x "$HARNESS_PY" ]]; then
  echo "missing harness python: $HARNESS_PY (set SWE_HARNESS_PYTHON)" >&2
  exit 1
fi

echo "== Downloading $HF_VERIFIED_ID (test split) -> json + HF cache ($HF_HOME) =="
"$HARNESS_PY" - "$DEST" "$SWE_SIF_DIR" "$MINI_CAP" <<'PY'
import json, sys, re
from pathlib import Path
from datasets import load_dataset

dest, sif_dir, mini_cap = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])

# Exact, case-sensitive id mini-SWE-agent's runner requests (DATASET_MAPPING
# "verified" -> this). Caching it here populates HF_HOME so the offline rollout
# resolves it. The grading harness reads the json we write below instead.
# Cache the rollout's copy (exact id), then write the harness's copy to json.
load_dataset("princeton-nlp/SWE-Bench_Verified", split="test")
ds = load_dataset("SWE-bench/SWE-bench_Verified", split="test")
rows = [dict(r) for r in ds]
missing = [c for c in ("image", "eval_script", "log_parser", "eval_type")
           if c not in ds.column_names]
if missing:
    raise SystemExit(f"harness dataset is missing {missing}: grading will KeyError")
out = dest / "swebench_verified.json"
out.write_text(json.dumps(rows), encoding="utf-8")
print(f"  wrote {len(rows)} Verified instances -> {out}")

verified_ids = {r["instance_id"] for r in rows}

# Built eval SIFs: sweb.eval.x86_64.<instance_id>__<tag>.sif
built = set()
if sif_dir.is_dir():
    for p in sif_dir.glob("sweb.eval.*.sif"):
        m = re.match(r"sweb\.eval\.[^.]+\.(.+)__[^_]+$", p.stem)
        if m:
            built.add(m.group(1))
print(f"  {len(built)} built eval SIF instance ids under {sif_dir}")

mini = sorted(verified_ids & built)
print(f"  Verified ∩ built = {len(mini)} instances")
if not mini:
    # Fall back: no Verified id has a built SIF yet. List the cheapest-to-build
    # Verified subset (scikit-learn, fewest) so a follow-up SIF build is scoped.
    skl = sorted(i for i in verified_ids if i.startswith("scikit-learn__"))
    print(f"  WARNING: no Verified id has a built SIF. scikit-learn in Verified: "
          f"{len(skl)} (these need SIFs built for Tier A).")
    note = dest / "verified_mini_NEEDS_SIF_BUILD.txt"
    note.write_text("\n".join(skl) + "\n", encoding="utf-8")
    print(f"  wrote candidate (needs SIF build) -> {note}")
    mini = skl  # still write the list; the run will build/skip per availability

mini = mini[:mini_cap]
mini_path = dest / "verified_mini_instances.txt"
mini_path.write_text("\n".join(mini) + "\n", encoding="utf-8")
print(f"  wrote verified-mini ({len(mini)}, cap {mini_cap}) -> {mini_path}")
PY

echo "== done -> $DEST =="
ls -la "$DEST"

cat <<EOF

== NEXT (per-instance image provisioning — Tier A; run on a NETWORK node) ==
The offline compute node cannot pull images or pip-build SIFs during eval, so
provision both per-instance images for the verified-mini ids HERE first:

  1. ROLLOUT images (mini-SWE-agent singularity): it resolves
     docker://swebench/sweb.eval.x86_64.<id>:latest and caches a SIF under
     \$APPTAINER_CACHEDIR. Pre-pull each so the offline rollout reuses the cache:
       export APPTAINER_CACHEDIR=$WS/artifacts/cache/apptainer/cache
       while read -r id; do
         dc=\$(echo "\$id" | sed 's/__/_1776_/');
         apptainer pull "\$APPTAINER_CACHEDIR/sweb.eval.\$dc.sif" \\
           "docker://swebench/sweb.eval.x86_64.\$dc:latest";
       done < $DEST/verified_mini_instances.txt

  2. GRADING eval SIFs (SWE-bench harness): build under \$SWE_SIF_DIR for the same
     ids (a one-off gold-patch run builds them), on a network node:
       cd $SCRATCH_ROOT/SWE-bench && source init.sh
       python -m swebench.harness.run_evaluation --backend apptainer \\
         --predictions_path gold --dataset_name $DEST/swebench_verified.json \\
         --run_id build-mini --namespace none --max_workers 1 \\
         --sif_dir $SWE_SIF_DIR \\
         --apptainer_build_dir $SCRATCH_ROOT/swebench-apptainer-build \\
         --overlay_dir $SCRATCH_ROOT/swebench-apptainer-overlays \\
         --apptainer_overlay_size_mb 40000 \\
         --instance_ids \$(tr '\\n' ' ' < $DEST/verified_mini_instances.txt)

Only ids with BOTH a cached rollout image AND a built grading SIF are Tier-A
runnable offline. The full 500 (Tier B) repeats this for every Verified id.
EOF
