# Models — the frozen integrators

The frozen integration methods are **implemented natively in this package** (numpy / scipy /
scikit-learn for the three classical models, plain `torch` for the two neural ones — no `harmonypy`, no
`mnnpy`, no `scvi-tools`, no `scArches`, no R, no pretrained weights and no external services), run
through **`run_baseline.py`**, and scored by our `metrics/` on our fixed `obs['split']`. The agent curates
the training cells, the frozen integrator is fit on them, and the held-out cells are projected through
the fitted map.

```bash
# iteration-1 reference — the uncurated training set, same model you intend to curate for:
python run_baseline.py pancreas --model harmony --split val
# THE CURATION LOOP — the only changed input is a validated train-only artifact:
python run_baseline.py pancreas --model harmony --data curated_train.h5ad --split val
# neural models only: opt in to the GPU. Faster for cvae, SLOWER for mmd, and NOT comparable:
CUBLAS_WORKSPACE_CONFIG=:4096:8 python run_baseline.py pancreas --model cvae --split val --device cuda
```

`cvae` and `mmd` additionally need `torch` (any recent 2.x, CPU build is enough). Nothing else does:
`models/` imports cleanly without torch and the three classical integrators run normally, so a
torch-less install loses the two neural models and nothing more.

## The evaluation contract: inductive reference mapping

**The integrator is fit on the curated training cells alone, and the evaluation cells are projected
through the fitted map, out of sample.** `fit(reference) → transform(query)`. Cell-type labels never
cross the model API in either direction — they are read by the scorer and nowhere else.

This is deliberate, and it is what makes the benchmark measure curation at all. Harmony and MNN are
usually *published* transductively: fit on everything at once. Under that contract the evaluation cells
shape their own embedding, the training cells act as dilution, and the highest-scoring legal action
available to a curation agent is **deleting almost all of the training data**. That is not a theoretical
worry; it was measured on this package's own pancreas dataset, and it was the largest single effect of
any curation tried:

| contract | curated train | `pca` overall | `harmony` overall |
|---|---:|---:|---:|
| transductive (old) | 11,474 (100%) | 0.514 | 0.628 |
| transductive (old) | **46 (0.4%)** | **0.572** | 0.566 |
| inductive (current) | 11,472 (100%) | 0.592 | 0.749 |
| inductive (current) | 128 (1.1%) | 0.645 † | **0.553** |

† `pca` applies no correction at all, which is why it is the negative control and why a curated `pca`
run is reported as `benchmark_comparable: false` (see below).

Fitting on the reference only inverts the incentive: the reference *is* the model, so destroying it
destroys the score. Reference mapping is itself standard practice — it is the query-to-reference setting
of **Symphony** (Kang et al., *Nat Commun* 12, 5890, 2021) and **scArches** (Lotfollahi et al., *Nat
Biotechnol* 40, 121–130, 2022).

The transductive path is still available as `--mode transductive`. It is an explicitly-labelled
diagnostic: it is marked `benchmark_comparable: false` and is refused for the final test run.

## The integrators (`--model`)

**Five frozen baselines: a negative control, two classical correctors, two neural correctors.**

The selection rule is **field adoption**, not preference. Every corrector here is a member of the roster
benchmarked by scIB (Luecken et al., *Nat Methods* 19:41–50, 2022) — which is also where this package's
three atlases and its metric panel come from. Both neural models are scIB members too, so the two deep
baselines are methods the field actually benchmarks rather than generic architectures.

| `--model` | family | reimplements | how it works | out-of-sample map |
|---|---|---|---|---|
| `pca` | **negative control** | — | reference PCA basis, no batch correction at all | project through the reference loadings |
| `combat` | feature space | ComBat (Johnson 2007) | parametric empirical-Bayes per-batch location/scale adjustment, then the reference PCA | apply the reference's per-batch γ\*, δ\* to the query cell's batch |
| `harmony` | cluster geometry | Harmony (Korsunsky 2019) | diversity-penalised soft k-means + ridge-regularised per-cluster batch correction, iterated | Symphony-style: reference centroids give the soft assignment, reference ridge operators give the correction |
| `cvae` | **neural**, conditional generative | scVI (Lopez 2018) | conditional VAE: the encoder sees expression only, the decoder also receives the batch one-hot, so the latent is under no pressure to carry batch identity | encode the query with the reference-fitted encoder; the posterior mean *is* the embedding |
| `mmd` | **neural**, distribution matching | SAUCIE (Amodio 2019) | autoencoder whose per-batch latent distributions are pulled onto one another by a multi-bandwidth Gaussian MMD penalty | encode the query with the reference-fitted encoder |

Sources: Johnson, Li & Rabinovic, *Biostatistics* 8, 118–127 (2007) — ComBat. Korsunsky et al.,
*Nat Methods* 16, 1289–1296 (2019) — Harmony. Kingma & Welling, *Auto-Encoding Variational Bayes*,
ICLR 2014 (arXiv:1312.6114) — the VAE. Lopez, Regier, Cole, Jordan & Yosef, *Nat Methods* 15, 1053–1058
(2018), doi:[10.1038/s41592-018-0229-2](https://doi.org/10.1038/s41592-018-0229-2) — scVI, the
conditional-VAE formulation for single-cell batch correction. Amodio, van Dijk et al., *Nat Methods* 16,
1139–1145 (2019), doi:[10.1038/s41592-019-0576-7](https://doi.org/10.1038/s41592-019-0576-7) — SAUCIE,
the MMD-regularised autoencoder. Kang et al., *Nat Commun* 12:5890 (2021) — Symphony, the query-mapping
construction `harmony` uses.

### What was removed, and why

An earlier revision shipped eight models. Recording the removals matters, because "we shipped fewer
models" is otherwise indistinguishable from "we could not get them to work". None of these was cut for
being broken; all three ran, and their measurements are what decided the outcome.

| removed | published method | why |
|---|---|---|
| `mnn` | Haghverdi et al., *Nat Biotechnol* 36:421–427 (2018) | **Roster cap, not quality.** A genuine scIB member and a defensible keep. `combat` covers the classical slot with a tighter null-curation band on all three atlases (0.0048 / 0.0075 / 0.0035 against mnn's 0.0107 / 0.0108 / 0.0098). Removing it also had a side benefit: `mnn` was the only model whose query embedding depended on which *other* query cells were present (mutual anchors; measured 46% relative on pancreas/val), so the inductive-purity property now holds without exception across the whole registry |
| `inmf` | Welch et al., *Cell* 177:1873–1887 (2019) — LIGER | **Measured instrument quality.** Its null-curation band is **0.1001** on pancreas, 0.0570 on lung, 0.0296 on immune — an order of magnitude worse than every other model, and wider than any curation effect ever measured on this package. A model whose noise floor exceeds the signal cannot score a curation |
| `dann` | Ganin et al., *JMLR* 17(59):1–35 (2016) — gradient reversal | **Adoption.** Its bands are fine (0.0095 / 0.0068 / 0.0096) and it was the strongest biology-preserver in the set. But unlike scVI and SAUCIE, no gradient-reversal integrator is a standard member of the single-cell integration benchmarks, so it does not qualify as a deep method the field benchmarks |

### The two neural integrators: where the correction comes from

They are not two flavours of the same thing. For a benchmark that scores *curation* the interesting axis
is how much of the batch correction is decided by the architecture and how much has to be learned from
the reference cells the agent supplied:

* **`cvae` — architectural.** Batch is a decoder covariate. The latent does not need to encode batch in
  order to reconstruct, so it largely stops doing so, and that happens whether the reference is well
  composed or not. Expect the more *composition-insensitive* mixing of the two.
* **`mmd` — learned, distributionally.** Nothing in the architecture removes batch. The target is an
  explicit statistic (per-batch latent distributions under a five-bandwidth Gaussian kernel), computed
  *within a minibatch*, so it only ever sees the batch mixture the curated reference produces. **This
  makes `mmd` the most curation-sensitive model in the package** — and, on immune, also the noisiest
  (band 0.0267). Read its band before reading its score.

Both share `models/_torch.py`: the reference-fitted `Standardizer`, a fixed reference batch vocabulary,
seeded minibatches, and Xavier init drawn from a dedicated generator. The latent dimensionality
(`latent_dim`, 20) is the embedding width — these models do not pass through `FrozenPCA`, because the
encoder *is* the learned projection.

### Deviation from scVI, stated plainly

scVI's defining likelihood is negative-binomial or zero-inflated NB over raw counts. Every dataset in
this package sets `allow_count_models: false` — their `counts` layers are not uniformly integer (measured
non-integer fraction among *nonzero* entries: pancreas 42.8%, lung 91.8%, immune 7.9%; see
[`../data/FORMAT.md`](../data/FORMAT.md)) — so `run_baseline.py` refuses `--layer counts`, a count
likelihood is unavailable, and using one would mean fabricating a distribution the data does not have.
**`cvae` therefore uses a Gaussian likelihood on standardized `log1p` expression.** It is a conditional
VAE in the scVI *formulation* — batch as a decoder covariate, KL warm-up, posterior mean as the
embedding — and it is not a reimplementation of scVI. It is labelled that way in its docstring, in
`configs/models.json`, and in every result record's `model_backend`.

### CPU is the frozen default; GPU is an explicit opt-in

`run_baseline.py --device {cpu,cuda}` applies to the two neural models only, and **the frozen recipe
pins `device: "cpu"`**.

The reason is the benchmark's comparability rule. Every curation claim here is "the same frozen recipe,
refit on different data" — which is only meaningful if a refit on *identical* data reproduces the number
exactly. cuBLAS/cuDNN kernel selection, reduction order and TF32 all vary with card, driver and CUDA
version, so a GPU number is reproducible on *that* machine and not necessarily on another. A GPU run is
therefore supported, recorded (`device: "cuda"`, `device_is_frozen_default: false`) and reported as
`benchmark_comparable: false` — not silently pooled with CPU numbers.

Three rules make this safe rather than merely documented, and all three are locked in
and were verified during development:

1. **No silent fallback.** `--device cuda` on a machine without CUDA raises. A run labelled with one
   backend that was computed by another is precisely the failure this package removed from its Harmony
   wrapper.
2. **Determinism is enforced, not hoped for.** python/numpy/torch are seeded, shuffling uses a seeded
   generator, and the fit runs under `torch.use_deterministic_algorithms(True, warn_only=True)`.
   Repeated fits are byte-identical on each device. (For CUDA, torch additionally requires
   `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the environment **before the CUDA context is created**;
   export it as shown in the example above, before the process starts. Without it torch emits one `UserWarning` per affected op — a measured `--device cuda`
   pancreas `cvae` run fires **89,106** of them. `run_baseline.py` **deduplicates warnings with a count**,
   so that lands in the result as two entries plus `n_warnings: 89106` rather than 89,106 verbatim copies;
   an earlier build wrote them out one per occurrence and produced a **104 MB result file** for a run whose
   scores are a few kilobytes. Exporting the variable takes the count to zero, which is still the right
   thing to do — the deduplication keeps an un-exported run *usable*, it does not make it *clean*.)
3. **Weights are initialised on CPU, then moved.** A `torch.Generator()` lives on CPU and cannot seed a
   CUDA tensor — initialising after `.to(device)` draws from a different stream, which was a real bug
   here. Initialising first also means both devices start from *identical* parameters, so any CPU/GPU
   difference can only be kernel arithmetic.

**How much does the device actually change?** Measured on pancreas, canonical train → val, frozen recipe,
RTX 4070 / CUDA 12.4 / torch 2.6.0 — the same fit run once on each device:

| model | mean relative Δ | max relative Δ | CPU | CUDA |
|---|---:|---:|---:|---:|
| `cvae` | 7.8e-6 | 1.5e-4 | 66.9 s | 22.7 s |
| `mmd` | **3.8e-2** | **1.5e+0** | 136.9 s | 183.8 s |

(Δ is elementwise, scaled by the CPU embedding's mean |value|. The seconds are fit+transform timed
inside a standalone script, so they differ from the leaderboard's whole-`run_baseline` timings.)

**`mmd` is the reason this rule exists.** Its mean relative deviation is 3.8e-2 and its *maximum* is
1.5 — some latent coordinate differs between devices by more than the embedding's own mean magnitude.
That is not a rounding artifact; it is 60 epochs of a multi-bandwidth kernel penalty compounding a
float32 reduction-order difference into a visibly different optimum. `cvae`, whose correction is largely
architectural, stays at 1.5e-4.

**And it reaches the score.** Same recipe, same data, `--split val`, CPU vs `--device cuda`, with each
model's measured null-curation band alongside for scale:

| dataset | model | CPU | CUDA | Δ overall | its own null band |
|---|---|---:|---:|---:|---:|
| `pancreas` | `cvae` | 0.7213 | 0.7211 | -0.0001 | 0.0101 |
| `pancreas` | `mmd` | 0.7971 | 0.8007 | +0.0036 | 0.0086 |
| `lung` | `cvae` | 0.6794 | 0.6777 | -0.0017 | 0.0082 |
| `lung` | `mmd` | 0.6713 | 0.6710 | -0.0002 | 0.0053 |
| `immune` | `cvae` | 0.7202 | 0.7209 | +0.0007 | 0.0062 |
| `immune` | `mmd` | 0.6765 | 0.6760 | -0.0005 | 0.0267 |

Read that against the band column. **Every gap here is inside its own band**, the worst being `mmd` on
pancreas at **+0.0036 — 42% of that model's 0.0086 noise floor**, from nothing but a device change. That
is not a licence to pool devices: 42% of the floor is larger than plenty of real curation effects, and the
sibling cell-type package has a case (`ssvae` on `pbmc_crossprotocol`) where the device gap **exceeds**
the band outright. Pooling a GPU run with CPU baselines would let a curation agent bank a device switch as
a curation win, which is exactly what `benchmark_comparable: false` prevents.

Note the shape: `cvae` is stable everywhere (≤0.0017) because its correction is largely architectural,
while `mmd` has to *learn* its correction and so carries the training trajectory's sensitivity into the
score. The same split shows up in the embedding deltas above.

**`--device cuda` is a speed-up for `cvae` and a slow-down for `mmd`.** Measured through the shipped CLI on
all three atlases, with TF32 pinned off as the frozen recipe requires:

| dataset | `cvae` CPU → CUDA | `mmd` CPU → CUDA |
|---|---|---|
| `pancreas` | 83.7 s → 38.5 s (**2.2×**) | 140.4 s → 219.1 s (**0.64×**) |
| `lung` | 133.0 s → 79.1 s (**1.7×**) | 381.1 s → 877.4 s (**0.43×**) |
| `immune` | 134.5 s → 67.3 s (**2.0×**) | 393.4 s → 610.9 s (**0.64×**) |

Two separate causes. `mmd`'s penalty computes per-minibatch pairwise distances on a 256×20 latent, which is
launch-latency-bound — the card never gets to work and the host-device copies dominate. On top of that,
pinning TF32 off costs the Ampere-and-later tensor-core fast path, which widens the gap further: on `lung`,
running `mmd` on the GPU takes **longer than running all five models on CPU**. That is the price of a
device-independent recipe, and it is charged where you can see it rather than hidden.

So: use `--device cuda` for `cvae`; run `mmd` on CPU. And remember a GPU run is
`benchmark_comparable: false` either way, so the number you report should come from a CPU refit regardless.

### `pca` is a control, not a curation target

`pca` exists to (a) provide the uncorrected reference that `pcr_comparison` measures batch-variance
removal against, and (b) show the floor every corrector must clear. It applies no batch correction, so
"curating for `pca`" optimizes a raw feature geometry rather than an integration result — and it is the
one model whose score *rises* when the reference is destroyed. A run combining `--model pca` with
`--data` is therefore reported as `benchmark_comparable: false` and printed with a warning. **Never use
a `pca` run as the uncurated baseline for a corrected model**: `pcr_comparison` is 0.0 for `pca` by
construction, so the comparison manufactures a jump that has nothing to do with your curation.

### Why native rather than `harmonypy`

The previous wrapper shipped a "Harmony-lite" fallback that omitted the diversity penalty and ran *hard*
k-means. Without that penalty, k-means simply recovers the batches as clusters, so the per-cluster batch
offsets it then subtracts are ≈0 and the correction is a structural no-op — on the immune dataset the
median cluster was 100% single-batch at every iteration. Because `harmonypy` was also commented out of
`requirements.txt`, the package's published `harmony` numbers were produced by that no-op while being
attributed to Korsunsky 2019.

A native implementation removes the two-backend ambiguity entirely, keeps the install to the core
scientific stack, and matches how the sibling perturbation task ports GEARS rather than depending on
`cell-gears`. It also avoids a licence mismatch: `harmonypy` is GPL-3.0 and this package is MIT. The
diversity penalty — the mechanism that makes Harmony work — is implemented in full:

```
R[k, i] ∝ exp(-2 (1 - y_k · z_i) / σ) · Π_b (E[k,b] / O[k,b])^θ
```

`models/harmony.py` reports `median_cluster_batch_purity_per_iteration` so you can watch the penalty
working; a faithful Harmony drives it down, the old lite version left it pinned at 1.0.

## Where every hyperparameter comes from

A frozen benchmark has to answer "why that value?" for every number in its recipe, otherwise
the recipe is just someone's preference with a version number on it. Each entry below is also
machine-readable as `_parameter_provenance` in `../configs/models.json`.

| model | parameters | provenance |
|---|---|---|
| `pca` | `n_components=50` (shared) | **Convention.** 50 PCs is the scIB standard embedding width; every classical model projects into it so their geometries are directly comparable |
| `combat` | *none* | **Nothing to set.** Parametric empirical-Bayes ComBat estimates its per-batch location and scale priors from the data itself |
| `harmony` | `theta=2.0`, `sigma=0.1`, `ridge_lambda=1.0`, `max_iter=10` | **Published defaults** — these are Harmony's own (Korsunsky et al. 2019, and the same values in `harmonypy`) |
| `harmony` | `n_clusters=20` | **Deliberate deviation, and the only one.** Harmony sets `nclust = min(round(N/30), 100)`; this package keeps the `N/30` rule but caps it at 20 instead of 100 — see below |
| `cvae` | `latent_dim=20`, `hidden=256`, `n_layers=2`, `epochs=60`, `batch_size=256`, `lr=1e-3`, `weight_decay=1e-5` | **Shared package architecture, not scVI's defaults** — see below |
| `cvae` | `kl_weight=1.0`, `warmup_epochs=20` | `1.0` is the standard unweighted ELBO; the warm-up ramps KL over the first third of training, the scVI/β-VAE convention adapted to a 60-epoch budget |
| `mmd` | everything except `mmd_weight` | **Identical to `cvae` by design** — see below |
| `mmd` | `mmd_weight=20.0` | **The one tuned value in the file**, and the measurement is recorded in `_tuning_note` |

Two of those need the reasoning spelled out.

**Why `harmony`'s cluster count is capped at 20 rather than Harmony's 100.** The cluster count
is a function of reference size (`N/30`). In ordinary use that is fine — the reference is a
fixed atlas. Here the agent *chooses* the reference, so an uncapped rule would mean the number
of soft clusters changes with how many cells the curation kept: **the curation would be moving
the model, not just the data**, and a score difference would confound the two. Capping at 20
makes the count constant across every curation large enough to matter. The resolved value is
reported per run as `n_clusters_used`, so the rule is auditable rather than implicit.

**Why the two neural integrators share one architecture instead of each using its paper's.**
scVI's published capacity is `n_latent=10, n_hidden=128, n_layers=1`; SAUCIE's is different
again. Adopting each paper's would make a `cvae`-vs-`mmd` comparison an architecture
comparison *and* a mechanism comparison at once, and there would be no way to attribute a
difference to either. Holding capacity, depth, optimizer, batch size and epoch budget
identical means the only thing that differs is the batch-correction term — which is exactly
the axis this package is built to expose (architectural correction vs learned correction).
The cost is stated plainly: **neither is a reimplementation of its paper's full recipe**, and
`models/__init__.py` and every result's `model_backend` say so.

## Running on a multi-GPU Linux host

Nothing in this package is written against a particular GPU architecture, OS, or CUDA
version — there are no custom kernels, no compiled extensions, and no `sm_*` assumptions.
It runs wherever your `torch` build runs: A100 (sm_80), Ada, Hopper, Blackwell, or CPU only.
What *does* need care is the numerics, and three settings are handled for you.

### What the package pins for you

| setting | value | why |
|---|---|---|
| `torch.backends.cuda.matmul.allow_tf32` | `False` | TF32 evaluates float32 matmuls with a **10-bit mantissa instead of 23**. Every card from Ampere onward has TF32 tensor cores, so leaving this at the default would make an A100 and a consumer card compute different numbers under the same frozen recipe |
| `torch.backends.cudnn.allow_tf32` | `False` | **torch defaults this to `True`** — this is the one that bites silently |
| `torch.backends.cudnn.benchmark` | `False` | autotunes kernel choice per input shape, so the arithmetic can depend on what ran before it in the same process |

All three are set inside `deterministic_session` and **restored on exit**, so importing this
package never changes global torch state for anything else in your process. The enforced
state is recorded in every neural result as `backend_state`, and
`models/_torch.py:FROZEN_BACKEND_STATE` is the machine-readable declaration of that state, and every
neural result records what was actually in force -- so the two can be compared rather than trusted.

**Measured effect of adding this pin: none on the development host, and that is the expected
result.** These models are `Linear`-only, so cuDNN's TF32 setting never applies to them, and
`matmul.allow_tf32` already defaults to `False` in current torch. Re-running the full
reference grid after the pin landed reproduced every committed number **bit-identically**, on
CPU and on GPU. The pin is therefore not a bug fix — it is a *guarantee*. What it buys is
that the setting can no longer drift with a torch release that changes a default, with
ambient global state set by other code in the same process, or with a future model that adds
a convolution; and that whatever was in force is recorded in `backend_state` so a reader can
check it instead of trusting it.

**This costs speed on A100.** Pinning TF32 off gives up the tensor-core fast path for
float32 matmul. That is the correct trade here: the whole premise is that the model is
frozen and only the data varies, so a curation delta must not be contaminated by which GPU
ran it. If you want the speed back for exploratory work, that is a fork, not a flag.

### Which card, and running four at once

`--device` accepts `cpu`, `cuda`, and `cuda:N`. There is **no data parallelism** — one fit
uses one GPU. On a 4-GPU host the right pattern is four independent curation loops, one per
card, which is also how the curation loop wants to be parallelised anyway (different
curations, not one big model):

```bash
# One curation loop per card. CUDA_VISIBLE_DEVICES is preferred over --device cuda:N when
# separate PROCESSES share a host: it hides the other cards from every library, not just
# from us. Note it also renumbers, so cuda:0 here IS physical GPU 2.
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  OMP_NUM_THREADS=8 \
  python run_baseline.py pancreas --model cvae --split val \
      --device cuda --data curated_$gpu.h5ad --features curated \
      --out results/iter_$gpu.json &
done
wait
```

Three environment variables matter, and only the first is optional:

- **`CUBLAS_WORKSPACE_CONFIG=:4096:8`** — required by torch for deterministic cuBLAS, and it
  must be set **before the CUDA context is created**, so it has to be in the environment
  rather than set in Python. Without it every affected op emits a warning; the runner
  deduplicates them with a count, so an un-exported run stays *usable*, but it is not
  *clean*. The value actually used is recorded as
  `device_fingerprint.cublas_workspace_config`.
- **`OMP_NUM_THREADS`** — four concurrent processes each spawning one BLAS thread per core
  will oversubscribe a big node badly. Divide your cores by the number of concurrent runs.
- **`CUDA_VISIBLE_DEVICES`** — see above.

### Reading a result produced on a different machine

Your numbers will not match this repo's committed evidence exactly, and that is expected —
it was generated on a different OS and card. The result record separates what must match
from what may drift:

**Must match exactly, on any host.** `canonical_sha256`, the split/feature/evaluation-row
hashes, `config_sha256`, `metrics_version`, the label space, and the cell counts. If any of
these differ, the data or the frozen rule has changed and no metric comparison means
anything.

**May drift.** Every metric float. BLAS implementation, CPU architecture, GPU model, and
library versions all move the last digits. `configs/metrics.json` publishes a per-(dataset, model) `null_curation_band`; a difference smaller than that band is noise even on identical software.

**Records which hardware produced it.** Every neural run carries `device_fingerprint`:

```json
"device_fingerprint": {
  "device": "cuda:0", "device_name": "NVIDIA A100-SXM4-80GB",
  "device_capability": "sm_80", "cuda_version": "12.4",
  "torch_version": "2.6.0+cu124", "device_count": 4,
  "visible_devices": "2", "cublas_workspace_config": ":4096:8"
}
```

Compare `device_fingerprint` before comparing floats between two runs. Two results from
different cards are not directly comparable, which is why any `--device cuda` run is marked
`benchmark_comparable: false` — and why **the frozen recipe pins CPU**: a CPU refit is the
only thing this benchmark guarantees is comparable across hosts.

### The practical recommendation

Run `cvae` on GPU if you want it faster (~2x); run everything else on CPU, **including `mmd`, which is
slower on the GPU**. Either way, produce the number you actually report with a **CPU** refit — that is the
only device whose results are comparable across machines.

## Measured reference behaviour

Generated by `python run_baseline.py <dataset> --model pca combat harmony cvae mmd --split val` on the
uncurated canonical training reference; the full metric vectors for all three datasets are in
[`../benchmark_evidence/`](../benchmark_evidence/). CPU, seed 0, frozen recipe, default 2,000-gene HVG
panel. Bold marks the best **corrector** in a column — `pca` is the control and is excluded from it.

### pancreas, `--split val`

| model | overall | bio | batch | ari | label ASW | iso ASW | iLISI | PCR | seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pca` *(control)* | 0.592 | 0.652 | 0.500 | 0.509 | 0.573 | 0.457 | 0.189 | 0.000 | 0.8 s |
| `combat` | 0.764 | 0.721 | **0.830** | 0.743 | 0.583 | 0.507 | 0.428 | **0.991** | 2.7 s |
| `harmony` | 0.749 | 0.709 | 0.809 | 0.713 | 0.580 | 0.473 | **0.489** | 0.909 | 5.3 s |
| `cvae` | 0.721 | 0.702 | 0.749 | 0.519 | 0.603 | 0.672 | 0.468 | 0.645 | 74.0 s |
| `mmd` | **0.797** | **0.843** | 0.729 | **0.856** | **0.607** | **0.937** | 0.361 | 0.713 | 149.6 s |

`isolated_label_f1` is `null` on pancreas for every model: every label appears in the same number of
batches, so scIB's isolated-label rule selects an empty set. It is reported as `null` and excluded from
`metric_coverage`, never imputed — see [`../metrics/README.md`](../metrics/README.md).

Read the shape of this table, not just the winner. **`mmd` leads on `overall_score` (0.797) by leading on
biology, not on mixing** — its `bio_score` is 0.843 against combat's 0.721, its ARI is 0.856 against
0.743, and its isolated-label ASW is 0.937 against 0.507 — while its `batch_score` (0.729) is the *lowest*
of the four correctors. `combat` is the reverse: the strongest mixer (0.830 batch, PCR 0.991) with
middling biology. Those are genuinely different corrections, and a curation that helps one need not help
the other.

### All five models on all three datasets

`overall_score`, uncurated validation, CPU:

| model | `pancreas` | `lung` | `immune` | null band (worst) |
|---|---:|---:|---:|---:|
| `pca` *(control)* | 0.592 | 0.596 | 0.559 | 0.0073 |
| `combat` | 0.764 | **0.696** | 0.708 | 0.0075 |
| `harmony` | 0.749 | 0.680 | 0.702 | 0.0159 |
| `cvae` | 0.721 | 0.679 | **0.720** | 0.0101 |
| `mmd` | **0.797** | 0.671 | 0.677 | 0.0267 |

Three things to read off this table:

* **Every corrector clears the unintegrated control on every dataset.** That is the minimum a method set
  has to demonstrate before curation results computed with it mean anything.
* **No model wins everywhere, and each of the three real families wins once** — `mmd` on pancreas,
  `combat` on lung, `cvae` on immune. A single-dataset roster would have produced a confident and wrong
  ranking; this is the direct evidence for keeping three atlases.
* **`mmd` has the widest spread** (0.797 → 0.671) *and* the worst null band (0.0267 on immune, the
  dataset where it also scores worst). Prefer `combat` or `harmony` as the primary instrument and use
  `mmd` to check whether an effect survives a learned, composition-sensitive corrector.

Timings are wall-clock for the whole `run_baseline` call on this machine and are a ranking, not a spec:
the classical models are seconds, the neural models are 1–3 minutes on CPU per dataset. `--device cuda`
is the opt-in, at the cost of a non-comparable run — and it is a speed win only for `cvae`.

## Interface (`base.py` + `_common.py` + `_torch.py`)

```python
model.fit(reference: IntegrationInput) -> model                  # curated TRAIN cells only
model.transform(query: IntegrationInput) -> IntegrationResult    # held-out cells, out of sample
model.fit_transform(data) -> IntegrationResult                   # transductive diagnostic path only
```

`IntegrationInput` carries **expression, batch, cell IDs and gene IDs — and nothing else**. There is no
AnnData object and no `cell_type` field, so no model can reach a label even by accident.
`IntegrationResult.embedding` is validated to be finite, row-aligned and at least two-dimensional, and
carries `obs_names` so row alignment is checked rather than assumed.

Every **classical** model embeds through `_common.FrozenPCA`, a PCA fit once on the reference with an
explicit out-of-sample `transform`. It is **always centered**, on sparse and dense input alike: the
previous helper switched between `PCA` and `TruncatedSVD` by storage format, which silently switched
between centered PCA and uncentered SVD — two different embeddings for the same data, selectable by how
a curated artifact happened to be written.

The three **neural** models replace that step with a learned encoder, so their embedding width is
`latent_dim` (20) rather than `n_components` (50); both are reported in `model_metadata`, along with
`embedding_width`. What they keep is the same reference-only discipline, in `_torch.py`: a
`Standardizer` fitted on the reference and reused verbatim for the query — refitting it per query cohort
would be a transductive step hidden inside a preprocessing helper — and a batch vocabulary frozen in
sorted reference order, so an unfamiliar query batch cannot renumber the one-hot columns the decoder was
trained against.

## Determinism

All five models are byte-identical across repeated fits on identical input.
This was verified during development across all five models on CPU, and additionally for the two neural
ones on CUDA, and skips that half cleanly on a machine without a GPU. Seeds come from
`configs/models.json`; `--seed` overrides the *model* recipe only. The scorer's seed is separately frozen
in `configs/metrics.json` and is deliberately **not** reachable from the CLI — letting `--seed` reseed
the evaluator would make the evaluator part of the search space.

The neural models carry three extra determinism obligations, all covered above under the device policy:
seeded shuffling, `use_deterministic_algorithms`, and CPU-side weight init before the device move. They
also expose `history_` — the per-epoch mean training loss — so "did it actually train?" is an inspectable
question rather than an assumption. A network that trains to a constant satisfies every determinism and
shape check while being useless, so `history_` is asserted to fall and the latent is asserted not to
collapse.

## Unseen batches

`combat` and `harmony` estimate per-batch parameters on the reference and apply them by batch.
The neural models use batch during *training* only — `cvae` as a decoder covariate, `mmd` to group
cells inside a minibatch — over a batch vocabulary frozen in sorted reference order. This package's splits are stratified within batch, so every evaluation batch is
present in the canonical training set, but a *curated* reference could drop one. Each family degrades
explicitly rather than silently:

* classical — the cell is corrected with the grand/shared parameters only;
* neural — the cell gets an **all-zero** one-hot, the neutral covariate, rather than being renumbered
  into batch 0. In practice all three encoders are batch-free at inference by construction (`cvae`
  embeds with the posterior mean, which the batch one-hot never enters), so an unfamiliar query batch
  cannot corrupt the embedding at all. What it *does* mean is that the correction was never learned for
  that batch — which is exactly why the count is worth reporting.

In every case the count is reported as `query_cells_without_reference_batch` in `model_metadata`, so a
degraded run is visible in the record instead of being read as a curation result. The curated-artifact
validator additionally requires ≥10 retained cells from every canonical training batch, because ComBat's
empirical Bayes and Harmony's ridge design both need enough cells per batch to estimate anything at all.
