# Frozen annotation baselines

Every model implements `fit(X, y)` and `predict(X) -> Prediction`, where a
prediction contains aligned labels, known-class confidences, probabilities, and
class order. The runner supplies sparse `log1p(CP10k)` expression on 2,000
train-derived HVGs by default.

**Five frozen baselines: a negative control, two classical annotators, two neural annotators.**

| key | method | reimplements | fixed recipe / role |
|---|---|---|---|
| `majority` | training class prior | — | non-informative collapse control |
| `svm` | linear SVM | as benchmarked by Abdelaal et al. 2019 | balanced C=1 LinearSVC + 3-fold training-only sigmoid calibration |
| `logistic` | multinomial logistic regression | the CellTypist engine (Dominguez Conde et al. 2022) | balanced classes, L2, C=1 |
| `actinn` | 100–50–25 ReLU MLP | ACTINN (Ma & Pellegrini 2020) | Adam 1e-4, batch 128, L2 0.005, up to 50 epochs |
| `ssvae` | semi-supervised VAE, class-indexed latent prior | scANVI (Xu et al. 2021) | 128 hidden / 10 latent, 60 epochs, Adam 1e-3 eps 0.01 |

## Why these five

The selection rule is **field adoption**, not preference. `svm` and `actinn` are both members of the
roster benchmarked by **Abdelaal et al., *Genome Biology* 20:194 (2019)** — the reference benchmark for
automatic cell identification, and the source of two of this package's three datasets. `ssvae` is the
scANVI formulation, a member of the scIB roster and an Open Problems label-projection baseline.
`logistic` is the CellTypist engine (*Science* 376:eabl5197, 2022). So **both deep baselines are methods
the field actually benchmarks**, which is the requirement this roster is held to.

Two of the five are additionally forced by measurement rather than chosen:

- **`svm`** — Abdelaal's best-performing method overall, and the frozen default on `pancreas_crosstech`
  and `pbmc_crossprotocol`.
- **`logistic`** — the **only** model with a usable null-curation band on `pbmc_open_set` (0.0328,
  against `svm` 0.1402, `actinn` 0.1161). It is that dataset's frozen default for exactly this reason.

### What was removed, and why

An earlier revision shipped nine models. None was cut for being broken; all nine ran, and the
measurements are what decided each outcome.

| removed | published method | why |
|---|---|---|
| `scmap` | Kiselev et al., *Nat Methods* 15:359–362 (2018) | **The closest call of the four.** A genuine Abdelaal roster member, but both classical slots were already forced (above) and its band on `pbmc_open_set` is 0.0787 — unusable there. **Note the side effect:** `scmap` was the only model that ever *abstained*, so retiring it also retired this package's abstention axis. `coverage` is now constant at 1.0 and `selective_accuracy` was retired with it; see [`../metrics/README.md`](../metrics/README.md) |
| `centroid` | nearest class mean | **The best instrument in the package** by null-curation band (0.0074 / 0.0199 / 0.0027) and by far the cheapest. Cut on **adoption, against its own measurement**: nearest-centroid is a generic baseline, not a named benchmarked method. This is the one removal where the roster rule cost real measurement quality, and it is recorded rather than glossed |
| `knn` | distance-weighted kNN, `k=9` | Generic, and a poor instrument (0.0547 / 0.1222 / 0.0208) |
| `protonet` | prototypical networks (Snell et al., NeurIPS 2017) | A **better** instrument than `ssvae` on two of three datasets, and it beat `ssvae` on two closed-set datasets. But no prototypical-network method is a standard member of the cell-type annotation benchmarks, so it does not qualify as a deep annotator the field benchmarks. Cut on adoption |

`actinn` is kept despite being a mediocre instrument — its bands (0.0453 / 0.1161 / 0.0415) are wider
than its own best measured curation gain on `pbmc_open_set`. It is in the roster because it is one of
only two deep annotators here that the field benchmarks. **Treat it as a transfer check, not a primary
instrument.**

## Provenance, stated exactly

Only settings that trace to a published benchmark are attributed to one.

- `svm`: linear SVM was the strongest overall model *in Abdelaal et al.*, on their datasets. It is not
  uniformly the strongest here — see the leaderboard below — and its `pbmc_open_set` band makes it
  unusable on that dataset. It remains the closed-set default because it is a well-understood published
  reference with a tight band on both closed-set tasks.
- `logistic`: L2 multinomial logistic regression with balanced class weights is the CellTypist method.
  This package uses scikit-learn's implementation of that method; it does **not** vendor CellTypist's
  code or use its pretrained models.
- `actinn`: retains the published architecture, Xavier initialization, weight-only L2 objective, and
  staircase learning-rate decay, adapted to the benchmark's common `log1p(CP10k)`/HVG representation
  rather than its original preprocessing stack. It reserves a deterministic stratified 10% **inside the
  supplied training rows** for early stopping; canonical validation/test matrices and labels are never
  passed to `fit`.
- `ssvae`: a clean-room implementation of scANVI's objective. It does not import or copy `scvi-tools`.
  Every deviation from the paper is enumerated in the class docstring and summarised below. It trains a
  fixed budget on every supplied row and reserves nothing; see "Two recipe decisions".

`models.NEURAL` names the torch-backed models — `("actinn", "ssvae")`. Anything that sweeps "the neural
baselines" should read that tuple rather than hard-coding names. CPU is their frozen, comparable default;
`run_baseline.py --device cuda` is an explicit opt-in that marks the run non-comparable.

## The two neural models, and why they are two and not one

`actinn` is discriminative: every class is a row of a final weight matrix, learned by gradient descent,
and nothing about the training set survives into inference except those weights. `ssvae` decides a label
a different way, and that is the point — a benchmark that scores *curation* needs models that respond to
the training data through different channels, not two tunings of the same one.

`ssvae`'s loss contains a likelihood term, so it is penalised for reference cells it cannot *generate*,
not only for ones it mislabels. A curation that removes ambiguous or low-quality cells therefore moves
its reconstruction term as well as its classification term — a channel `actinn` does not have.

### `ssvae` — scANVI-style semi-supervised VAE

Hierarchical generative model: a cell type `c` and a nuisance variable
`u ~ N(0, I)` produce a latent state `z ~ N(mu(u,c), sigma(u,c))`, which produces
the expression profile. Inference runs `q(z|x)`, a classifier `q(c|z)` — the only
head used at prediction time — and `q(u|z,c)`. The prior over `z` is a mixture
*indexed by the label*, so cell types are separated in the latent space itself
rather than only by a discriminative head. The labelled objective is

```
-log p(x|z) + w * [log q(z|x) - log p(z|u,c) + KL(q(u|z,c) || N(0,I)) - log p(c)]
+ alpha * CE(q(c | mu_z(x)), c)
```

with `w` a 20-epoch linear KL warm-up and `alpha = 50` (scvi-tools'
`classification_ratio` default).

Deviations from scANVI, stated in the class docstring: **Gaussian likelihood with
a learned per-gene log-variance on `log1p(CP10k)`, not ZINB on counts** — the
runner's frozen representation is normalised log expression and a count
likelihood would be fabricating a distribution the input does not have, so this
is scANVI's latent structure and objective, not its noise model; **no batch
covariate**, because the annotation contract is `fit(X, y)` and harmonization is
the sibling package's task; **the unlabelled ELBO branch is not shipped**,
because `fit` only ever sees labelled reference rows and that branch could never
execute; **no dropout**, so `train()` and `eval()` are the same function; and a
20-epoch rather than 400-epoch KL warm-up. Layer sizes and the optimizer are the
scvi-tools defaults.

Note for readers of the "Optional ecosystem comparisons" section below: `ssvae`
is **not** scANVI and does not make `scvi-tools` a dependency. It is a native
torch implementation of the published model structure on this benchmark's frozen
representation.

### Two recipe decisions that were measured rather than assumed

Both apply to `ssvae` and not to `actinn`, whose published recipe is kept unchanged.

**No feature standardization.** A per-gene z-score fitted on the training rows is
the obvious inductive transform — the sibling batch-integration package uses one
— and it was implemented first. It costs a lot of score here, because every
evaluation split in this benchmark is a *different technology or protocol by
construction*: dividing by the reference's per-gene standard deviation bakes the
reference protocol's noise scale into the representation and inflates
near-constant genes. Measured through the full runner on `--split val`, seed 0,
with the shipped recipe otherwise unchanged, on all six model x dataset pairs. (`protonet` was retired
from the roster after this measurement; its three rows are kept because they are the evidence for this
decision and deleting them would leave the conclusion unsupported.)

| model | dataset | z-scored | raw `log1p(CP10k)` | Δ (raw − z) |
|---|---|---:|---:|---:|
| `protonet` | `pancreas_crosstech` | 0.7730 | **0.8682** | +0.0952 |
| `protonet` | `pbmc_open_set` | 0.7140 | **0.7954** | +0.0814 |
| `protonet` | `pbmc_crossprotocol` | 0.8203 | **0.8344** | +0.0141 |
| `ssvae` | `pancreas_crosstech` | 0.7872 | **0.8509** | +0.0637 |
| `ssvae` | `pbmc_open_set` | 0.7637 | **0.8088** | +0.0451 |
| `ssvae` | `pbmc_crossprotocol` | **0.8167** | 0.8136 | −0.0031 |

Raw wins five of six, by up to 0.095. The sixth goes the other way by 0.0031,
which is smaller than `ssvae`'s own noise floor on that dataset and is reported
rather than dropped. The size of the gap tracks how far the split reaches: it is
largest on `pancreas_crosstech`, whose splits are whole *sequencing
technologies*, and vanishes on `pbmc_crossprotocol`, whose splits are protocols
within one tissue — which is the pattern the explanation predicts, and is the
reason to prefer raw rather than the two-dataset average. Neither source paper
standardizes, so raw is also the faithful reading. Both models now consume the
runner's matrix exactly as `actinn` already does.

**No early stopping (`early_stopping=False`).** Both models train a fixed budget
and keep the final weights, which is what both source recipes do — Snell et al.
train a fixed episode count under a learning-rate schedule, and `scvi-tools`
defaults scANVI to `early_stopping=False`. But the reason ACTINN's convention was
not simply reused is measured: **an in-distribution holdout cannot see transfer
degradation.** Traced per epoch on `pancreas_crosstech`, holdout accuracy is
0.961 after one epoch and never leaves 0.96–0.98, while cross-technology
validation macro F1 is still moving over a 0.15-wide range. On `pbmc_open_set`
the cross-entropy monitor selected epoch 2 for `ssvae`, where validation known
macro F1 is 0.658 against 0.81 at the plateau — and **0.4438** after the runner's
0.70 rejection, because a two-epoch model is not confident enough to clear it.
Every monitor tried (cross-entropy; error rate; error rate with a
sub-granularity cross-entropy tie-break) selected an epoch in the first three.
The checkpointing machinery is retained and `early_stopping=True` turns it on
with the error-rate-first monitor; the shipped recipe does not use it, and
`parameters()` reports `early_stopping`, `early_stopping_split` and
`early_stopping_monitor` so a run is never ambiguous about which it did.

`actinn` keeps its published early-stopping recipe and its stratified 10%
internal holdout unchanged. This is a difference between the models, not an
inconsistency: ACTINN's paper specifies early stopping and the other two do not.

### Rare classes: behaviour at the `MIN_CELLS_PER_LABEL` floor

`data.curated.validate_curated_train` accepts a curated training set with as few
as **3 cells per class**. That is the hardest legal input a model here can be
handed, so it was run rather than reasoned about: a legal curated
`pancreas_crosstech` training file thinned to exactly 3 cells for every one of the
12 classes — 36 training cells in total, against the canonical 8,549 — scored on
the full canonical validation split.

| model | macro F1 from 36 cells (cpu) | same on cuda | macro F1 from all 8,549 | classes predicted | deterministic |
|---|---:|---:|---:|:--:|:--|
| `ssvae` | **0.7337** | 0.7337 | 0.8509 | 12/12 | cpu ✓ cuda ✓ |
| `actinn` | **0.2057** | 0.2057 | 0.8396 | 7/12 | cpu ✓ cuda ✓ |

Both models ran twice per device and reproduced their own device's `prediction_tuple_sha256` exactly, and
**cpu and cuda agree to four decimals on both** — which is the initialise-before-move rule working: the
two devices genuinely start from the same weights.

Two things to read carefully.

**`actinn` collapses.** 36 examples is not enough to fit a 2000-100-50-25 softmax stack: macro F1 falls
to 0.2057 and it emits only 7 of
the 12 classes. That is the expected failure of a purely discriminative model, and it is the clearest
single demonstration of why the roster needs a second neural model that decides labels a different way:
`ssvae` degrades to 0.7337 and still emits all 12, because a class-indexed
latent prior remains estimable from three cells.

**A previously published claim here did not reproduce, and is withdrawn.** An earlier revision of this
file reported `ssvae` scoring **0.9010** at the 36-cell floor — *higher* than its 0.8509 on the full
8,549-cell training split — and offered class imbalance as the explanation. Re-measured against the
shipped code it scores 0.7337, which is **below** the full-data number, so
the striking part of that claim is not reproducible and should not be relied on. The measurement is
sensitive to *which* three cells per class are drawn, and the original selection was not recorded; this
one uses `numpy.random.default_rng(0)` over the canonical training rows. The underlying mechanism —
macro F1 weights classes equally while an unweighted cross-entropy spends capacity in proportion to class
size, and this split runs from 18 to 2,525 cells per class — is still real and still worth probing with a
curation. It is simply not evidenced by this number.

This is a **stress test, not a recommended operating point**: 36 cells means every posterior is close to
uninformative on classes the query splits finely, and it is a single seed with no null-curation band
behind it. What it establishes is narrower and more useful — nothing crashes at the legal floor, nothing
silently degrades to a constant prediction, and the failure that does occur (`actinn`) is visible in
`n_predicted_classes` and `min_per_class_recall` rather than hidden behind an average.

## Device policy (both neural models)

CPU is the frozen default and the only cross-machine-comparable recipe.
`device="cuda"` is an explicit opt-in: it is supported, it is deterministic on a
given card, and it is recorded as device-specific in
`parameters()["device_is_frozen_default"]`. GPU numbers must not be pooled with
CPU numbers. `models/_torch.py:resolve_device` **refuses to fall back** — asking
for `cuda` on a machine without CUDA raises rather than quietly producing CPU
numbers under a `cuda` label.

Determinism is enforced rather than hoped for. Every fit seeds python/numpy/torch,
draws minibatches and episodes from a dedicated seeded generator, runs under
`torch.use_deterministic_algorithms(True, warn_only=True)`, and **initializes
weights on CPU from a dedicated generator before moving the module to the
device**. That last one is load-bearing twice over: a CPU `torch.Generator`
cannot seed a CUDA tensor, so initializing after `.to("cuda")` silently falls
back to the global CUDA RNG; and doing it in this order makes the starting
weights bit-identical on both devices, so any CPU/GPU difference can only come
from kernel arithmetic.

**A correction, because the earlier version of this file got the diagnosis wrong.** `actinn`
used to move ~0.08 between cpu and cuda, and this file attributed it to "a collapsed model is
where kernel arithmetic gets amplified". That was not the cause. ACTINN built its network,
moved it to the device, and *then* initialised the weights — so on CUDA the draw came from the
CUDA RNG and the two devices started from **different weights**. They were not the same
experiment. Measured before the fix: known macro F1 0.786 (cpu) vs 0.692 (cuda) on
`pbmc_open_set`, a 0.094 gap wider than actinn's own null-curation band. `models/_torch.py`
and this file both stated the build → initialise → move rule; ACTINN predated it and did not
follow it. After the fix the gap is **0.0000 to four decimals on both PBMC datasets**.

What remains is genuine kernel arithmetic, and it is model-shaped rather than device-shaped:

| model | cpu vs cuda, `pbmc_crossprotocol` | `pbmc_open_set` |
|---|---:|---:|
| `actinn` | 0.0000 | 0.0000 |
| `protonet` | 0.0065 | 0.0058 |
| `ssvae` | 0.0256 | 0.0177 |

`ssvae` is the widest because a VAE's training trajectory is chaotic: 60 epochs of
reparameterised sampling amplify a float32 kernel difference. Its noise generator is already a
CPU generator whose draws are moved to the device, so the divergence is arithmetic, not
seeding. Both gaps sit inside their models' null-curation bands. `run_baseline.py --device {cpu,cuda}`
exposes this from the command line; a `cuda` run is recorded (`device`, `device_is_frozen_default`)
and marked `benchmark_comparable: false`. One model-specific detail follows the same principle:
`ssvae` draws its reparameterization noise from a dedicated **CPU** generator and copies it to
the device, so the two devices see the same noise sequence and a device difference cannot come
from a different sample rather than from kernel arithmetic.

Measured on this machine (RTX 4070, torch 2.6.0+cu124, CUDA 12.4), `--split val`,
seed 0, two independent fits per model per device. Every fit reproduced its own
device's `prediction_tuple_sha256` exactly; no CPU/GPU pair matched, which is the
expected outcome and the reason CPU is frozen:

| dataset | model | CPU | CUDA | Δ | its null band | CPU s | CUDA s |
|---|---|---:|---:|---:|---:|---:|---:|
| `pancreas_crosstech` | `actinn` | 0.8396 | 0.8396 | 0.0000 | 0.0453 | 22 s | 13 s |
| `pancreas_crosstech` | `ssvae` | 0.8509 | 0.8446 | 0.0063 | 0.0425 | 104 s | 55 s |
| `pbmc_crossprotocol` | `actinn` | 0.7941 | 0.7941 | 0.0000 | 0.0415 | 9 s | 6 s |
| `pbmc_crossprotocol` | `ssvae` | 0.8136 | 0.8392 | 0.0256 | 0.0196 | 98 s | 53 s |
| `pbmc_open_set` | `actinn` | 0.6329 | 0.6329 | 0.0000 | 0.1161 | 12 s | 7 s |
| `pbmc_open_set` | `ssvae` | 0.8088 | 0.7912 | 0.0177 | 0.0321 | 53 s | 29 s |

Three things to read off that table, and the middle one is the important one.

**`actinn` is bit-identical across devices on all three datasets** (Δ = 0.0000). That is the
initialise-before-move rule working: the two devices start from the same weights, and ACTINN's short
training run does not accumulate enough float divergence to change a prediction. Before that bug was
fixed, `actinn` moved 0.094 between devices on `pbmc_open_set`.

**`ssvae` is not, and on one dataset it moves further than its own noise band.** On
`pbmc_crossprotocol` the device gap is **0.0256 against a null-curation band of 0.0196** — a switch from
CPU to GPU, changing nothing else, moves the headline by *more* than a scientifically identical
re-curation does. A VAE's training trajectory is chaotic: 60 epochs of reparameterised sampling amplify a
float32 reduction-order difference into a measurably different optimum, and its noise generator is already
a CPU generator whose draws are copied to the device, so this is arithmetic rather than seeding.

**That single row is the entire argument for pinning CPU.** If GPU and CPU numbers were pooled, an agent
could bank a device switch as a curation win on that dataset and the result would clear the noise floor.
The other five rows sit comfortably inside their bands — but "usually inside the band" is not a property
you can build a comparability rule on, and the one exception is why `--device cuda` marks a run
`benchmark_comparable: false` rather than merely annotating it.

**There is essentially no speedup, and for `actinn` there is none at all.** Measured through the shipped
CLI with TF32 pinned off:

| dataset | `actinn` CPU → CUDA | `ssvae` CPU → CUDA |
|---|---|---|
| `pancreas_crosstech` | 23.2 s → 23.9 s (**0.97×**) | 108.1 s → 86.4 s (**1.25×**) |
| `pbmc_crossprotocol` | 10.2 s → 11.0 s (**0.93×**) | 100.4 s → 81.4 s (**1.23×**) |
| `pbmc_open_set` | 12.8 s → 13.6 s (**0.94×**) | 55.3 s → 45.5 s (**1.22×**) |

These are small networks on 2,000 features: the per-batch host-to-device copy is a real fraction of the
work, and pinning TF32 off gives up the tensor-core fast path that would otherwise pay for it. `actinn` is
marginally **slower** on GPU on all three datasets; `ssvae` gains about 20–25%.

**The practical consequence: on this package there is no performance reason to use the GPU.** `--device
cuda` exists so the code path is exercised and available, not because it buys time. Run on CPU, which is
also the only device whose numbers are comparable across machines. Times are
`timing_seconds.fit + .predict`.

## Where every hyperparameter comes from

A frozen benchmark has to answer "why that value?" for every number in its recipe. The two
neural models take opposite approaches here, and that is deliberate.

| model | parameters | provenance |
|---|---|---|
| `majority` | *none* | Predicts the training class prior; nothing to set |
| `svm` | `C=1.0` | **scikit-learn default.** Not tuned — tuning it per dataset would make part of the model a function of the data the agent supplies |
| `svm` | `class_weight="balanced"` | **Package choice**, stated rather than inherited: the headline is macro F1, which weights every class equally, so an unweighted loss would optimise a different objective than the one being scored |
| `svm` | 3-fold sigmoid `CalibratedClassifierCV` | Needed because `LinearSVC` emits a decision function, not a posterior, and the open-set rejection rule gates on a probability. Folds drop automatically when a class is too small, and the run records which path it took via `confidence_is_posterior` |
| `logistic` | `C=1.0`, L2, `class_weight="balanced"`, multinomial | scikit-learn defaults plus the same balanced-class choice. This is the CellTypist method; the implementation is scikit-learn's, not CellTypist's code or its pretrained models |
| `actinn` | `100-50-25`, `lr=1e-4`, `weight_decay=0.005`, `batch_size=128`, `max_epochs=50`, staircase decay | **The published ACTINN recipe** (Ma & Pellegrini 2020), kept unchanged including its Xavier init and weight-only L2 objective. The only adaptation is the input representation: this package's common `log1p(CP10k)` / HVG matrix rather than ACTINN's own preprocessing stack |
| `ssvae` | `n_hidden=128`, `n_layers=1`, `n_latent=10`, Adam `lr=1e-3` `eps=0.01` `wd=1e-6`, `early_stopping=False` | **The `scvi-tools` defaults for scANVI**, adopted wholesale |
| `ssvae` | `max_epochs=60`, KL warm-up over 20 epochs | **Two deviations**, both forced by the budget: scvi-tools warms KL over 400 epochs, which would never complete inside a 60-epoch run — the class-indexed prior would then never reach full weight, and that prior is the one thing distinguishing this model. Five deviations in total are enumerated in the class docstring |

**Why `actinn` follows its paper and `ssvae` follows its library.** Each is the closest thing
to "the published recipe" that exists for that method: ACTINN's paper specifies its training
recipe explicitly, while scANVI's is defined in practice by `scvi-tools`' defaults. Neither
was tuned on this benchmark's data. That matters more than internal consistency between the
two: a baseline tuned on the task it is used to score stops being a fixed instrument, and
every curation delta measured against it would be partly a measurement of the tuning.

**Nothing in either package's roster was tuned per dataset.** One value in the sibling
batch-integration package (`mmd_weight`) was tuned, once, across all three datasets
simultaneously and for consistency rather than peak — and it carries its measurement in the
config. That is the only tuned number in either recipe.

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
  python run_baseline.py pancreas_crosstech --model ssvae --split val \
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
library versions all move the last digits. `data/configs.py:NULL_CURATION_BAND` publishes a per-(dataset, model) band; a difference smaller than that band is noise even on identical software.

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

**Run everything on CPU.** Measured on this package the GPU buys nothing useful — `actinn` is marginally
slower and `ssvae` gains ~20% — and CPU is the only device whose results are comparable across machines.
`--device cuda` exists so the path is available and exercised, not because it saves time.

## Measured validation leaderboard

Headline metric on `--split val`, seed 0, canonical (uncurated) training split, HVG features, **CPU**,
every model in `MODEL_REGISTRY` against every dataset in `data.configs.DATASETS`. `pbmc_open_set` reports
`known_macro_f1`, its registered development metric; the others report `macro_f1`. Bold is the best entry
in a column among the four real models (`majority` is the control and is excluded).

| model | `pancreas_crosstech` | `pbmc_crossprotocol` | `pbmc_open_set` (known) |
|---|---:|---:|---:|
| `majority` *(control)* | 0.0324 | 0.1070 | 0.0000 ‡ |
| `svm` | 0.8663 | 0.8369 | 0.5953 ‡ |
| `logistic` | **0.8747** | **0.8457** | 0.7864 |
| `actinn` | 0.8396 | 0.7941 | 0.6329 |
| `ssvae` | 0.8509 | 0.8136 | **0.8088** |

‡ **Guard not passed, so the run is not `score_valid`.** On `pbmc_open_set` the guard is
`known_call_rate ≥ 0.50`: `ssvae` 0.9397, `logistic` 0.8092 and `actinn` 0.7368 clear it; `svm` **0.4803**
and `majority` 0.0000 do not. `svm` rejects more than half of the genuinely-known cells at the canonical
0.70 operating point — a real property of the model on this dataset, not a bug, and the reason `logistic`
is that dataset's frozen default. Every closed-set run passes its `coverage ≥ 0.95` guard.

Fit-plus-predict cost (`timing_seconds.fit + .predict`, CPU, this machine), with each model's worst
null-curation band alongside — cost and *usability as an instrument* are different questions:

| model | `pancreas_crosstech` | `pbmc_crossprotocol` | `pbmc_open_set` | band (worst) |
|---|---:|---:|---:|---:|
| `majority` | 0.0 s | 0.0 s | 0.0 s | 0.0000 |
| `svm` | 23.8 s | 8.7 s | 8.9 s | 0.1402 |
| `logistic` | 0.6 s | 1.5 s | 0.9 s | 0.0328 |
| `actinn` | 21.2 s | 9.2 s | 12.0 s | 0.1161 |
| `ssvae` | 103.1 s | 97.4 s | 53.4 s | 0.0425 |

Four things to read off these tables, including two that are uncomfortable:

* **`svm` never wins a dataset**, despite being Abdelaal's best method overall and this package's frozen
  default on two datasets. `logistic` beats it on both closed-set tasks (0.8747 vs 0.8663; 0.8457 vs
  0.8369) at a fraction of the cost, and `svm` fails the guard outright on `pbmc_open_set`. It remains the
  closed-set default because it is a well-understood published reference with a tight band, not because it
  wins — and this table exists so nobody has to take that on trust.
* **Each family wins something.** `logistic` takes both closed-set tasks; `ssvae` takes the open-set task
  (0.8088) with the highest known-call rate (0.9397). No model saturates any dataset, and no dataset is
  redundant.
* **`actinn` is the weakest real model on two of three datasets** and the noisiest instrument (bands
  0.0453 / 0.1161 / 0.0415). It earns its slot on adoption — an Abdelaal roster member and one of only two
  deep annotators the field benchmarks — not on performance.
* **A guard fires that the headline cannot see.** On `pbmc_open_set`, `actinn` scores a respectable
  0.6329 known macro F1 while `min_per_class_recall` is **0.0000** — a scored class is never recovered
  once — *and* `n_predicted_classes` is 7 of 7, so the label is still emitted somewhere, just never on the
  right cells. Neither the headline nor the class count catches this alone.

`coverage` is 1.0 on every run in these tables, a consequence of the roster cap: `scmap` was the only
model that ever abstained. See [`../metrics/README.md`](../metrics/README.md).

**Regenerating.** Roster-driven: iterate `data.configs.DATASETS` x `models.MODEL_REGISTRY` over
`python run_baseline.py <dataset> --model <model> --split val`; do not hard-code names.

## Null-curation noise band

Deterministic refits are byte-identical (below), but that is not the same as a stable *score*: hand a
model a different random half of the same training data and the headline moves.
`data/configs.py:NULL_CURATION_BAND` records that spread for every (dataset, model) pair — `2 * sd` of
the headline over **eight** identical 50%-retention curations differing only by RNG seed.

**A curation delta smaller than its (dataset, model) band is sampling noise, not a result.** The bands
are **model-dominated, not dataset-dominated**: `logistic` is tight on all three (0.0117–0.0328) and
`actinn` is loose on all three (0.0415–0.1161). `svm` is the exception that matters — tight on both
closed-set tasks (0.0184, 0.0134) and unusable on `pbmc_open_set` (0.1402).

`majority` is exactly 0.0000 by construction: it predicts the training class prior, so a different
random subset of the same distribution yields the same prediction.

The estimator changed in this revision. v1 reported `max − min` over four seeds; the range of a
4-sample set is high-variance, grows with sample count, and an independent re-measurement moved
individual bands by 2× in *both* directions. See `agent_docs/task_reference.md` §4 for the full table
and how to use it.

## Determinism

Every model is deterministic: fitting twice on identical input and predicting
gives byte-identical labels, confidences, probabilities, and class order. **No
model fails.** Verified by comparing the runner's `prediction_tuple_sha256` across independent refits.
The four passes below were run against the 9-model roster that preceded the cap at five; every model
still in the registry is covered by them:

1. **Full grid, CPU.** Two complete `run(...)` sweeps over all 27 model x dataset
   combinations: **27 of 27 hashes matched**, including `ssvae`, `actinn` and the
   CV-calibrated `svm`.
2. **GPU.** The neural models fit twice on `cuda` (RTX 4070) on
   `pancreas_crosstech` and `pbmc_open_set`: 6 of 6 reproduced their own device's
   hash.
3. **`actinn` regression control.** `actinn` now resolves its device through the
   shared `_torch.resolve_device` rather than a bare `torch.device(...)`. Its
   hashes on `pancreas_crosstech` (`dab24d97…`) and `pbmc_open_set`
   (`4f7b9457…`) are **bit-identical before and after** that refactor, so the
   change is inert on results — it only turns an unavailable `cuda` into an
   immediate, legible error.
4. **At the rare-class floor.** The 36-cell curated file described above, 3
   models x 2 devices x 2 fits: 6 of 6 reproduced.

Note that the runner canonicalizes training row order by `source_index` before
`fit`, which is what makes the order-sensitive fits (`svm`'s calibration folds,
`actinn`'s batching, `ssvae`'s minibatching) reproducible; calling `fit` directly on a
row-permuted copy of the same matrix is not guaranteed to reproduce a hash.

CPU and GPU are **not** bit-identical to each other and are not expected to be —
that is the entire reason CPU is the frozen default; the measured cross-device gap
is tabulated under "Device policy" above.

## Confidence and rejection

`BaseCellTypeModel.confidence_is_posterior` declares whether
`Prediction.confidence` is the posterior of the emitted label, i.e.
`probabilities[row, classes == labels[row]]`. It is reported by `parameters()`
for every model.

- `logistic` and `actinn` expose ordinary normalized class probabilities; confidence is the posterior of
  the emitted label (`True`).
- `ssvae` predicts with `q(c | mu_z(x))`, a genuine categorical posterior whose argmax is the emitted
  label (`True`).
- `svm` wraps LinearSVC in three-fold sigmoid `CalibratedClassifierCV`, using only supplied training rows;
  its confidence is a calibrated known-class posterior (`True`). **If a class has fewer than two training
  rows it degrades to a softmax over `decision_function` and reports `False`** — this is the only path in
  the current roster that can set the flag false, and it is reachable from a legal curated artifact, so
  the flag is checked rather than assumed.
- `majority` returns the training prior for every cell (`True`, trivially).

Consequently, on a model with `confidence_is_posterior = False`, ECE (computed from `confidence`) and
any statistic computed from `probabilities` describe two different decision functions and must not be
read as one calibration story. The result JSON records the flag so this is checkable after the fact.

### `ssvae`'s open-set win is partly overconfidence

`ssvae` takes `pbmc_open_set`, and part of how it does so is by being **less well calibrated** than the
model it beats. Measured on `pbmc_open_set` validation, seed 0, CPU:

| model | known macro F1 | known-call rate | ECE | passes guard |
|---|---:|---:|---:|:--|
| `ssvae` | 0.8088 | 0.9397 | 0.1863 | yes |
| `logistic` | 0.7864 | 0.8092 | 0.1391 | yes |
| `actinn` | 0.6329 | 0.7368 | 0.1458 | yes |
| `svm` | 0.5953 | 0.4803 | 0.2361 | **no** |

`ssvae` clears the 0.70 rejection gate on 94% of known cells against `logistic`'s 81%, and it does so at
**1.3× the expected calibration error** (0.1863 vs 0.1391). So part of its known-macro-F1 advantage is
that it abstains less because it is rarely unsure, not only because it is right more often. `svm` sits at
the opposite extreme and fails the guard outright: ECE 0.2361 and a known-call rate of 0.4803.

Validation on this dataset is **known-only by design**, so `unknown_auroc` is `null` there and the
question cannot be settled on val — check unknown AUROC/AUPR on the locked test split before treating
`ssvae` as an open-set *detector* rather than a closed-set classifier that happens to be confident.

Neither neural model applies temperature scaling, and adding one would be a decision rule fitted from the
curated rows — which would make part of the model a function of the curation, the exact failure this
package removed when it froze `scmap`'s gate (and, ultimately, retired that model).

**The `pbmc_open_set` default remains `logistic`.** It passes the guard, its ECE is the lowest of the four
real models, and `NULL_CURATION_BAND` measures it at 0.0328 against `svm`'s 0.1402 and `actinn`'s 0.1161.
`ssvae` scores higher (0.8088) and its band is comparable (0.0321), so it is a legitimate second
instrument — but the default is the model whose *calibration* is trustworthy at the frozen operating
point, because the guard is evaluated there. Never tune a threshold on final test labels.

## Optional ecosystem comparisons

The upstream **scANVI** and **CellTypist** *packages* are important published
systems but are intentionally not runtime dependencies: `scvi-tools` adds a large
generative stack and CellTypist ships external pretrained models. `ssvae` is a
native torch implementation of scANVI's published model structure on this
benchmark's frozen representation — it is not the scANVI package, does not load
pretrained weights, and differs from scANVI in the ways listed in its class
docstring (Gaussian rather than ZINB likelihood, no batch covariate, no
unlabelled branch). Their roles and licenses are documented in
`agent_docs/prior_knowledge.md`; exported data can be evaluated externally as
long as the fixed splits and metrics are respected.
