# Models — the frozen roster

Five baselines: a negative control, a non-PLM linear comparator, and three neural models. All are
implemented here from published descriptions — no `fair-esm`, no `bio-embeddings`, no R, and no GPL code
in the dependency graph. `transformers` is used only to load the frozen ESM-2 checkpoint.

| model | kind | mechanism |
|---|---|---|
| `mean` | control | training-mean constant; learns nothing from sequence |
| `aa_property_ridge` | linear | ridge on BLOSUM62 + physicochemical substitution features |
| `seq_cnn` | neural | 1D CNN over the mutated sequence, trained from scratch |
| `esm2_ridge` | neural (PLM) | ridge on frozen ESM-2 embeddings — **the default** |
| `esm2_mlp` | neural (PLM) | MLP head on the same frozen embeddings |

## Measured leaderboard

Spearman on the **validation** split, uncurated canonical training data, CPU recipe, seed 0.

| model | `blat_ecolx` | `pten_human` | `tpmt_human` | `cp2c9_human` |
|---|---:|---:|---:|---:|
| `mean` *(control)* | null | null | null | null |
| `aa_property_ridge` | 0.465 | 0.252 | 0.226 | 0.310 |
| `seq_cnn` | 0.177 | 0.135 | 0.183 | −0.028 † |
| `esm2_ridge` | 0.282 | 0.274 | 0.193 | 0.430 |
| `esm2_mlp` | **0.633** | **0.359** | **0.316** | **0.531** |

† `seq_cnn` on `cp2c9_human` is at chance. Seed 0 (the frozen recipe) happens to give −0.028; across five
seeds the mean is +0.023 ± 0.030. Do not read the sign — read the section below.

Three things a reader should take from this table.

**`mean` reports `null`, and that is correct.** It predicts a constant; a constant has no rank order;
every rank statistic is undefined. The scorer names the degeneracy through `constant_prediction: true`
rather than inventing a number. See `metrics/README.md`.

**No model wins everywhere except `esm2_mlp`, and the others disagree about which dataset is hard.**
`esm2_ridge` scores 0.282 on `blat_ecolx` and 0.430 on `cp2c9_human`; `aa_property_ridge` reverses
that ordering (0.465 vs 0.310 — it beats `esm2_ridge` outright on `blat_ecolx` and loses to it on
`cp2c9_human`). The two agree only that `tpmt_human` is the hardest of the four. That disagreement is
the direct evidence for scoring on four assays rather than one, and the reason a curation gain
measured on one model is not evidence about another.

**`esm2_mlp` beats `esm2_ridge` everywhere, by a lot.** This inverts the usual expectation that a linear
probe on frozen embeddings is hard to beat. It is the expected direction *here*: single substitutions of
one protein produce nearly identical mean-pooled embeddings, so the signal lives in small differences
that a linear head cannot amplify and a non-linear one can. The two share the checkpoint and the
embedding pipeline by design, so the gap isolates head capacity rather than confounding it with
representation.

## Why these five

Selection rule is **field adoption**, not "what scores well here".

| model | reimplements | adoption evidence |
|---|---|---|
| `mean` | class-prior analogue for regression | the floor every real model must beat |
| `aa_property_ridge` | substitution-chemistry regression: BLOSUM62 (Henikoff & Henikoff, *PNAS* 89:10915-10919, 1992) with Kyte-Doolittle (1982), Grantham (1974), Zamyatnin (1984), Pace-Scholtz (1998) scales | fills the non-PLM linear role ProteinGym's one-hot ridge plays, on features that survive this split |
| `seq_cnn` | the CNN baseline of FLIP (Dallago et al., *NeurIPS 2021 D&B*) | FLIP's standard from-scratch baseline for protein fitness regression |
| `esm2_ridge` | frozen PLM embeddings + ridge (Notin et al., ProteinNPT, *NeurIPS 2023*); ESM-2 from Lin et al., *Science* 379:1123-1130, 2023 | the core supervised baseline of the ProteinGym benchmark this package inherits |
| `esm2_mlp` | the same family with a trained non-linear head | ProteinGym supervised benchmark; closest feasible analogue of its trained heads |

Three of the five are neural, all three from field-benchmarked families. ProteinGym and FLIP are both
named in this task's scorecard entry.

## Why the non-PLM baseline is not a one-hot ridge

ProteinGym reports ridge on a position × amino-acid one-hot as its non-PLM baseline, and that is the
model a reader will expect to find here. **It is not shipped, because under this package's split it
cannot produce a score at all.**

In a single-mutant DMS assay each (position, amino acid) pair occurs exactly once, and the split is
position-disjoint. So every evaluation variant sits at a residue absent from training, its one-hot
vector is all zeros, and the ridge head returns its intercept for every row. The prediction is a
**literal constant**: rank statistics are undefined, and the scorer's `constant_prediction` guard reports
`null`. Measured on all four datasets, at every alpha tried. It is a structural property of the split,
not a tuning failure.

A note for anyone comparing against published cross-validated numbers: a 5-fold CV version of the same
model *does* produce small non-zero values, roughly 0.00 to −0.09. Those are an artifact of pooling
folds — each fold contributes a different intercept, and the step between intercepts manufactures a rank
order out of nothing. Under this package's single fixed split there is no such step, and the prediction
is constant.

Shipping a model that returns `null` on every dataset would put a permanently uninformative instrument
in a roster of five, so the slot went to `aa_property_ridge`: same linear, non-PLM idea, on features that
are position-*independent* and therefore mean the same thing at an unseen residue. The one-hot
featurizer remains in `models/_features.py` for anyone reproducing the finding.

## Parameter provenance

Every value below is either a library default left untouched or a published architecture's shape. **No
hyperparameter was tuned per dataset**, which is the property that matters for a frozen recipe — a
recipe tuned per dataset would let model choice absorb credit that belongs to curation.

**`mean`** — no free parameters.

**`aa_property_ridge`** — `alpha=1.0`, scikit-learn's `Ridge` default, untuned. The 57 features are
fixed and published (20 wild-type one-hot, 20 substituted one-hot, 1 BLOSUM62 exchangeability, 5 scales
× {wt, mut, delta}, 1 relative position); none was selected by looking at validation scores. Features
are standardized on the **training** rows and those statistics reused at predict time, so a query cannot
leak its own distribution into its prediction.

**`seq_cnn`** — `channels=128`, `kernel_size=5`, `n_blocks=2`, `epochs=60`, `batch_size=64`, AdamW at
`lr=1e-3`, `weight_decay=1e-4`. FLIP's published CNN is a small convolutional encoder with mean pooling
and a linear head; this is that architecture at the scale these assays support (2.2k–4.4k training
variants). `GroupNorm(1, C)` is used rather than BatchNorm so the result cannot depend on batch
composition.

**`esm2_ridge`** — `checkpoint=facebook/esm2_t12_35M_UR50D`, `alpha=1.0` (untuned),
`embed_batch_size=32`. Checkpoint choice is the one decision measured rather than inherited; see below.

**`esm2_mlp`** — same checkpoint and embedding pipeline as `esm2_ridge` **by design**, so a difference
between the two isolates head capacity. `hidden=256`, `n_layers=2`, `epochs=100`, `batch_size=128`,
AdamW at `lr=1e-3`, `weight_decay=1e-4`. No dropout, so `train()` and `eval()` agree exactly and repeated
refits are byte-identical. The target is standardized and inverted at predict time, because DMS scores
span ranges from ~1.4 to ~8.6 wide across these assays and one fixed learning rate cannot serve all of
them otherwise.

## The ESM-2 checkpoint: 8M vs 35M

`esm2_t12_35M_UR50D` is used. ProteinGym's own supervised baselines use far larger encoders (ESM-1v
650M, MSA Transformer); those are impractical to ship and would make a CPU curation loop
non-interactive. 35M is the largest checkpoint that keeps one usable, and it was compared against
`esm2_t6_8M_UR50D` on all four datasets under a rule fixed **before** measuring: *keep the smaller
checkpoint unless the larger wins the headline on a majority of datasets by a margin not attributable to
noise.*

Validation Spearman, `[8M, 35M]`:

| dataset | `esm2_ridge` | `esm2_mlp` |
|---|---|---|
| `blat_ecolx` | 0.3158 → 0.2824 *(8M better)* | 0.4862 → **0.6331** |
| `pten_human` | 0.1333 → **0.2737** | 0.1866 → **0.3594** |
| `tpmt_human` | 0.2038 → 0.1927 *(8M better)* | 0.2945 → **0.3161** |
| `cp2c9_human` | 0.4187 → **0.4301** | 0.5444 → 0.5314 *(8M better)* |
| **35M wins** | **2/4**, mean +0.027 | **3/4**, mean +0.082 |

**This is not a clean sweep, and the honest reading matters.** For `esm2_ridge` alone the result is
marginal — an 8M ridge is *ahead* on `blat_ecolx` (+0.034) and `tpmt_human` (+0.011). The 35M advantage
is carried by `pten_human`, where it is large for both heads (+0.140 ridge, +0.173 MLP). What decides it
is that the two heads share one checkpoint by design, and for `esm2_mlp` 35M wins decisively. Anyone
whose work centres on `blat_ecolx` alone would reasonably prefer the 8M checkpoint.

Cost: 35M embeds roughly 3× slower on CPU (measured cold: blat 192 s vs 69 s, pten 406 s vs 131 s, cp2c9
425 s vs 132 s). Paid once per dataset — see the cache note below.

## `seq_cnn` does not work on `cp2c9_human`

Read this before curating for `seq_cnn`, because it will otherwise cost you iterations.

Five seeds per dataset, validation Spearman:

| dataset | length | mean | sd | range over 5 seeds |
|---|---:|---:|---:|---|
| `tpmt_human` | 245 | +0.172 | 0.035 | +0.137 … +0.225 |
| `blat_ecolx` | 286 | +0.206 | 0.051 | +0.165 … +0.284 |
| `pten_human` | 403 | +0.140 | 0.024 | +0.106 … +0.171 |
| `cp2c9_human` | 490 | **+0.023** | 0.030 | −0.028 … +0.048 |

**The finding that holds:** on `cp2c9_human` the model is at chance. Its best seed (+0.048) is below the
*worst* seed of every other dataset, and the gap to the next-weakest dataset is more than four pooled
standard deviations. Every other model in the roster scores 0.31–0.53 on that assay, so the data is
learnable and `seq_cnn` specifically is not learning it. A curation cannot fix this — there is no signal
for a curation to improve — and a "gain" measured there is noise of size ±0.03.

**The mechanism, stated as the hypothesis it is.** `seq_cnn` ends in `nn.AdaptiveAvgPool1d(1)`
(`models/cnn.py`), which averages the convolutional features over all L positions. Two variants of one
protein differ at exactly 1 of L residues, so their pooled representations differ by O(1/L). At L = 490
that dilution is roughly twice what it is at L = 245. This is a real property of the architecture,
readable from the code.

**What the measurement does *not* establish.** With four proteins, length is confounded with assay
modality, score distribution, and everything else that differs between them, and the ordering is not
monotone in length: `blat_ecolx` (286) outscores `tpmt_human` (245), and their seed ranges overlap
substantially. Spearman(length, mean score) = −0.80 across four points is not evidence of a
dose-response relationship — four points cannot carry that claim. Treat length as the most plausible
explanation for one dramatic failure, not as a calibrated law.

`seq_cnn` stays in the roster because it is FLIP's published baseline and it works on the other three
assays. Removing it would hide a real property of the from-scratch CNN family; documenting it is more
useful than pretending the roster is uniform.

## Null-curation noise bands — the bar for calling a gain real

**This is the number to beat.** A curation moved the score by 0.03: is that a finding, or is it what you
get by deleting rows at random? Everything below is 2·sd over **8 replicates** on the validation split.
sd over replicates, not max−min: the range of a small sample is itself high-variance and grows with the
number of replicates, so a band built from it would tighten or loosen depending on how many you happened
to run.

Two nulls, because they bound different things.

**`seed_only`** — all training rows kept, only the model seed changes. The pure optimiser-nondeterminism
floor.

| model | `blat_ecolx` | `pten_human` | `tpmt_human` | `cp2c9_human` |
|---|---|---|---|---|
| `mean` *(control)* | n/a | n/a | n/a | n/a |
| `aa_property_ridge` | **±0.0000** | **±0.0000** | **±0.0000** | **±0.0000** |
| `seq_cnn` | ±0.0869 | ±0.0716 | ±0.0593 | ±0.0858 |
| `esm2_ridge` | **±0.0000** | **±0.0000** | **±0.0000** | **±0.0000** |
| `esm2_mlp` | ±0.0260 | ±0.0333 | ±0.0748 | ±0.0333 |

**`random_90`** — 90% of training rows retained, drawn uniformly at random, a different draw each
replicate; seed fixed. This is the comparator for a *selection*: a curator claiming their choice of rows
helped must beat the spread from choosing rows with no thought at all.

**Read the retention.** This band is measured at 90% retention specifically, and it is the only retention
measured. A curation keeping 55% of the rows is being judged against a gentler deletion's noise, and
deleting more has more variance — so the true bar for an aggressive curation is wider than the number
below. Several levers in `agent_docs/curation_actions.md` retain 0.33–0.68, and their verdicts are
therefore conservative in the direction of *over*-crediting them.

| model | `blat_ecolx` | `pten_human` | `tpmt_human` | `cp2c9_human` |
|---|---|---|---|---|
| `mean` *(control)* | n/a | n/a | n/a | n/a |
| `aa_property_ridge` | ±0.0095 | ±0.0040 | ±0.0123 | ±0.0038 |
| `seq_cnn` | ±0.0461 | ±0.0368 | ±0.0636 | ±0.0435 |
| `esm2_ridge` | ±0.0483 | ±0.0221 | ±0.0467 | ±0.0115 |
| `esm2_mlp` | ±0.0107 | ±0.0162 | ±0.0287 | ±0.0244 |

`mean` is `n/a` on every cell because a constant prediction has no rank order, so there is no score to
take a spread over. That is the control behaving correctly.

### Three things this table decides for you

**1. `aa_property_ridge` and `esm2_ridge` are the precise instruments, and it is not close.** Both are
closed-form least squares, so their seed band is **exactly zero** — every bit of variance you measure
comes from the data, which is the only thing a curation benchmark should be measuring. Use one of these
unless you have a specific reason not to.

**2. For `seq_cnn` and `esm2_mlp`, reseeding moves the score MORE than deleting 10% of the data does.**
Compare the two tables: `esm2_mlp`'s seed band exceeds its `random_90` band on all four datasets, and
`seq_cnn`'s on three of four (`tpmt_human` is the exception, 0.0593 against 0.0636). On those models a
curation gain must clear the **seed** band, not the data band — on `tpmt_human` that means beating
±0.0748 for `esm2_mlp`, which is a quarter of the model's whole score. Practically: do not curate for `seq_cnn`, and treat `esm2_mlp` results as provisional until
replicated across seeds.

**3. `aa_property_ridge` resolves smaller effects than the default.** Its `random_90` band is 3–5×
tighter than `esm2_ridge`'s (0.0038–0.0123 against 0.0115–0.0483). `esm2_ridge` is the default because it
is ProteinGym's published supervised baseline, so a number produced here is interpretable against the
literature — not because it is the most sensitive. If you are chasing a small effect, measure it on
`aa_property_ridge` too, and say which model a reported gain came from.

A caution against reading the tight band as "better": a low `random_90` band can mean a model is
*insensitive to which rows it gets*, which would make it a poor curation target rather than a good one.
The band tells you the noise floor; it does not by itself tell you the model responds to a principled
selection. `agent_docs/curation_actions.md` reports, per lever, whether anything actually clears it.

## The embedding cache, and why it is partitioned by device

Embeddings are a pure function of `(checkpoint, sequence)`, so they are cached on disk under
`data/.embedding_cache/`. The cache is keyed **per sequence**, not per call, and that distinction is the
difference between a cache that helps and one that never fires: a curation loop refits on overlapping
subsets, so a cache keyed on the exact sequence list would miss on every iteration. Per-sequence keying
means the first run pays for the dataset once and every curated subset afterwards is a hit.

The store is additionally keyed on **device kind**, written as `…​.cpu.npz` / `…​.cuda.npz`. CPU and GPU do
not produce the same embedding — measured over all 2,914 sequences held in both partitions, every row
differs, by up to 2.9e−06 per component (median row-max 7.2e−07) —
and a shared cache would let a CPU run silently consume embeddings some earlier GPU run happened to
compute first. That is exactly the cross-device contamination the frozen-CPU recipe exists to prevent,
and it would be invisible in the result. The cost is one re-embed when you switch devices; the benefit is
that a CPU number is always a CPU number.

The store is keyed on `(checkpoint, pinned revision, device kind)`. The pinned revision matters because a
bare Hugging Face repo id is a moving reference — a re-upload would otherwise change every embedding
while the cache key, the config hash and the provenance block all stayed identical.

**Two limits of that key, stated rather than papered over.** All CUDA devices share one `.cuda.npz`
partition, so two different cards on one host would pool their embeddings; this is tolerated because a
GPU run is already `benchmark_comparable: false`, and the fix would mean resolving the card before the
cache can be consulted. And the key does not include `embed_batch_size` — it does not need to, because
batch sizes 2 through 32 were measured bit-identical and a batch of exactly 1 is padded to 2 so it
produces the canonical value at any setting.

Every PLM result carries an `embedding` block naming the checkpoint, the pinned and resolved revisions,
the device requested, the device actually used (`null` when everything came from cache and no model was
loaded), the cache partition, and the hit/miss counts — cumulative across the fit and predict calls, not
just the last one.

## Device policy

**CPU is the frozen recipe and that is the number you report.** `--device cuda` is a supported opt-in on
the three neural models and marks the run `benchmark_comparable: false`, because kernel selection varies
by card. Turn the crank on GPU; produce the reported number with a CPU refit.

**TF32 is pinned off.** Every accelerator from Ampere onward (A100 = sm_80, Ada, Hopper, Blackwell)
carries TF32 tensor cores that evaluate float32 matmuls with a 10-bit mantissa instead of 23, and torch
enables TF32 for cuDNN **by default**. Leaving that at the default would let two different GPUs compute
materially different numbers under the same "frozen" recipe with nothing in the result to say so. The
enforced state is recorded as `backend_state` in the result of every model that TRAINS under torch
(`seq_cnn`, `esm2_mlp`); `esm2_ridge` has a scikit-learn head and trains nothing under torch, so its
`backend_state` is `null` and its `embedding` block records the device instead. Every setting is
restored on exit, so importing this package never leaves global torch state changed.

**Weights are initialised on CPU, then moved.** A CPU generator cannot seed a CUDA tensor, so
initialising after `.to(device)` silently draws from a different stream. This order also makes both
devices start from identical parameters, so any CPU/GPU difference can only be kernel arithmetic.

**One fit uses one GPU; there is no data parallelism.** On a multi-GPU host run independent curation
loops, one per card, with `CUDA_VISIBLE_DEVICES`. `CUBLAS_WORKSPACE_CONFIG=:4096:8` must be exported
before the process starts — torch requires it for deterministic cuBLAS.

### Reading a result produced on another machine

Compare the **identity** fields first: `canonical_sha256`, `split_assignment_sha256`, `eval_ids_sha256`,
`config_sha256`, `metrics_version`. Those must match exactly on any host; if they do not, the data, the
split or the frozen recipe has changed and no metric comparison is meaningful. Only then compare metric
floats, and only against the environment recorded in `package_versions` and `platform`. Every neural
result that actually touched an accelerator carries a `device_fingerprint` naming the card, its compute
capability and the torch/CUDA build. For `esm2_ridge` the fingerprint comes from the embedding step, and
is `null` when every sequence was served from cache and no model was loaded — the `embedding` block's
`device_used` and hit/miss counts say which case you are looking at.

## Measured: the torch models are NOT bit-reproducible across processes on multi-threaded CPU

Found by running the same command twice in the sibling non-coding package and confirmed to be a
property of torch on CPU rather than of any one package.

**What it is not.** Not a seeding bug — every stochastic input is explicitly seeded, and
`deterministic_session` pins TF32 off, cuDNN deterministic on, and
`use_deterministic_algorithms(True)`. Within a single process a fit is bit-identical when repeated.

**What it is.** Floating-point addition is not associative, so a reduction split across threads
depends on the order partial sums are combined, and that order is not stable across processes.
Measured on a 24-thread host: **3 processes at the default thread count gave 2 distinct results;
8 at a pinned `torch.set_num_threads(4)` gave 3; 6 at `torch.set_num_threads(1)` gave 1.** Pinning a
fixed thread count is NOT sufficient — only single-threaded execution is bit-reproducible.

**What to do about it.** Compare against the null curation band, which already absorbs it — or, for
an audit that needs bit-exactness rather than comparability:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_baseline.py blat_ecolx --model seq_cnn --split val
```

This is separate from, and additional to, the CPU/GPU divergence documented above (max 2.861e-06
over 2,914 sequences). The ridge and property-feature baselines are unaffected.
