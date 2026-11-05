# Models — the frozen roster

Five baselines: a control, a confounder probe, a composition baseline, and two deep models. All are
implemented here from published descriptions — no gkmSVM binary, no Enformer, no R, and no GPL code in
the dependency graph. `transformers` is used only to load the frozen DNABERT-6 checkpoint.

| model | kind | mechanism |
|---|---|---|
| `prior` | control | training positive-rate constant; learns nothing |
| `gc_logistic` | **diagnostic** | logistic on the window's GC fraction **alone** (one feature) |
| `kmer_logistic` | composition | logistic on canonical 4-mer frequencies |
| `seq_cnn` | neural | 1D CNN over the one-hot window (DeepSEA/Basset family) |
| `dnabert_logistic` | neural (PLM) | logistic head on frozen DNABERT-6 embeddings — **the default** |

## Measured leaderboard

Validation split, uncurated canonical training data, CPU recipe, seed 0.

**auPRC lift** (auPRC ÷ the cohort's positive rate; **1.0 = random**). Lift is the comparable number
across these datasets because raw auPRC's baseline is the positive rate, which differs 3× between them.

| model | `clinvar_splice` | `eqtl_grasp` | `mpra_hepg2` |
|---|---:|---:|---:|
| `prior` *(control)* | null | null | null |
| `gc_logistic` *(diagnostic)* | **1.31** | 0.97 | 1.29 |
| `kmer_logistic` | 1.22 | 1.26 | **1.67** |
| `seq_cnn` | 0.98 | **1.78** | 1.22 |
| `dnabert_logistic` | 1.09 | 1.39 | 1.39 |

Raw auPRC and auROC, for comparison with the literature:

| model | auPRC clinvar / eqtl / mpra | auROC clinvar / eqtl / mpra |
|---|---|---|
| `gc_logistic` | 0.2650 / 0.0502 / 0.0845 | 0.580 / 0.502 / 0.593 |
| `kmer_logistic` | 0.2451 / 0.0651 / 0.1097 | 0.565 / 0.569 / 0.632 |
| `seq_cnn` | 0.1972 / 0.0919 / 0.0800 | 0.502 / 0.583 / 0.558 |
| `dnabert_logistic` | 0.2199 / 0.0716 / 0.0913 | 0.534 / 0.616 / 0.548 |

auPRC baselines (validation positive rates): `clinvar_splice` 0.2016, `eqtl_grasp` 0.0516,
`mpra_hepg2` 0.0657.

**`seq_cnn` is the one row that will not reproduce exactly.** It is the only stochastically-trained
model here. Three identical invocations of `run_baseline.py eqtl_grasp --model seq_cnn --split val`
— same seed, same data, same flags, same machine — produced:

```
run 1   auPRC 0.08402926   lift 1.6294
run 2   auPRC 0.08402926   lift 1.6294     <- bit-identical to run 1
run 3   auPRC 0.09185609   lift 1.7812
```

The `clinvar_splice` cell behaves the same way: successive regenerations of the committed reference
have produced lift 0.9997 and 0.9786 on identical inputs. Whichever draw is committed is what the
tables on this page report — they are kept consistent with the shipped evidence, not with any
particular run you will get.

Two runs agreed to the last bit and the third landed elsewhere — a spread of **0.152 in lift
(0.0078 auPRC)**. That is the same pattern as the measured table in *Determinism* below: at the
default thread count, 3 processes gave 2 distinct results. Note what that section establishes and
this example illustrates — the outcome is drawn from a small discrete set, and **pinning the thread
count does not fix it**; only genuinely single-threaded execution is bit-reproducible. auPRC
amplifies the effect because it is a rank statistic: a few near-ties resolving differently at the
top of the ranking move it much more than the underlying score change would suggest.

**The committed reference for this cell is one draw** (the 1.7812 outcome). Treat every `seq_cnn`
figure in this package as a sample, not a fixed value. Every other model is deterministic and
reproduces bit-for-bit — confirmed when all 15 reference runs were regenerated and only `seq_cnn`
moved.

### Which of these are actually above random

A random ranker does **not** score lift 1.0 — average precision is biased above the positive rate in
finite samples. Measured over 2,000 random rankings per cohort
([`random_ranker_reference.json`](../benchmark_evidence/random_ranker_reference.json)), the random
lift is 1.013 ± 0.045 on `clinvar_splice`, 1.073 ± 0.137 on `eqtl_grasp` and 1.047 ± 0.098 on
`mpra_hepg2`. Every lift above, expressed in sd from *that* reference:

| model | `clinvar_splice` | `eqtl_grasp` | `mpra_hepg2` |
|---|---|---|---|
| `gc_logistic` | 1.315 · **+6.8 sd** | 0.974 · −0.7 sd *(random)* | 1.286 · **+2.4 sd** |
| `kmer_logistic` | 1.216 · **+4.5 sd** | 1.262 · +1.4 sd *(marginal)* | 1.670 · **+6.3 sd** |
| `seq_cnn` | 0.979 · −0.8 sd *(random)* | 1.781 · **+5.2 sd** | 1.218 · +1.7 sd *(marginal)* |
| `dnabert_logistic` | 1.091 · +1.7 sd *(marginal)* | 1.389 · **+2.3 sd** | 1.390 · **+3.5 sd** |

**Read this before quoting any single lift.** `dnabert_logistic`'s 1.091 on `clinvar_splice` is not
"9% better than random" — it is 1.7 sd from a random ranker on that cohort, which is not a result.
`seq_cnn` is *at* random on `clinvar_splice`, and `gc_logistic` is at random on `eqtl_grasp`.

### Four things this table decides

**1. On `clinvar_splice`, the GC-only diagnostic beats every real model.** `gc_logistic` reaches lift
1.31 against `kmer_logistic` 1.22, `dnabert_logistic` 1.09 and `seq_cnn` 1.00. A model with **one
feature** and no notion of a motif, a position or an allele outperforms a 89M-parameter DNA language
model and a convolutional network. Against the measured random baseline the gap is starker still:
`gc_logistic` is +6.8 sd above random, while `dnabert_logistic` is +1.7 sd (marginal) and `seq_cnn`
is indistinguishable from random ranking.

That is the scorecard's warning made concrete: *"decoys must be matched on MAF, LD, distance-to-TSS,
and GC or the classifier learns confounders."* On this dataset the positives and negatives differ in
base composition, and nothing in the roster extracts more signal than that difference. Treat any
`clinvar_splice` result at or below lift 1.31 as unexplained by biology.

**2. `seq_cnn` is at chance on `clinvar_splice`** (lift 0.98, auROC 0.502) and the **best** model on
`eqtl_grasp` (lift 1.78). A from-scratch CNN with ~11,000 training windows is entirely
dataset-dependent here. Do not curate for `seq_cnn` on `clinvar_splice`; there is no signal for a
curation to improve.

**3. No model wins everywhere, and the ordering completely reverses.** `gc_logistic` is first on
`clinvar_splice` and last on `eqtl_grasp`; `seq_cnn` is last on `clinvar_splice` and first on
`eqtl_grasp`. That is the direct evidence for scoring on three evidence types rather than one, and the
reason a curation gain measured on one model or one dataset is not evidence about another.

**4. Every lift is modest — 0.97 to 1.78.** This is a hard task and the package does not pretend
otherwise. Non-coding variant effect from sequence alone, on labels that are all proxies, with
chromosome-disjoint evaluation, is genuinely unsolved. A benchmark where the baselines already scored
0.9 would have no room to measure a curation.


## The null-curation noise band — measured on `clinvar_splice` only

**The number a curation has to beat.** Eight replicates per cell, band = 2·sd of the resulting auPRC.
Two modes: **seed** varies the model seed on identical rows; **rows** retains a random 90% with the
seed fixed at 0 — the honest comparator for any lever that drops rows.

| model | seed | rows | mean auPRC |
|---|---:|---:|---:|
| `prior` *(control)* | n/a | n/a | n/a — constant score, every rank metric undefined |
| `gc_logistic` *(diagnostic)* | ±0.0000 | ±0.0000 | 0.2650 |
| `kmer_logistic` | ±0.0000 | ±0.0102 | 0.2451 |
| `seq_cnn` | ±0.0198 | ±0.0105 | 0.2087 |

**`dnabert_logistic` and the other two datasets are NOT measured.** The sweep was stopped after
`clinvar_splice` to free compute for the sibling packages, and estimating the missing cells from
fewer replicates would defeat the point of a band. Treat the table above as covering one dataset and
four models, and **do not assume it transfers** — `eqtl_grasp` and `mpra_hepg2` have positive rates of
5.2% and 6.6% against `clinvar_splice`'s 20.2%, so their auPRC is estimated from roughly a quarter as
many positives and their bands should be expected to be *wider*, not comparable.

Two things this partial table already establishes:

**`gc_logistic`'s band is exactly zero in both modes.** With one feature the score is a monotone
function of GC, so every ranking metric depends only on the sign of the fitted coefficient. That is
why it is a fixed property of the evaluation cohort rather than something a curation moves.

**`seq_cnn` has the widest band and the lowest mean.** ±0.0198 seed-only on a mean of 0.2087 — a
model at chance on this dataset (lift 0.98) whose run-to-run spread is 9% of its own score. Nothing
measured on `seq_cnn`/`clinvar_splice` below that band means anything.

## Why these five

Selection rule is **field adoption**, with one addition specific to this task.

| model | reimplements | adoption evidence |
|---|---|---|
| `prior` | class-prior baseline | the floor every real model must beat |
| `gc_logistic` | not a published method | an instrument for the scorecard's stated decoy-matching hazard |
| `kmer_logistic` | k-mer composition + linear classifier — the gkm-SVM family (Ghandi et al., *PLoS Comput Biol* 10:e1003711, 2014) in its simplest form | the standard non-neural comparator for regulatory sequence |
| `seq_cnn` | the convolutional classifier of DeepSEA (Zhou & Troyanskaya, *Nat. Methods* 12:931-934, 2015) and Basset (Kelley et al., *Genome Res.* 26:990-999, 2016) | the architecture that established sequence-based non-coding variant scoring |
| `dnabert_logistic` | frozen DNA LM + linear head — DNABERT (Ji et al., *Bioinformatics* 37:2112-2120, 2021); protocol from BEND (Marin et al., 2023) | BEND's supervised protocol for comparing DNA language models, on a model BEND compares |

## `gc_logistic` is a dataset diagnostic, not a curation target

It exists to answer one question: **how much of this dataset is reachable from base composition
alone?** On `clinvar_splice` the answer is lift 1.31 — more than any real model achieves.

**What it does not do, measured.** It is not a detector for whether a *curation* injected GC signal.
With a single feature the score is a monotone function of GC, so every ranking metric depends only on
the **sign** of the fitted coefficient, not its value. Across five deliberately extreme curations of
`clinvar_splice` — full train, a random half, a 66.7%-positive set, and the low-GC and high-GC halves —
it took exactly **two** distinct auPRC values: 0.265043 whenever the coefficient came out negative, and
0.169756 when the high-GC-only curation flipped it positive. Across the full lever sweep it was
+0.0000 in 23 of 24 cells.

So read it as a fixed property of the evaluation cohort. Its runs are marked
`benchmark_comparable: false` and it is listed in `models.DIAGNOSTIC`.

## Why no Enformer, Borzoi or CADD

All three are named in the task scorecard and none is shipped. The reasons are stated rather than
hidden.

**Enformer and Borzoi are track models.** They predict thousands of epigenomic tracks from sequence,
and variant effect is read out as a ref/alt delta across those tracks. Shipping one would place
multiple gigabytes of frozen predictor *upstream* of the only component a curation can move — the head
fitted on delta scores — so most of the scored path would sit outside the benchmark's control. A
frozen-embedding probe keeps the whole scored path inside the package.

**CADD is trained on a proxy label** (derived vs simulated variants) whose relationship to clinical,
eQTL and reporter labels is precisely the circularity this task exists to expose.

**Nucleotide Transformer was the first choice and was dropped on measurement.** It is named in the
scorecard, but its bundled modelling code fails to import on transformers 5.x
(`ImportError: cannot import name 'find_pruneable_heads_and_indices'`), and its v2 checkpoints use a
**gated FFN** whose intermediate width is twice what the stock ESM implementation builds (4096 against
2048) — so the weights cannot be loaded by the stock code either. Shipping it would require pinning
transformers 4.32 or executing downloaded model code inside this package. DNABERT-6 is a plain BERT
that loads with the stock implementation and is in the same benchmark's roster.

## Parameter provenance

Every value is a library default left untouched or a published architecture's shape. **No
hyperparameter was tuned per dataset**, which is what matters for a frozen recipe.

**`prior`** — no free parameters.

**`gc_logistic`** — `C=1.0`, scikit-learn's default. Tuning a one-feature model would be meaningless.

**`kmer_logistic`** — `k=4`, `C=1.0` (default, untuned). k is chosen on **estimability, not score**:
collapsing reverse complements gives 136 features at k=4 against 2,080 at k=6, and these datasets
supply ~11,000 training rows. k=6 would put the coefficient count at a fifth of the sample size.
Counts are normalised to frequencies within each window so window length cannot leak in.

**`seq_cnn`** — `channels=128`, `kernel_size=11`, `n_blocks=3`, `pool=4`, `epochs=40`,
`batch_size=64`, AdamW at `lr=1e-3`, `weight_decay=1e-4`. DeepSEA and Basset are stacks of wide
convolutions with max-pooling and a linear head; this is that shape at the scale these datasets
support. `kernel_size=11` sits in the 8–19 range those papers use for the first layer, set by
transcription-factor motif width rather than by tuning. The loss is **positive-weighted** by
negatives/positives from the training labels only — without it, on a 7%-positive label the optimiser's
cheapest move is to predict the majority class everywhere, which the scorer would report as a constant.
`GroupNorm(1, C)` rather than BatchNorm, so the result cannot depend on minibatch composition.

**`dnabert_logistic`** — `checkpoint=zhihan1996/DNA_bert_6` pinned at commit
`c56e67ea5827e0ddc67ef059addcf71569b1216e`, `C=1.0` (default), `class_weight="balanced"` for the same
imbalance reason. DNABERT-6 tokenises **overlapping 6-mers**, so the 501 bp window becomes 496 tokens
and fits inside the model's 512-position limit without truncation — that is what fixed the window at
501 bp. The checkpoint is FROZEN and never fine-tuned, so a curation moves the head and nothing else.

## The embedding cache

Embeddings are a pure function of `(checkpoint, revision, sequence, device kind)` and are cached on
disk under `data/.embedding_cache/`, **keyed per sequence**. That distinction is the difference between
a cache that helps and one that never fires: a curation loop refits on overlapping subsets, so a cache
keyed on the exact sequence list would miss on every iteration.

The store is additionally keyed on the pinned **revision** — a bare Hugging Face repo id is a moving
reference, and a re-upload would otherwise change every embedding while the cache key, the config hash
and the provenance block all stayed identical — and on **device kind**, because CPU and GPU do not
produce identical embeddings.

A batch of exactly one is padded to two and the duplicate discarded: batch size can change which
kernel is selected, which would make a cached value depend on how many sequences happened to miss
rather than on the cache key.

Cost, measured on this machine: **126.5 ms/window on CPU, 8.5 ms on GPU** at 501 bp. The first run of
a PLM model on a dataset embeds ~13,000 windows and takes about 30 minutes on CPU; every curated
subset afterwards is a cache hit.

Every PLM result carries an `embedding` block naming the checkpoint, both revisions, the device
requested, the device actually used (`null` when everything came from cache), the cache partition, and
cumulative hit/miss counts.

## Device policy

**CPU is the frozen recipe and that is the number you report.** `--device cuda` is a supported opt-in
on the two neural models and marks the run `benchmark_comparable: false`, because kernel selection
varies by card.

**TF32 is pinned off.** Every accelerator from Ampere onward carries TF32 tensor cores that evaluate
float32 matmuls with a 10-bit mantissa instead of 23, and torch enables TF32 for cuDNN **by default**.
The enforced state is recorded as `backend_state` in the result of every model that TRAINS under torch
(`seq_cnn`). The frozen-embedding models (`dnabert_logistic`) run a torch forward pass to embed and
then fit an sklearn head, so `deterministic_session` does not wrap their fit and their results
carry `backend_state: null` — accurate, rather than a state they did not enforce. Every setting is restored
on exit so importing this package never leaves global torch state changed.

**Weights are initialised on CPU, then moved.** A CPU generator cannot seed a CUDA tensor, so
initialising after `.to(device)` silently draws from a different stream.

### Reading a result produced on another machine

Compare the **identity** fields first: `canonical_sha256`, `split_assignment_sha256`,
`eval_ids_sha256`, `config_sha256`, `metrics_version`, and — for PLM runs —
`embedding.checkpoint_revision_used`. Those must match exactly on any host. Only then compare metric
floats, and only against the environment in `package_versions` and `platform`.

## Measured: the neural models are NOT bit-reproducible across processes on multi-threaded CPU

This is a real property of the package, found by running the same command twice, and it is stated
here rather than left for someone to discover.

**The observation.** Two runs of `run_baseline.py clinvar_splice --model seq_cnn --split val` —
identical command, identical data, frozen seed 0 — produced auPRC **0.19724** and **0.20150**, a
difference of 0.0043.

**What it is not.** Not a seeding bug. Every stochastic input is explicitly seeded: the weights from
`seed + 1`, the minibatch generator from `seed + 2`, and `deterministic_session` pins TF32 off,
cuDNN deterministic on, and `use_deterministic_algorithms(True)`. Within a single process the model
is bit-identical across repeated fits.

**What it is.** Multi-threaded CPU execution. Floating-point addition is not associative, so when a
reduction is split across threads the result depends on the order the partial sums are combined, and
that order is not stable from one process to the next. Measured, on a 24-thread host, fitting the
same model in separate processes:

| configuration | separate processes | distinct results |
|---|---:|---:|
| default (24 threads) | 3 | **2** |
| `torch.set_num_threads(8)` | 8 | **2** |
| `torch.set_num_threads(4)` | 8 | **3** |
| `torch.set_num_threads(1)` | 6 | 1 |
| `OMP_NUM_THREADS=1` | 3 | 1 |

**Pinning a fixed thread count is not sufficient** — those are the rows worth reading twice. Holding
the count at 4 still produced three different results across eight processes, and at 8 it produced
two. The instability is therefore not merely "the effective thread count varies between runs"; it
survives fixing the count. Only genuinely single-threaded execution was bit-reproducible in any
configuration tested.

**What to do about it.** Two options, and the first is usually right:

1. **Compare against the null band, which already absorbs this.** The `seq_cnn` seed-only band on
   `clinvar_splice` is ±0.0198 — more than four times the cross-process spread above. A curation
   effect smaller than the band was never interpretable anyway, and this is one more reason why.
2. **Force bit-exact reproduction with a single thread**, when you need to prove two runs are
   identical rather than merely comparable:

   ```bash
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_baseline.py clinvar_splice --model seq_cnn --split val
   ```

   This costs wall-clock — `seq_cnn` is already the slowest model here — so it is worth it for an
   audit and wasteful for an iteration loop.

**This is not specific to this package.** It applies to every torch model in the sibling packages
too, for the same reason. The tree and linear baselines (`prior`, `gc_logistic`, `kmer_logistic`)
are unaffected and reproduce bit-identically across processes.
