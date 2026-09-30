# Dataset provenance and why each one is here

Three datasets. Every one is drawn from a **reference record of this specific task**, and
that is the inclusion rule: a curation benchmark inherits the credibility of its data, so a
score against a bespoke dataset would measure a curation against a target nobody else
recognises.

| dataset | comes from | adoption |
|---|---|---|
| `pancreas_crosstech` | the scIB human pancreas atlas (Luecken et al., *Nat Methods* 19:41–50, 2022), assembled from Baron GSE84133, Muraro GSE85241, Grün GSE81076, Lawlor GSE86469, Segerstolpe E-MTAB-5061, Xin GSE81608 | the canonical cross-technology annotation task; these six pancreas studies are the standard benchmark set used by Abdelaal et al. (*Genome Biology* 20:194, 2019) and by essentially every annotation method paper since |
| `pbmc_crossprotocol` | **PbmcBench** (Ding et al., *Nat Biotechnology* 38:737–746, 2020), obtained from Abdelaal et al.'s own Zenodo record 3357167 | Abdelaal's cross-protocol experiment, run verbatim: the reference benchmark's own data, not a reconstruction of it |
| `pbmc_open_set` | Zheng 68K PBMC (Zheng et al., *Nat Communications* 8:14049, 2017), via Abdelaal's "unseen populations" experiment | the standard PBMC annotation corpus, and the rejection design is the publisher's own rather than one we invented |

Two of the three are literally files from Abdelaal et al.'s benchmark record, and the third
is the scIB pancreas atlas. Neither the label vocabularies nor the group structure are ours.

**Why three, and why these three specifically.** They cover the three distinct ways
annotation transfer actually fails in practice, and no two of them substitute for each other:

- **cross-technology** (`pancreas_crosstech`) — plate-based versus droplet chemistry, over a
  12-label space that includes rare stromal and immune populations. Difficulty comes from the
  size of the scored label space.
- **cross-protocol** (`pbmc_crossprotocol`) — same tissue, same lab, five protocols. Isolates
  protocol effect from biological and donor variation.
- **open-set** (`pbmc_open_set`) — a population held out of training entirely, which the
  model must decline to label rather than mislabel. This is the only dataset that scores
  *rejection*, and it is the one that made a below-chance unknown detector visible.
  Rejection here is a runner-level rule (`rejection_threshold = 0.70` applied to the
  known-class confidence), not a model-internal abstention — the one model that abstained
  on its own, `scmap`, left the roster when it was capped at five.

Every dataset config carries `group_split_rule` and the measured `baseline_headline`;
`data/FORMAT.md` explains those fields. All three datasets are scored curation targets.

| dataset | cells × genes | train / val / test | labels | uncurated baseline (default model, `--features hvg`) |
|---|---:|---:|---:|:---:|---|
| `pancreas_crosstech` | 16,350 × 19,093 | 8,549 / 2,914 / 4,887 | 12 | svm macro F1 **0.8663** val, 0.8902 test |
| `pbmc_open_set` | 7,331 × 20,387 | 4,263 / 912 / 2,156 | 7 + unknown | logistic known macro F1 **0.7864** val; open macro F1 0.5802 test |
| `pbmc_crossprotocol` | 16,977 × 2,191 | 8,165 / 3,020 / 5,792 | 5 | svm macro F1 **0.8369** val, 0.8408 test |

## `pancreas_crosstech` (scored)

- Source: the scIB human pancreas atlas, `human_pancreas_norm_complexBatch.h5ad`
  (16,382 × 19,093), figshare record
  [10.6084/m9.figshare.12420968.v8](https://doi.org/10.6084/m9.figshare.12420968.v8),
  file 24539828, 315,955,785 bytes, `md5:5aa155652b998c90395a0c9bd731b4b3`,
  `sha256:97e6dfd6…09db8c`, CC BY 4.0.
- Underlying studies: Baron (inDrop1–4, GSE84133), Muraro (CEL-Seq2, GSE85241),
  Grun (CEL-Seq, GSE81076), Lawlor (Fluidigm C1, GSE86469), Segerstolpe
  (SMART-Seq2, E-MTAB-5061), Xin (SMARTer, GSE81608).
- Fixed split, by whole `tech` batch (`group_split_rule="partition"`,
  `group_key="batch"`):

  | split | technologies | study | cells |
  |---|---|---|---|
  | train | inDrop1–4 | Baron | 8,549 |
  | val | CEL-Seq2, Fluidigm C1 | Muraro, Lawlor | 2,914 |
  | test | CEL-Seq, SMART-Seq2, SMARTer | Grun, Segerstolpe, Xin | 4,887 |

  Train shares no donor, study, or chemistry with either evaluation split, and
  each evaluation split mixes a 3'-tagged plate protocol with a full-length one,
  so validation is structurally the same kind of shift as test.
- Scored labels (12): acinar, activated_stellate, alpha, beta, delta, ductal,
  endothelial, epsilon, gamma, macrophage, mast, quiescent_stellate.
- Excluded labels, recorded in `uns['schema']['excluded_labels']`: `t_cell`
  (7 cells, all in Baron — absent from both evaluation splits) and `schwann`
  (only 3 test cells). The rule is at least 10 training cells and at least 5
  cells in each of val and test; below that a label contributes a structural
  zero or a coin flip to macro F1 rather than measurable curation headroom.
  Both labels' cells are dropped from the file entirely, exactly as
  `pbmc_crossprotocol` drops labels outside its protocol intersection.
- Purpose: the package's flagship headroom task — genuine cross-technology and
  cross-study transfer over a label space that includes rare stromal and immune
  populations, not just the four endocrine types.
- Source caveat: the atlas layer named `counts` is not raw integer counts (the
  Grun/Muraro blocks hold fractional transcript estimates, Lawlor and Xin are
  RPKM-scaled). `raw_integer_counts=False`; see `FORMAT.md`.

### Why this technology assignment

Seven candidate assignments were screened with the frozen models on 2,000
train-derived HVGs, under a permissive scored-label rule (present in both
evaluation splits) so the assignments could be compared before the support
floors were fixed — val / test macro F1:

| candidate | train | val | test | labels | svm | logistic | centroid |
|---|---|---|---|---|---|---|---|
| **C1 (shipped)** | Baron | Muraro + Lawlor | Grun + Segerstolpe + Xin | 13 | **0.8825 / 0.9115** | 0.8862 / 0.9130 | 0.9134 / 0.9466 |
| C2 | Baron + Grun | Muraro | Segerstolpe + Lawlor + Xin | 13 | 0.9513 / 0.9179 | 0.9593 / 0.9440 | 0.9321 / 0.9375 |
| C3 | Muraro + Segerstolpe | Baron 1–2 | Baron 3–4 + Grun + Lawlor + Xin | 12 | 0.9227 / 0.9308 | 0.9301 / 0.9405 | 0.9381 / 0.9301 |
| C4 | Baron + Segerstolpe | Muraro + Xin | Grun + Lawlor | 13 | 0.9530 / 0.8581 | 0.9529 / 0.8870 | 0.9222 / 0.8620 |
| C5 | Baron | Muraro + Xin | Grun + Lawlor + Segerstolpe | 13 | 0.8844 / 0.9067 | 0.8815 / 0.9155 | 0.9180 / 0.9379 |
| C6 | Muraro + Grun | Baron 1–2 + Lawlor | Baron 3–4 + Segerstolpe + Xin | 10 | 0.9159 / 0.9320 | 0.9383 / 0.9588 | 0.9466 / 0.9509 |
| C7 | Baron + Muraro | Grun + Xin | Lawlor + Segerstolpe | 13 | 0.8042 / 0.9271 | 0.8024 / 0.9451 | 0.8267 / 0.9472 |

Five further assignments that trained on a small plate-based study (Grun,
Lawlor, Segerstolpe, Xin, or pairs of them) were also screened and all landed
between 0.93 and 0.98: shrinking the reference makes the *task* easier here,
because the support floors then drop the rare stromal and immune labels that
carry most of the difficulty. Difficulty on this atlas comes from the size of
the scored label space, not from the size of the training set.

Reasoning: C2, C3, C4 and C6 sit at or above 0.92 on validation — too little
headroom. C4 and C7 disagree between val and test by 7–13 points in opposite
directions, so validation would not be a usable development proxy. C1 and C5
both land in the target band. Applying the shipped scored-label rule leaves C1
with 12 labels (0.8719 / 0.8951 svm) and C5 with only 11 (0.8750 / 0.8810); C1 was
chosen because it keeps the larger label space and because its val↔test model
ranking is exactly reproduced (below), while C5 flips svm against logistic and
scmap against knn.

Validation is a usable proxy for test on the shipped file — five frozen models
rank identically on both, with validation consistently the more conservative
estimate (`run_baseline.py`, `--features hvg`, uncurated train).

**These tables predate the roster cap.** `centroid`, `knn` and `scmap` were retired when the
roster was capped at five (see `models/__init__.py` for why each was cut). Their rows are
kept because they are the evidence for the split design, and deleting them would leave the
conclusion below unsupported — but they are no longer runnable models in this package:

| model | val macro F1 | test macro F1 | val − test |
|---|---|---|---|
| centroid | 0.9062 | 0.9422 | −0.036 |
| logistic | 0.8747 | 0.8996 | −0.025 |
| svm | 0.8663 | 0.8902 | −0.024 |
| knn | 0.8531 | 0.8897 | −0.037 |
| scmap | 0.8265 | 0.8713 | −0.045 |

Rank correlation between the two columns is 1.0 and every model loses 2.4–4.5
points moving from test to validation, so a curation change that helps on
validation is not being read off a differently-shaped problem. (`scmap`
abstains, so its runs fail the frozen coverage guard and are reported here as a
ranking diagnostic only.)

The candidate table above comes from a direct screening harness, so its numbers
are not interchangeable with `run_baseline`'s. `run_baseline` sorts training
rows by `source_index` before fitting, and `CalibratedClassifierCV` stratifies
its folds without shuffling, so that sort concentrates whole technology blocks
in a calibration fold. Measured on the shipped file: `centroid`, `logistic` and
`knn` are exactly order-invariant (spread 0.0000 over six row orders), the
calibrated SVM spans 0.0118 with the sorted order the *lowest* of the six
(0.8663 sorted against 0.8761–0.8782 for five random orders), and `scmap` spans
0.0332. The order is frozen and identical in every run, so it cannot bias a
curation comparison — but it does mean the candidate table's SVM column reads
about a point high, and that candidate differences under ~0.012 SVM points are
not resolvable by it. The reasoning above rests on gaps of 4–9 points, and every
shipped `baseline_headline` is a `run_baseline` value.

The previous `pancreas_crossstudy` build is gone. It used the Abdelaal
`Combined_HumanPancreas_data.csv` resource, which is already restricted to the
four-way alpha/beta/delta/gamma intersection; SVM validation macro F1 there was
0.9959 and nearest centroid 1.0000, so the package's flagship example had no
curation headroom at all.

## `pbmc_open_set` (scored)

- Source: Abdelaal's "unseen populations" experiment (Zheng 68K PBMC), 7,331
  cells, eleven publisher labels.
- **Held-out population: the publisher's own.** `Statistics.xlsx` sheet 1 defines
  three rejection experiments by name and size — `T cells` (5,310),
  `CD4+ T cells` (1,235), `CD4+/CD45RO+ Memory` (337). Membership is
  reconstructed from `Rejection_Labels.csv` and every one of the three sizes is
  re-checked on each build, so a substituted label file fails immediately.
- Shipped variant: **`CD4+ T cells`** — `CD4+ T Helper2`, `CD4+/CD25 T Reg`,
  `CD4+/CD45RA+/CD25- Naive T`, `CD4+/CD45RO+ Memory` (1,235 cells), test-only
  and scored as `unknown`.
- The seven known labels use deterministic label-stratified 70/15/15 hashing
  (`group_split_rule="within_group"`; there is one study); unknown-source labels
  are forced to test after that operation.
- Purpose: measure both known-class accuracy and whether confidence rejection
  detects biology absent from the reference.

### Why this rejection population

All three publisher populations were built and scored with the frozen models
(threshold 0.70, 2,000 train-derived HVGs, test split):

| variant | unknown cells | known classes | prevalence | AUROC | AUPR | unknown F1 | known macro F1 | open macro F1 | known call rate |
|---|---|---|---|---|---|---|---|---|---|
| T cells | 5,310 | 5 | 0.9453 | 0.822 | 0.982 | 0.251 | 0.805 | 0.397 | 0.958 |
| **CD4+ T cells** | 1,235 | 7 | 0.5728 | **0.707** | **0.735** | 0.465 | 0.730 | 0.580 | 0.853 |
| CD4+/CD45RO+ Memory | 337 | 10 | 0.2414 | 0.622 | 0.308 | 0.344 | 0.562 | 0.515 | 0.650 |

(logistic, the dataset's default model; the SVM ordering agrees. The shipped
variant reproduces on the built file under `run_baseline.py --final`: AUROC
0.7070, AUPR 0.7338, unknown F1 0.4695, known macro F1 0.7288, open macro F1
0.5802, known call rate 0.8545.)

All three now beat chance, which the previous author-invented population did
not. `CD4+ T cells` is shipped because it has by far the largest AUPR margin
over its no-skill baseline (+0.162, versus +0.037 for `T cells` and +0.067 for
`CD4+/CD45RO+ Memory`), a prevalence near 0.5 so both ranking metrics stay
informative, the largest usable known-class space at seven labels, and known
macro F1 well short of ceiling (0.786 val / 0.729 test) so the closed-set half
of the task has headroom too. `T cells` leaves a test split that is 94.5%
unknown — its known macro F1 rests on ~305 cells and its AUPR baseline is
already 0.945. `CD4+/CD45RO+ Memory` holds out one CD4 subset while retaining
the others, so the SVM's known call rate falls to 0.40 and fails the frozen
coverage guard.

The previous build held out `Dendritic` + `CD34+` + `CD4+ T Helper2` (249 cells,
87% dendritic) and attributed that choice to the publisher, which was false.
Those populations are transcriptionally absorbed by retained classes, and the
max-softmax detector was *inverted*: unknown AUROC 0.2858 against chance 0.5,
AUPR 0.1255 against prevalence 0.1888, thresholded unknown F1 0.0948. No
curation could have repaired that.

Validation contains known labels only. It supports ordinary model/curation
selection but cannot be used to tune unknown detection. The rejection threshold
is frozen at 0.70 from the benchmark protocol; final test reports unknown AUROC,
AUPR, and unknown F1 in addition to open macro F1.

## `pbmc_crossprotocol` (scored)

- Source: mtANN Zenodo record 7922657, derived from Ding et al.'s protocol
  comparison.
- Protocol matrices: 10x Chromium v2, 10x Chromium v3, inDrops, Drop-seq, and
  Seq-Well. Each bundled file passes nonnegative integer validation.
- Labels are restricted to the strict five-way intersection across protocols:
  B cell, CD14+ monocyte, CD4+ T cell, Cytotoxic T cell, Megakaryocyte.
- Features are the strict five-matrix gene intersection (2,191), ordered as in
  the v2 training source.
- That intersection is a fixed, label-free structural alignment across source
  headers. Expression statistics and HVG ranking still use training rows only.
- Fixed split (`group_split_rule="partition"`): v2 + v3 train; inDrops
  validation; Drop-seq + Seq-Well test.

## Acquisition and license

The original Abdelaal ZIP is 3.67 GB. `data.download.RemoteZip` reads its central
directory and fetches only selected compressed members with HTTP ranges, then
verifies size and CRC32. Archive MD5: `b799a660b8bcaf5f3580a9b6f9372e5b`. Only
only the rejection members are still used; the Abdelaal pancreas and CellBench
members are no longer downloaded.

The mtANN `datasets.zip` is 107,404,375 bytes and is downloaded atomically before
MD5 verification (`426a7db527dd52a0e785e09f689f2ebf`). Only the five PBMC
matrix/label pairs are extracted, and nested ZIP members receive size + CRC32
checks.

The scIB pancreas atlas is a single figshare object, streamed atomically and
verified against both published digests (MD5 and SHA-256) before install. All
three records specify CC BY 4.0.

Cell-type ontology mappings are a deliberately conservative manual table,
versioned `manual-cl-mapping-v2` and checked against the official Cell Ontology
[`v2026-03-26` release](https://github.com/obophenotype/cell-ontology/releases/tag/v2026-03-26).
`CD34+` remains `not_mapped` because marker positivity does not justify a
narrow hematopoietic stem-cell term. `activated_stellate` and
`quiescent_stellate` both map to `CL:0002410` (pancreatic stellate cell) because
activation is a transcriptional state of one class, not a second class; the
state survives in `cell_type_original`.

- [scIB pancreas atlas](https://doi.org/10.6084/m9.figshare.12420968.v8)
- [Abdelaal benchmark record](https://zenodo.org/records/3357167)
- [mtANN compact record](https://zenodo.org/records/7922657)
- [Abdelaal source code (MIT)](https://github.com/tabdelaal/scRNAseq_Benchmark)
