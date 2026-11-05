# Lever 11 — Conservative batch-aware doublet removal  (Established)

## One-line decision
Use when bridge populations coexpress mutually exclusive lineage markers or have high library/gene counts. Fit an unsupervised doublet score **separately by batch/chemistry**, with a fixed seed, and remove only high-confidence, independently-corroborated doublets. No doublet scorer ships in the frozen env, so doublet **scoring is a diagnostic**; the only action is the row drop — never a count threshold, never a value rewrite.

## Lever metadata
- **Group**: C — Cell and sample quality
- **Strength**: Established
- **Acts on**: an unsupervised doublet score fit **separately by batch/chemistry** on **train only** (no score ships; a Scrublet-style score can be computed in-env but only off-model on log-normalized `X`, since `--layer counts` is refused), plus the expected doublet rate, marker coexpression, and enrichment by cell type and source. The only permitted output is a training-cell drop plus the frozen `var['curation_selected']` mask.
- **Evidence quality**: demonstrated general-QC win (Scrublet; scDblFinder ranks at/near the top of independent benchmarks), but **no published evidence it improves an integration score**; lever 1 (provenance) must be satisfied first — the shipped matrices lack empty droplets and authoritative count provenance that simulation-based detectors assume.

## What the agent does
Fits an unsupervised doublet score **within each batch or compatible chemistry group**, with a fixed seed and a declared expected rate, and removes only cells that are *jointly* high-scoring and supported by independent evidence — extreme counts, or co-expression of mutually exclusive lineage markers. Records score distributions and removal counts by type and batch. Because no doublet scorer ships in the frozen environment, the score is a *diagnostic* only: it motivates a training-cell row drop, and the removal is that drop — it is never a rewrite of any value, and it must not be substituted with a bare count threshold.

## The biology, explained
A doublet is one barcode that captured two cells, so its profile is a mixture. For integration specifically this matters more than for most analyses: a mixture profile sits *between* two clusters, which is exactly where a mutual-nearest-neighbour search or a soft-cluster boundary will find it, so doublets can create false anchors across batches or across cell types and licence an overcorrection. But doublet rate and score calibration depend on chemistry, cell loading, population composition and library size, so a detector fit on pooled data learns the dataset's *composition* — including its batch structure — and will preferentially call cells from whichever batch is least like the pool. Transitional, cycling, activated and genuinely rare cells are the classic false positives, and those are the populations this benchmark scores hardest.

## Why it improves the training data / prediction
Removing real doublets removes artificial bridges, which should raise `label_asw` and `clisi` without costing `ilisi`. **Evidence strength:** doublet detection is a demonstrated general-QC win (Scrublet; scDblFinder ranks at or near the top of independent benchmarks), but there is **no published evidence that it improves an integration score**, and lever 1 must be satisfied first — the source matrices here contain no empty droplets and no authoritative count provenance, which is exactly what simulation-based detectors assume. Keep it conservative.

## Use when
- Bridge populations coexpress mutually exclusive lineage markers or have high library/gene counts.
- You can fit a defensible unsupervised doublet score **separately by batch/chemistry** with a fixed seed and a declared expected rate.
- Removal is corroborated by independent evidence (extreme counts or marker coexpression), not by the score alone.

## Do not use when / cautions
- **Revert if** the detector primarily calls large, activated, cycling, or rare cells.
- **Failure mode:** doublet tools learn dataset composition; pooled detection encodes batch and deletes biology. Doublets matter here specifically because they sit *between* clusters, exactly where a corrector looks for the cross-batch correspondences it aligns on.
- No doublet score ships and `--layer counts` is refused, so any computed score runs off-model on log-normalized `X`; report that caveat or skip the lever — do **not** substitute a count threshold.
- Doublet scoring is a diagnostic; the only action is a training-cell row drop, never a value rewrite.

## Applies to (per dataset)
- **All three** — **no doublet score ships** in any dataset (`obs` has no such column), and neither the standalone `scrublet` package nor an R toolchain is in `requirements.txt`. What *is* available is `scanpy.pp.scrublet` (scanpy >= 1.10 is pinned, and the installed build exposes `scanpy.pp.scrublet` and `scanpy.pp.scrublet_simulate_doublets`), so a Scrublet-style score can be computed inside the reference environment — but note it is designed for **UMI counts**, and `--layer counts` is refused here, so you would be running it on log-normalized `X`, which is off-model. If you cannot compute a defensible score, skip the lever rather than approximating it with a count threshold.
- **pancreas** — highest risk of a wrong call: four batches are non-count representations, so the simulate-a-doublet-by-summing-two-profiles construction is not on a valid scale there, and the four endocrine types are transcriptionally close enough that a genuine alpha-beta boundary cell looks like a doublet. `smarter` and `fluidigmc1` are plate-based, where the physical doublet mechanism barely applies at all.
- **lung** — the drop-seq batches are shallow (median `nUMI` ~600), which suppresses doublet scores; the 10x batches are deep. Fitting pooled would call almost exclusively 10x cells. Fit within `protocol` at minimum.
- **immune** — `NKT cells` are, by annotation, an intermediate population between T and NK, and `Megakaryocyte progenitors` co-express platelet and progenitor programs; both are structurally at risk from a marker-coexpression rule. `Villani` is Smart-seq2 (plate-based), where the doublet model does not transfer.

## Procedure
1. On the **train split only**, satisfy lever 1 (provenance) first; if you cannot compute a defensible score, skip the lever — do not substitute a count threshold.
2. Fit an unsupervised doublet score **within each batch or compatible chemistry group**, with a fixed seed and a declared expected rate (in this env, a Scrublet-style score on log-normalized `X`, off-model — report the caveat).
3. Corroborate each candidate with independent evidence: extreme counts, or co-expression of mutually exclusive lineage markers.
4. Remove only cells that are *jointly* high-scoring and corroborated; retain ambiguous rare-state cells (e.g. immune `NKT cells`, `Megakaryocyte progenitors`; pancreas endocrine boundary cells).
5. Record both score and threshold, and removal counts by cell type and batch; confirm support floors and every canonical batch survive.

## Validation checks
- **Keep if** implausible cross-lineage bridges fall without shrinking true transitional or rare populations.
- **Revert if** the detector primarily calls large, activated, cycling, or rare cells.
- Record both score and threshold; report removal enrichment by cell type and batch (a batch- or depth-skewed cut flags pooled/off-model fitting).

## Failure modes
- Doublet tools learn dataset composition; pooled detection encodes batch and deletes biology. Doublets matter here specifically because they sit *between* clusters, exactly where a corrector looks for the cross-batch correspondences it aligns on.

## Evidence / sources
- Wolock, Lopez & Klein, *Cell Systems* 8:281-291, 2019, https://doi.org/10.1016/j.cels.2018.11.005 (Scrublet; simulate-and-score construction, per-sample fitting).
- Germain, Lun, Garcia Meixide, Macnair & Robinson, *F1000Research* 10:979, 2021 (this DOI is version 2, indexed 2022), https://doi.org/10.12688/f1000research.73600.2 (scDblFinder; the standard batch-aware implementation).
- Xi & Li, *Cell Systems* 12:176-194, 2021, https://doi.org/10.1016/j.cels.2020.11.008 (independent benchmark of doublet-detection methods).
