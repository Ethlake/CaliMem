# Lever D15 — Ambient RNA & marker bleed-through
## One-line decision
Use this lever when a lineage-restricted marker appears broadly across unrelated training classes within one source — the signature of **ambient RNA** ("soup"): mRNA from lysed cells co-encapsulated into every droplet, so each cell's vector is `true cellular RNA + a sample-wide background`. Because matrices are immutable, act by **excluding the worst-contaminated genes** from the mask or by **removing high-confidence contaminated cells** — never by decontaminating values.

## Lever metadata
- **Group**: D — Cell-level cleaning
- **Strength**: Established
- **Acts on**: train-only expression of lineage-restricted markers across classes within a source; per-source low-count structure; `obs['ncounts']`. **Hybrid realization**: either exclude contaminated **genes** from `var['curation_selected']` (a the gene-mask axis-coupled feature decision) or remove contaminated **cells** (row drop) subject to §B8 — **never** by editing counts in place.
- **Evidence quality**: The phenomenon is thoroughly demonstrated (SoupX/DecontX/CellBender all improve marker specificity), but the intervention available in this package is a weak approximation — the tools estimate the soup from empty droplets or a full clustering that are not shipped, and **no published result** shows ambient decontamination raises annotation macro F1.

## What the agent does
Diagnoses and mitigates the contribution of free-floating background RNA to training cells. Because no decontamination package is available and the raw *unfiltered* droplet matrices (which define the background profile) are not shipped, the realistic actions are: (a) **quantify** bleed-through — for each class-specific marker, measure its expression in cells of *other* classes within the same source, and flag markers whose off-class signal is a substantial fraction of their in-class signal; (b) **exclude the worst-contaminated genes** from the curated feature mask (a the gene-mask axis-coupled decision, logged as such); (c) **exclude cells** whose profile is dominated by off-lineage marker signal — which overlaps with the doublet proxy (§D14) and must not be double-counted. **Because matrices are immutable, do not decontaminate values** — there is no legal way to write corrected counts; the lever acts by excluding genes from the mask or removing cells, never by rewriting expression.

## The biology, explained
RNA from lysed or stressed cells floats free in the input suspension; in droplet capture, every droplet inherits a share of this "soup", so each cell's measured vector is `true cellular RNA + a sample-wide average background`. The characteristic symptom is a highly expressed, class-specific marker appearing at low level in cells of *every* class — the textbook example is pancreatic `INS` (beta-cell insulin, one of the most abundant transcripts in the human body) showing up in ductal, acinar, and stellate cells, and haemoglobin genes appearing in lymphocytes. Contamination is worse when a very abundant secretory transcript is present, which makes pancreatic islet data a canonical worst case.

## Why it improves the training data / prediction
Ambient contamination is, for a classifier, a *shared additive component across all classes* proportional to the sample's composition. It compresses the between-class distances that carry the label signal and it makes the highest-expressing class's markers weakly predictive of every class — so a marker-driven decision rule generalizes to a query with a *different* composition (and therefore a different soup) incorrectly. Removing or down-weighting the affected genes restores the between-class contrast that transfers. **Evidence strength: the phenomenon is thoroughly demonstrated; the intervention available in this package is a weak approximation of the demonstrated one.** SoupX and DecontX both demonstrate improved marker specificity and cleaner cell-type separation after decontamination, and CellBender demonstrates improvements in downstream analysis quality — but all three estimate the background from empty droplets or from a full clustering, and none of that is available here. There is **no published result** showing that ambient decontamination raises annotation macro F1, and the diagnostic-plus-gene-exclusion approximation above is our extrapolation, not a method with evidence behind it. Additionally, ambient contamination is a *droplet* phenomenon; on `pancreas_crosstech`'s plate-based evaluation blocks the mechanism differs (well-level carryover), and on that file's fractional values a count-based contamination fraction is undefined. Use this lever as a diagnostic first; if it drives a gene exclusion, log it as a the gene-mask axis feature decision and ablate it as one factor.

## Use when
- A lineage-restricted marker appears broadly across unrelated training classes within one source — the signature of ambient RNA ("soup").

## Do not use when / cautions
- **Do not decontaminate or impute values in place** — there is no legal way to write corrected counts; act only by excluding genes from the mask or removing cells.
- **Revert if** the diagnosis requires empty-droplet data the package does not ship, or a whole source would disappear, or the "leakage" is compatible with genuine co-expression.
- The standard tools estimate the soup from **empty droplets in the raw, unfiltered droplet matrix**, which this package does not contain; DecontX can work from a filtered matrix but outputs corrected counts, which are illegal here. So the diagnostic-plus-gene-exclusion approximation is an extrapolation, not a method with evidence behind it — and there is **no published result** that ambient decontamination raises annotation macro F1.
- Severity is protocol-dependent: plate-based technologies (SMART-Seq2, Fluidigm C1, CEL-Seq) have no droplet soup, so an ambient story learned on droplet training data may not exist in the evaluation domain.
- `pancreas_crosstech` is the highest-risk file (`INS`, `GCG`, `SST`, `PRSS1`, `REG1A` are among the most abundant transcripts in the tissue) and simultaneously the one where a count-based contamination fraction is undefined.
- When removing cells, do not double-count with the doublet proxy (§D14), and stay within the §B8 floors.


## Applies to (per dataset)
- **`pancreas_crosstech`** — the highest-risk dataset by construction: `INS`, `GCG`, `SST`, `PRSS1`, and `REG1A` are among the most abundant transcripts in the tissue, and the training split is droplet (inDrop). The symptom is measurable on the training rows and is not subtle — `INS` is detected in **83.9%** of `ductal` cells, **84.2%** of `acinar` cells, and **89.7%** of `alpha` cells, at a median 0.02–0.08% of each cell's library against 17.9% in a `beta` cell. That two-to-three-order-of-magnitude ratio is the shape of soup: near-universal presence, negligible amount. Measure per-marker off-class expression within `obs['batch']` before trusting any marker-based lever, and set every marker-presence rule above the off-class median rather than above zero.
- **`pbmc_crossprotocol`** — droplet, integer counts; `LYZ` and the platelet transcripts (`PPBP`, `PF4`, where present) are the usual bleed-through offenders in PBMC data. On `pbmc_crossprotocol` neither platelet transcript is on the axis at all, so the `Megakaryocyte` class must be diagnosed through whatever surrogates survived the intersection — one more reason to run this lever as a diagnostic and log what it could not see.
- **`pbmc_open_set`** — droplet, integer counts; `LYZ` and the platelet transcripts (`PPBP`, `PF4`, where present) are the usual bleed-through offenders in PBMC data.

## Procedure
1. On the **TRAIN split only** and **within each source (`obs['batch']`)**, quantify bleed-through: for each class-specific marker, measure its expression in cells of *other* classes and flag markers whose off-class signal is a substantial fraction of their in-class signal.
2. Choose one realization and ablate it as a single factor: either (a) **exclude the worst-contaminated genes** from `var['curation_selected']` (log as a the gene-mask axis feature decision), or (b) **remove high-confidence contaminated cells** (row drop), subject to the §B8 floors and without double-counting §D14.
3. Never write corrected counts — expression is immutable.
4. Set every downstream marker-presence rule above the measured off-class median, not above zero.
5. Validate before writing (S3); keep only if cross-class marker leakage falls while legitimate marker biology is preserved.

## Validation checks
- **Keep if** cross-class marker leakage falls and legitimate marker biology is preserved.
- **Revert if** the diagnosis requires empty-droplet data the package does not ship, or a whole source would disappear, or the "leakage" is compatible with genuine co-expression.

## Failure modes
- The standard tools estimate the soup from **empty droplets in the raw, unfiltered droplet matrix**, which this package does not contain; DecontX can work from a filtered matrix but outputs corrected counts, which are illegal here. So the diagnostic-plus-gene-exclusion approximation is an extrapolation, not a method with evidence behind it — and there is **no published result** that ambient decontamination raises annotation macro F1.
- Severity is protocol-dependent: plate-based technologies (SMART-Seq2, Fluidigm C1, CEL-Seq) have no droplet soup, so an ambient story learned on droplet training data may not exist in the evaluation domain.
- `pancreas_crosstech` is the highest-risk file (`INS`, `GCG`, `SST`, `PRSS1`, `REG1A` are among the most abundant transcripts in the tissue) and simultaneously the one where a count-based contamination fraction is undefined.

## Evidence / sources
- Young MD & Behjati S 2020, *SoupX removes ambient RNA contamination from droplet-based single-cell RNA sequencing data*, **GigaScience** 9(12):giaa151. https://doi.org/10.1093/gigascience/giaa151
- Yang S, Corbett SE, Koga Y, et al. 2020, *Decontamination of ambient RNA in single-cell RNA-seq with DecontX*, **Genome Biology** 21:57. https://doi.org/10.1186/s13059-020-1950-6
- Fleming SJ, Chaffin MD, Arduini A, et al. 2023, *Unsupervised removal of systematic background noise from droplet-based single-cell experiments using CellBender*, **Nature Methods** 20:1323–1335. https://doi.org/10.1038/s41592-023-01943-7
