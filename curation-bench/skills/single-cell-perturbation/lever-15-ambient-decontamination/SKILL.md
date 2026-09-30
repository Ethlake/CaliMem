# Lever 15 — Ambient RNA decontamination
## One-line decision
Use this lever when the ambient "soup" of cell-free RNA contains the very transcript being knocked down, refilling it in perturbed cells and masking the on-target effect. Treat lightly / avoid when over-correction would strip genuine signal — always run on raw `layers['counts']` and validate the knockdown is *enhanced, not erased*. (Ambient-*guide* cleaning is a label step — it belongs to lever 13, not here.)

## Lever metadata
- **Group**: D — Cell-level cleaning & denoising
- **Strength**: Established
- **Acts on**: the expression matrix `layers['counts']` (raw counts → corrected counts); ideally the raw *unfiltered* droplet matrix where available (empty droplets define the soup)
- **Evidence quality**: general-single-cell / DE/QC-best-practice (DecontX, CellBender, SoupX extensively benchmarked for QC fidelity; knockdown-masking mechanism well documented for pooled screens; not validated in a head-to-head perturbation-prediction benchmark)

## What the agent does
Estimates the per-cell fraction of counts coming from the background soup of cell-free RNA and subtracts it, producing corrected counts. In pooled CRISPR screens this is acute because the ambient pool contains the *very transcript being knocked down*: ambient copies of the target gene leak back into perturbed cells and **mask the knockdown**, making the on-target effect look weaker than it is. Concrete choices: (a) **tool** — **DecontX** (cell-matrix-only; the practical choice when only filtered counts exist), **CellBender** `remove-background`, or **SoupX** (both ideally need the raw unfiltered droplet matrix, since empty droplets define the soup); (b) apply on **raw `layers['counts']`**, not on normalized/log data; (c) **validate** that the target gene's on-target knockdown is *enhanced* after correction, not erased. This lever covers the **expression matrix** only. The same ambient leakage also corrupts *guide* reads (false guide–cell assignments), but correcting that is a *label*-cleaning step handled in **lever 13** by background-aware thresholding (crispat); dedicated ambient-guide models (e.g. **CLEANSER**) exist but rest on their own paper, not on this corpus.

## The biology, explained
**Ambient RNA / "the soup":** RNA released by stressed or lysed (burst) cells floats free in the suspension; during droplet capture every droplet inherits a share, so each cell's measured counts = true cellular RNA + background. Across a pool the soup is a population-average transcriptome contaminating every cell. **Why it specifically masks knockdown:** if you knock down gene X, the soup still contains gene-X transcripts shed by the *non*-X-targeting cells in the same pool; those ambient X-transcripts get added back into your knockdown cells, partially "refilling" the gene you tried to silence and attenuating the very effect the model must learn. The tools: *DecontX* — Bayesian two-component mixture (native vs contaminating multinomial per cell); *CellBender remove-background* — deep generative / maximum-likelihood model of ambient + barcode-swapping noise from the raw unfiltered droplet matrix; *SoupX* — estimates a global contamination fraction from empty droplets and subtracts it; *CLEANSER* — mixture model with gRNA- and cell-specific normalization, outputs P(assignment is native) (an ambient-*guide* tool, cross-ref lever 13).

## Why it improves the training data / prediction
Decontamination restores effect size: it de-attenuates the on-target knockdown and removes spurious cross-population marker expression, so the perturbed-vs-control delta the model regresses on is closer to the true biological effect rather than a soup-diluted version. Ambient-guide correction (lever 13) reduces label noise upstream of everything. **Evidence strength (faithful):** DecontX, CellBender, and SoupX are extensively benchmarked for *general QC* — improved marker-gene specificity, cell-type separation, and (CellBender) downstream analysis quality; the knockdown-masking mechanism is well documented for pooled screens; CLEANSER is benchmarked to improve *guide-assignment accuracy* across CROP-seq and direct-capture formats. The honest gap: these are validated on **measurement/assignment fidelity, not on a head-to-head perturbation-prediction benchmark**, and over-correction can remove genuine signal — which is exactly why you apply on raw `layers['counts']` and validate the knockdown is enhanced, not erased.

## Use when
- The on-target effect looks weaker than expected and ambient refilling of the target transcript is plausible.
- Raw counts are available in `layers['counts']` (DecontX needs only the cell matrix).
- Cross-population marker bleed-through is contaminating perturbed-vs-control contrasts.
- The raw *unfiltered* droplet matrix is available, enabling CellBender/SoupX (empty droplets define the soup).

## Do not use when / cautions
- Only normalized/log data is available — decontamination must run on **raw counts**, not transformed values.
- Over-correction risk: validate the target knockdown is *enhanced, not erased*, before keeping the corrected matrix.
- You actually need ambient-*guide* (label) cleaning — that belongs to **lever 13** (background-aware thresholding / CLEANSER), not here.
- CellBender/SoupX without the raw unfiltered droplet matrix — they need empty droplets; fall back to DecontX (cell-matrix-only).


## Applies to (per dataset)
All four operate on raw counts in `layers['counts']`, so RNA decontamination is applicable to all; ambient-*guide* handling plugs into each guide field via lever 13.
- **Norman19 (CRISPRa · combination · K562)**: applicable on `layers['counts']`; the masking concern is *up*-regulation being **diluted** (not knockdown) — validate the on-target *activation* is enhanced. Guide field: `guide_identity`/`UMI_count` (lever 13).
- **Frangieh21 (Cas9 KO · covariate_transfer · MOI)**: applicable on `layers['counts']`; validate KO target-transcript loss is de-attenuated. Guide field: `sgRNA`/`UMI_count` (lever 13).
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: applicable on `layers['counts']`; validate CRISPRi knockdown is enhanced per KO. Guide field: `gRNA_id` (lever 13).
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: applicable on `layers['counts']`; validate knockdown per TF target. Guide field: `guide` (lever 13).
- **Tool note**: where only filtered counts exist, **DecontX** (cell-matrix-only) is the practical choice; CellBender/SoupX need the raw unfiltered droplet matrix.

## Procedure
1. On the **TRAIN split only**, take raw `layers['counts']` (not normalized/log).
2. Pick a tool: DecontX if only the cell matrix is available; CellBender/SoupX if the raw unfiltered droplet matrix is available.
3. Estimate the per-cell contamination fraction and subtract it, producing corrected counts in a new layer.
4. **Validate**: compare the target gene's on-target effect (down for CRISPRi/KO, up for CRISPRa) before vs after — it must be *enhanced*.
5. If the effect is erased or marker structure collapses, the correction is too aggressive — back off or revert.
6. A/B the corrected vs raw matrix downstream; keep the correction only if the validation metric improves.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- The defining check: the target gene's on-target effect must be **enhanced, not erased** — knockdown deeper (CRISPRi/KO) or activation stronger (CRISPRa, Norman19) after correction.
- Marker-gene specificity / cell-type separation should improve, not degrade, indicating real soup was removed.
- Confirm the correction did not zero out genuinely expressed genes (over-subtraction signature).

## Failure modes
- Running on normalized/log data instead of raw counts — invalid; the soup model assumes count data.
- Over-correction — erases the very knockdown it was meant to reveal, or strips real marker expression.
- Confusing this with ambient-*guide* cleaning — that is a label step in lever 13, not an expression-matrix step.
- Treating QC-grade benchmarks as a prediction-accuracy guarantee — the prediction benefit is plausible but not head-to-head benchmarked.

## Evidence / sources
- Yang S, Corbett SE, Koga Y, et al., "Decontamination of ambient RNA in single-cell RNA-seq with DecontX," *Genome Biology* 21:57, 2020. https://doi.org/10.1186/s13059-020-1950-6
- Fleming SJ, Chaffin MD, Arduini A, et al., "Unsupervised removal of systematic background noise from droplet-based single-cell experiments using CellBender," *Nature Methods* 20:1323–1335, 2023. https://doi.org/10.1038/s41592-023-01943-7
- Young MD & Behjati S, "SoupX removes ambient RNA contamination from droplet-based single-cell RNA sequencing data," *GigaScience* 9(12):giaa151, 2020. https://doi.org/10.1093/gigascience/giaa151
- Liu S, … Gersbach CA (senior author), "Characterization and bioinformatic filtering of ambient gRNAs in single-cell CRISPR screens using CLEANSER," *Cell Genomics* 5(2):100766, 2025. https://doi.org/10.1016/j.xgen.2025.100766
