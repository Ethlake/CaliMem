# Lever 10 — Mitochondrial/ribosomal and stress outlier QC  (Established)

## One-line decision
Use when high mitochondrial fraction, ribosomal fraction, or stress signatures form batch-specific *tails*. Remove only extreme **within-group** outliers, distinguishing a tail from a whole-distribution shift; a global cutoff here is a protocol/batch filter. QC here **removes cells only** — never recompute, repair, or rewrite the QC column or expression values in place.

## Lever metadata
- **Group**: C — Cell and sample quality
- **Strength**: Established
- **Acts on**: source-provided full-transcriptome QC columns read on **train only**, within batch and (where support allows) within cell type — lung `percent.mito`; immune `mt_frac` (NaN on all `Villani` cells); pancreas ships none and has zero `MT-` genes. The only permitted output is a training-cell drop plus the frozen `var['curation_selected']` mask; no value is altered.
- **Evidence quality**: well-established general QC mechanism (miQC shows adaptive beats fixed thresholds), but **no evidence it improves an integration score**, and the cost side is measurable here — a modest batch-score gain cannot compensate for lower label or isolated-state conservation.

## What the agent does
Uses source-provided full-transcriptome QC where it exists, computes **within-batch** (and, where support allows, within-type) distributions, and removes only cells in the *tail* of their own group — never a batch whose whole distribution is shifted. Treats missing source QC as missing, never as zero. Never derives a "mitochondrial fraction" from an already-selected gene panel and presents it as full-transcriptome QC. The only permitted action is a training-cell row drop; the QC column and the matrix are immutable and are used strictly as diagnostics that motivate a drop.

## The biology, explained
A high mitochondrial fraction is the canonical marker of a cell whose membrane has been compromised: cytoplasmic mRNA leaks out, the membrane-bound mitochondria stay, so the ratio spikes. But the *baseline* differs by cell type (metabolically active types are genuinely mitochondria-rich), by tissue, by dissociation protocol, and by chemistry. Ribosomal fraction and dissociation-stress programs behave the same way: real technical signal, real biological signal, no universal cutoff. A valid inflammatory, hypoxic or metabolic program may be exactly what distinguishes the biology you are supposed to conserve.

## Why it improves the training data / prediction
If damaged cells form a batch-specific tail, they contribute a low-complexity, high-mito cloud that can be aligned across batches for the wrong reason. Removing the tail can weaken a stress-driven axis. **Evidence strength:** the mechanism is well-established general QC (Luecken & Theis 2019; miQC demonstrates that a *model-based, adaptive* threshold calibrates better than a fixed one), but there is no evidence that it improves an integration score, and the cost side is measurable here. A modest batch-score gain cannot compensate for lower label or isolated-state conservation.

## Use when
- High mitochondrial fraction, ribosomal fraction, or stress signatures form batch-specific *tails* (not a whole-distribution shift).
- A source-provided full-transcriptome QC column exists for the batch in question and can be assessed within batch and cell type.

## Do not use when / cautions
- **Revert if** entire protocols, tissues, or naturally high-mitochondrial types are disproportionately removed.
- **Failure mode:** mitochondrial/stress programs may reflect dissociation, disease, activation, or real metabolism.
- Do not recompute a fraction from a narrow selected panel and present it as full-transcriptome QC; treat missing QC (e.g. immune `mt_frac` on `Villani`) as unknown, never zero.
- QC removes cells only. Never repair, recompute-in-place, or rewrite the QC column or expression; use scores strictly as diagnostics that motivate a row drop.

## Applies to (per dataset)
- **pancreas** — **inapplicable. Do not use this lever on pancreas.** There is no mitochondrial, ribosomal or stress QC column in `obs`, and there are **zero `MT-` genes among the 19,093 genes**, so no fraction can be recomputed either. A naive `startswith("MT")` rule would compute a *metallothionein* fraction and call it mitochondrial (see lever 3).
- **lung** — directly actionable and the one clean case. `obs['percent.mito']` is real (mean 2.3%, median 1.46%, max 19.9%, 24 exact zeros out of 32,472). Medians are 1.1-1.7% in the 10x batches and 3.5-5.6% in the drop-seq batches — so a global 5% cutoff is a protocol filter, not a QC filter. Thirteen `MT-` genes exist, so a recomputed fraction is *possible* as a cross-check, but it would be computed on a 15,148-gene selected panel and is therefore not full-transcriptome QC; prefer the source column.
- **immune** — `obs['mt_frac']` is real for 9 of 10 batches and **NaN for all 1,022 `Villani` cells** (714 train). Batch medians span 2.0% (`Oetjen_P`) to **8.96%** (`10X`), so a global cutoff is a batch filter: measured on training cells, `mt_frac > 0.05` removes **9,334 cells (39.8% of train), of which 7,378 come from the `10X` batch — 98.2% of that batch's 7,511 training cells**. `mt_frac > 0.08` still removes 5,119 of them, 68.2% of the batch. There are zero `MT-` genes in the panel, so the column cannot be recomputed or repaired; a within-batch robust rule is the only defensible form of this lever here.

## Procedure
1. On the **train split only**, use the source-provided QC column where it exists (lung `percent.mito`; immune `mt_frac`; pancreas: none — skip).
2. Compute the distribution **within each batch** and, where support allows, within cell type; distinguish a genuine tail from a shifted whole distribution.
3. Remove only extreme within-group outliers; never a batch whose whole distribution is shifted, and never treat a global cutoff as QC.
4. Treat missing source QC (e.g. immune `mt_frac` on `Villani`) as missing, never zero; do not recompute a fraction from a selected panel.
5. Drop the flagged training cells; record retained counts by batch and cell type and confirm every canonical batch and support floor survives.

## Validation checks
- **Keep if** stress-driven separation falls while stressed-but-valid biological states and rare labels remain.
- **Revert if** entire protocols, tissues, or naturally high-mitochondrial types are disproportionately removed.
- Report the removed fraction per batch and per cell type; a batch- or protocol-skewed cut is the signature of a technology filter.

## Failure modes
- Mitochondrial/stress programs may reflect dissociation, disease, activation, or real metabolism.

## Evidence / sources
- Luecken & Theis, *Mol Syst Biol* 15:e8746, 2019, https://doi.org/10.15252/msb.20188746.
- Hippen, Falco, Weber et al., *PLOS Computational Biology* 17:e1009290, 2021, https://doi.org/10.1371/journal.pcbi.1009290 (miQC: an adaptive, mixture-model mitochondrial threshold, and why a fixed cutoff mis-calibrates across tissues).
- Heumos et al., *Nat Rev Genet* 24:550-572, 2023, https://doi.org/10.1038/s41576-023-00586-w (judge QC covariates jointly; a shifted whole distribution is not an outlier population).
- [scIB reproducibility repository](https://github.com/theislab/scib-reproducibility) (provenance of the retained source QC columns).
