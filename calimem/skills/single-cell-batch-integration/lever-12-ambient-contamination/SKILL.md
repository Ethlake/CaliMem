# Lever 12 — Ambient RNA, contamination, and failed-sample handling  (Established)

## One-line decision
Use when ambient markers appear broadly in one source, or a whole sample has poor complexity. The matrices are immutable, so ambient-RNA tools are **diagnostics only** — never decontaminate/impute/rewrite values in place. Remove only high-confidence contaminated cells or a failed-sample subset, and only while every canonical batch and all support floors survive.

## Lever metadata
- **Group**: C — Cell and sample quality
- **Strength**: Established
- **Acts on**: train-only ambient signatures (an abundant marker of one cell type appearing at low level across incompatible types *within one batch*), sample-level QC, and marker leakage. The only permitted output is a training-cell drop plus the frozen `var['curation_selected']` mask — no value is decontaminated in place.
- **Evidence quality**: the tools (SoupX, DecontX, CellBender) are extensively benchmarked for marker specificity and cell-type separation, but **not for integration score**, and here their preconditions largely fail (no empty droplets, no raw unfiltered matrix, `allow_count_models: false`, immutable `X`/`counts`).

## What the agent does
Uses ambient-RNA methods as **diagnostics only** — the matrices are immutable, so nothing can be decontaminated in place — and removes a cell only when contamination is high-confidence and corroborated by train-only metadata or marker inconsistency. A failed sample subset may be removed only if its canonical batch retains valid support; a batch can never disappear. The output is a training-cell row drop (and the frozen gene mask), never a rewrite of `X` or `counts`.

## The biology, explained
Ambient RNA is the "soup" of transcripts released by lysed cells into the suspension before droplet capture. Every droplet inherits a share, so every cell's counts are contaminated with a sample-wide average profile. Because the soup is sample-specific, ambient contamination is a batch effect that lives *inside* the expression values — and it is the mechanism by which, for example, haemoglobin appears in non-erythroid cells or surfactant genes appear in lung immune cells. **SoupX** estimates the contamination fraction from empty droplets and cluster-specific marker behaviour; **DecontX** fits a two-component (native vs contaminating) multinomial mixture per cell; **CellBender** models ambient plus barcode-swapping noise from the raw, unfiltered droplet matrix. All three assume a count representation, and two of the three require the raw unfiltered matrix.

## Why it improves the training data / prediction
Removing a source-specific background should reduce the share of embedding variance attributable to batch — the quantity `pcr_comparison` measures. **Evidence strength:** the tools are extensively benchmarked for marker specificity and cell-type separation, but not for integration score; and here the preconditions largely fail. Over-correction erases true low-level expression and activation programs, so any ambient-motivated removal must be checked against biological and rare-state metrics, not just against reduced batch association.

## Use when
- Ambient markers appear broadly in one source (an abundant marker of one cell type showing up at low level across incompatible types within one batch).
- A whole sample has poor complexity and is a candidate failed-sample subset, provided its canonical batch retains valid support.
- Contamination is high-confidence and corroborated by train-only metadata or marker inconsistency.

## Do not use when / cautions
- **Revert if** the evidence requires unavailable empty droplets, a whole batch would disappear, or marker loss is compatible with genuine biology.
- **Failure mode:** applying an unsupported correction to normalized or count-like data fabricates expression.
- SoupX/CellBender preconditions are absent here (no empty droplets, no raw unfiltered matrix, `allow_count_models: false`, immutable `X`/`counts`); the honest scope is a *diagnostic* plus removal of individually implausible cells.
- Matrices are immutable — do **not** decontaminate/impute/rewrite values in place; use ambient scores strictly as diagnostics that motivate a row drop.

## Applies to (per dataset)
- **All three** — **the preconditions are not met**: no empty droplets are shipped, no raw unfiltered droplet matrix is shipped, `allow_count_models` is `false`, and `X`/`layers['counts']` are immutable. SoupX and CellBender are therefore out of scope entirely. The honest scope of this lever here is: (a) an *ambient signature* diagnostic on train — does an abundant marker of one cell type appear at low level across incompatible types within one batch? — and (b) removal of individually implausible cells.
- **immune** — the clearest signature to look for: haemoglobin (`HBB`, `HBA1`, `HBA2`) leaking into lymphoid and myeloid cells of the bone-marrow batches, where erythroid cells are abundant. **Be careful**: this is also exactly what an early erythroid progenitor looks like, so use lever 15's trajectory context before calling it contamination.
- **lung** — `SFTPC` (surfactant, Type 2 alveolar) is the classic ambient marker in lung 10x libraries; it is a top-variance gene here and is in the HVG panel, so ambient leakage of it directly shapes the geometry.
- **pancreas** — hormone transcripts (`INS`, `GCG`) are so abundant that ambient leakage into acinar and ductal cells is expected; but four batches are plate-based or normalized, where the droplet ambient mechanism does not apply at all, so an ambient rule fit across batches is measuring different things in different batches.

## Procedure
1. On the **train split only**, compute an ambient-signature diagnostic per batch: does an abundant marker of one cell type appear at low level across incompatible types *within one batch*? Consult sample-level QC for failed samples.
2. Do **not** decontaminate values in place — SoupX/CellBender preconditions (empty droplets, raw unfiltered matrix, count models) are absent; use the diagnostic only.
3. For immune haemoglobin leakage, cross-check lever 15's trajectory context before calling an early erythroid progenitor "contamination".
4. Remove only high-confidence contaminated cells or a failed-sample subset, corroborated by train-only metadata or marker inconsistency; never let a canonical batch disappear.
5. Record the removal and confirm every canonical batch and all support floors survive.

## Validation checks
- **Keep if** ambient-driven axes diminish and legitimate marker biology remains.
- **Revert if** the evidence requires unavailable empty droplets, a whole batch would disappear, or marker loss is compatible with genuine biology.
- Check any ambient-motivated removal against biological and rare-state metrics (`clisi`, isolated labels), not just reduced batch association (`pcr_comparison`/`ilisi`).

## Failure modes
- Applying an unsupported correction to normalized or count-like data fabricates expression.

## Evidence / sources
- Young & Behjati, *GigaScience* 9:giaa151, 2020, https://doi.org/10.1093/gigascience/giaa151 (SoupX; empty-droplet estimation of the contamination fraction).
- Yang, Corbett, Koga et al., *Genome Biology* 21:57, 2020, https://doi.org/10.1186/s13059-020-1950-6 (DecontX; cell-matrix-only Bayesian mixture).
- Fleming, Chaffin, Arduini et al., *Nat Methods* 20:1323-1335, 2023, https://doi.org/10.1038/s41592-023-01943-7 (CellBender; requires the raw unfiltered matrix).
