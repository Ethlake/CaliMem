# Lever 17 — Cell QC re-thresholding
## One-line decision
Use this lever as a permissive default when the training cells plausibly contain technical garbage (empty/ruptured droplets, dying cells) that adds non-biological rows to the conditional distribution. Do NOT over-tune; avoid tight mito cutoffs when a perturbation is expected to induce stress/apoptosis (the high-mito cells you would delete are real phenotype), and never touch the gene axis.

## Lever metadata
- **Group**: E — Hygiene defaults
- **Strength**: Hygiene
- **Acts on**: `obs` per-cell covariates derived from `layers['counts']` — library size (`ncounts`), genes detected (`ngenes`), `percent_mito` (NaN for McFaline23); optional batch field for per-batch thresholds
- **Evidence quality**: general-single-cell / not-prediction-proven (well-established general scRNA-seq hygiene, but NOT shown to improve perturbation-prediction metrics; pseudobulk averaging likely dilutes any benefit)

## What the agent does
On the **TRAIN cells only**, drop low-quality cells using three per-cell covariates computed from the raw count matrix:
- **Library size** = total UMIs per cell (sum of `layers['counts']` across genes).
- **Genes detected** = count of genes with ≥1 UMI in that cell.
- **Mitochondrial fraction** = share of a cell's UMIs coming from mitochondrial genes (skip where no mito field exists).

Use an adaptive **MAD** rule, not hard-coded cutoffs: flag at **5 MADs** on log1p-total-counts, log1p-genes-detected, and pct-counts-in-top-20-genes (permissive), and treat mito **more strictly** (~3 MADs *plus* a hard cap, e.g. ~8%) — only where a mito field exists. Judge covariates **jointly, never one in isolation** (a single high-mito or extreme-count value can be real biology). Threshold **per batch** where a batch field is available (`gemgroup`, `Batch_info`). **Cell-axis only**: the best-practices chapter finds gene/feature filtering gives no downstream benefit and the gene panel is frozen, so do not filter genes.

## The biology, explained
- *Library size / genes detected:* a cell with very few UMIs or few detected genes usually reflects a failed capture, a near-empty droplet, or a ruptured cell that leaked its RNA before sequencing — its profile is mostly ambient noise, not a real cell state.
- *Mitochondria* are the energy organelles and carry their own genes. When the membrane is damaged or the cell is dying, cytoplasmic RNA leaks out but the (still membrane-bound) mitochondria are retained, so the mito *fraction* spikes — the canonical dying-cell marker. Crucial nuance for perturbation work: many real perturbations *cause* stress (apoptosis, metabolic shift), which also raises mito fraction, so a strict cutoff can delete genuine biology. (The chapter frames this generally — high mito can also be real respiratory cells; the perturbation-stress framing and the `miQC` attribution are our extrapolation.)
- *MAD* is a robust spread estimate: `MAD = median(|xᵢ − median(x)|)`. Flagging beyond k·MAD adapts the cutoff to each dataset's own distribution rather than imposing a universal number like "mito < 10%".

## Why it improves the training data / prediction
Mechanism: removing empty/dying cells lowers the share of training rows whose expression vector is ambient or degradation noise rather than a real, perturbation-conditioned state, reducing label noise on the conditional distribution the model fits. **Honest evidence:** this is hygiene, not a demonstrated perturbation-prediction gain. It is well-established **general** scRNA-seq QC (Luecken & Theis 2019; Heumos et al. 2023) and `miQC` improves QC *calibration*, but there is **no published evidence that QC re-thresholding raises perturbation-prediction metrics** (e.g. cosine of predicted vs true LFC). Because most pipelines run on **pseudobulk** (per-perturbation averages that already suppress per-cell noise), the marginal benefit is plausibly small. Over-aggressive application — especially tight mito cutoffs — silently deletes the very perturbed/stressed cells whose signal we want to learn; treat aggressive mito thresholds as a *risk*, not a win.

## Use when
- Empty/dying cells are plausibly present (low-depth runs, visible bimodal count/mito distributions).
- A batch field exists so thresholds can adapt per run instead of a single global cut.
- You can audit that strongly-perturbed cells are not disproportionately removed.
- The data has not already been pseudobulked away — per-cell QC is moot once you average per perturbation.

## Do not use when / cautions
- Keep it **permissive** — prefer MAD over fixed cutoffs; 5 MADs on counts/genes is the default, not a tunable to tighten.
- A perturbation is expected to induce stress/apoptosis — a strict mito cap will delete real phenotype; relax or drop the mito arm.
- No mito field exists (McFaline23) — apply only the library-size and genes-detected arms.
- Never filter the gene axis (no demonstrated downstream benefit, panel frozen), and never apply across the train/test boundary.
- Do not chase a "cleaner" UMAP by tightening thresholds — the marginal benefit is small and the downside (deleting real cells) is not.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562 · real mito)**: all three arms available; batch-aware on `gemgroup` (one 10x GEM/emulsion run). CRISPRa effects are strong, so QC mostly removes a small technical tail.
- **Frangieh21 (Cas9 KO · covariate_transfer · real percent_mito)**: all three arms; threshold within/aware of the 3 immune conditions; co-culture/IFNγ cells may legitimately show elevated mito — keep mito permissive.
- **McFaline23 (CRISPRi · covariate_transfer · NO mito field)**: **no mito arm** — apply only library-size and genes-detected (always derivable from `layers['counts']`).
- **Jiang24 (CRISPRi · covariate_transfer · real percent.mito)**: all three arms; batch-aware on `Batch_info`.

## Procedure
1. On the **TRAIN split only**, compute from `layers['counts']`: log1p-total-counts, log1p-genes-detected, pct-counts-in-top-20-genes, and (where available) mito fraction.
2. Within each batch (if a batch field exists), compute median and MAD per covariate.
3. Flag cells beyond **5 MADs** on counts/genes/top-20 (permissive); flag mito beyond ~3 MADs *and* above a hard cap (~8%) only where a mito field exists.
4. Drop a cell only when the joint evidence supports it; never on a single covariate in isolation.
5. Record kept/dropped counts per batch and per perturbation for audit. Do **not** touch the gene axis.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- Confirm the QC did not delete a disproportionate share of strongly-perturbed cells (compare drop-rate of high-effect perturbations vs the global rate).
- Check the mito arm specifically did not preferentially remove a stress-inducing perturbation's cells.

## Failure modes
- Tight mito cutoffs delete genuinely stressed/apoptotic perturbed cells — the phenotype we want to learn vanishes from TRAIN.
- Treating one covariate in isolation flags real biology (high-respiration cells, deeply sequenced cells) as failures.
- Tuning MAD multipliers downward to "clean up" the data over-prunes; permissive defaults are the point.
- Touching the gene axis shrinks the (frozen) panel with no demonstrated benefit.

## Evidence / sources
- Luecken MD & Theis FJ (2019), *Current best practices in single-cell RNA-seq analysis*, Molecular Systems Biology 15(6):e8746. https://doi.org/10.15252/msb.20188746
- Hippen AA, Falco MM, Weber LM, et al. (2021), *miQC: an adaptive probabilistic framework for QC of scRNA-seq data*, PLOS Comp. Biol. 17(8):e1009290. https://doi.org/10.1371/journal.pcbi.1009290 (improves QC calibration, not prediction).
- Heumos L, Schaar AC, Lance C, et al. (2023), *Best practices for single-cell analysis across modalities* (QC chapter), Nature Reviews Genetics 24:550–572. https://doi.org/10.1038/s41576-023-00586-w · https://www.sc-best-practices.org/preprocessing_visualization/quality_control.html
