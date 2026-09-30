# Lever 18 — Doublet removal
## One-line decision
Use this lever as a permissive default when droplet-based capture plausibly produced transcriptomic doublets (blended two-cell profiles) that add fictitious "intermediate" states to TRAIN. Do NOT over-tune; avoid a tight score threshold when rare or strongly-perturbed cells could resemble doublets — and remember the *prediction-relevant* multiplet problem (guide-multiplets) is lever 13, not this one.

## Lever metadata
- **Group**: E — Hygiene defaults
- **Strength**: Hygiene
- **Acts on**: `layers['counts']` (transcriptome → PCA/kNN), per-batch grouping field; output is a per-cell doublet score/flag on the cell axis
- **Evidence quality**: general-single-cell / not-prediction-proven (scDblFinder is a demonstrated general-QC win — top-ranked for doublet detection — but NOT shown to improve perturbation prediction; pseudobulk averaging dilutes a small doublet fraction)

## What the agent does
On the **TRAIN cells only**, identify and drop **doublets** with `scDblFinder`, run **per batch** and applied **conservatively** (a strict score threshold that removes clear doublets only; do not chase borderline cells). Per-batch execution keeps batch-specific composition and doublet rates from distorting the simulated-doublet model. Explicitly note that in Perturb-seq the prediction-relevant multiplet problem is **not** transcriptomic doublets but **guide-multiplets** — cells that received more than one perturbation barcode — which is handled by **lever 13** (guide-multiplet handling), not here.

## The biology, explained
- *Droplet*: the oil-encapsulated reaction vessel meant to capture one cell in droplet-based scRNA-seq (e.g. 10x Genomics).
- *Doublet*: when one droplet accidentally captures *two* cells, their transcriptomes merge under a single cell barcode, producing a blended profile that mimics a spurious "intermediate" or "hybrid" cell state.
- *Detection*: `scDblFinder` simulates artificial doublets (averaging pairs of real cells) and scores each real cell by the **fraction of artificial doublets among its k-nearest neighbours** in principal-component space (the sc-best-practices QC chapter's definition; scDblFinder's internal classifier details are in Germain et al., not this corpus).
- *Why per batch*: doublet rates and cell-type composition vary across runs, so simulating doublets within a batch yields more realistic synthetic examples and avoids cross-run composition leaking into the model.

## Why it improves the training data / prediction
Mechanism: doublet profiles are artifactual states that correspond to no single (cell-type × perturbation) condition; leaving them in injects fictitious phenotypes into the training distribution and can blur class boundaries. **Honest evidence:** doublet removal is a **demonstrated general-QC win** — an independent benchmark ranked `scDblFinder` top for doublet-detection accuracy (Xi & Li 2021; Germain et al. 2021 is the method paper) — but, as with lever 17, there is **no direct evidence it improves perturbation-prediction accuracy**, and pseudobulk averaging again dilutes the impact of a small doublet fraction. The genuinely consequential multiplet issue for *this* task is biological guide-multiplets (lever 13), where the cell's label itself is ambiguous. Transcriptomic doublet removal here is hygiene: keep it **conservative**, because over-aggressive thresholds delete real rare or strongly-perturbed cells that can resemble doublets — the exact signal we want to learn.

## Use when
- Data is droplet-based Perturb-seq (all four datasets are) and a non-trivial doublet fraction is plausible.
- A batch/sample field exists so doublet simulation can run within homogeneous runs.
- You can audit that rare/strongly-perturbed perturbations are not preferentially flagged.
- The pipeline operates per-cell (not already pseudobulked, which dilutes a small doublet fraction).

## Do not use when / cautions
- Keep the threshold **conservative** — remove clear doublets, not borderline cells; this is hygiene, not a tunable accuracy lever.
- Rare or strongly-perturbed cells may resemble blended profiles — verify before deleting them.
- Do **not** use this to handle guide-multiplets (multiple guides per cell) — that is lever 13, which reads `obs` guide fields and concerns label ambiguity, not transcriptome blending.
- Never apply across the train/test boundary.
- Do not stack an aggressive doublet cut on top of aggressive cell-QC (lever 17) — compounding two permissive-by-design filters can over-prune.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562 · real mito)**: run per `gemgroup` (the 10x GEM/emulsion batch unit). Combos are rarer — keep the threshold conservative so combo cells survive.
- **Frangieh21 (Cas9 KO · covariate_transfer · real percent_mito)**: no explicit batch column noted — run per-sample/immune-condition if available, otherwise globally and conservatively.
- **McFaline23 (CRISPRi · covariate_transfer · NO mito field)**: no explicit batch column noted — run per-sample/condition (line × drug × dose) where present, otherwise globally and conservatively. (Mito absence is irrelevant here; scDblFinder uses the transcriptome.)
- **Jiang24 (CRISPRi · covariate_transfer · real percent.mito)**: run per `Batch_info`.

## Procedure
1. On the **TRAIN split only**, group cells by the available batch field (`gemgroup` / `Batch_info`) or by sample/condition where no batch column exists.
2. Within each group, run `scDblFinder` on `layers['counts']` (simulate doublets, score each cell by kNN doublet fraction in PCA space).
3. Apply a **conservative** score threshold; flag only clear doublets.
4. Drop flagged cells; record per-batch and per-perturbation drop counts for audit.
5. Do **not** merge this with guide-multiplet handling (lever 13) — keep the two operations separate.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- Confirm the QC did not delete a disproportionate share of strongly-perturbed cells (compare doublet-flag rate of high-effect perturbations vs the global rate).
- Sanity-check that combo / rare perturbations (e.g. Norman19) are not over-represented among flagged doublets.

## Failure modes
- Aggressive thresholds delete real rare or strongly-perturbed cells that resemble blended profiles.
- Running globally when batch composition differs produces unrealistic synthetic doublets and mis-scores cells.
- Conflating transcriptomic doublets with guide-multiplets (lever 13) double-counts or mishandles label ambiguity.

## Evidence / sources
- Germain P-L, Lun A, Garcia Meixide C, Macnair W, Robinson MD (2021), *Doublet identification in single-cell sequencing data using scDblFinder*, F1000Research 10:979. https://doi.org/10.12688/f1000research.73600.2 (PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC9204188/) — the scDblFinder method paper.
- Xi NM & Li JJ (2021), *Benchmarking computational doublet-detection methods for scRNA-seq data*, Cell Systems 12(2):176–194 — independent benchmark ranking scDblFinder top. https://doi.org/10.1016/j.cels.2020.11.008
- Heumos L, Schaar AC, Lance C, et al. (2023), *Best practices for single-cell analysis across modalities* (QC / doublet-detection chapter), Nature Reviews Genetics 24:550–572. https://doi.org/10.1038/s41576-023-00586-w
