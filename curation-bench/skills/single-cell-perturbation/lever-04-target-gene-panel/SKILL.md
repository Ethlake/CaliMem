# Lever 4 — Target gene-panel curation
## One-line decision
Use this lever when the score is diluted by unreliable/uninformative genes (near-zero counts, mitochondrial/ribosomal stress artifacts) — drop those from the *training signal*. Treat lightly / avoid HVG-only restriction: real perturbation signal lives in many small non-HVG changes (this project saw full-gene cosine-LFC ≈ 0.46 vs HVG-only ≈ 0.11 on srivatsan20), so apply with a **light hand**.

## Lever metadata
- **Group**: A — Target construction
- **Strength**: Core
- **Acts on**: per-gene counts (detection/abundance floor); `var` (mito/ribo gene symbols); real mito fields where present. Curates the **target** panel — distinct from the fixed *input* HVG panel.
- **Evidence quality**: mixed/cautionary (top-k-DE *evaluation* convention well established; HVG restriction NOT shown to improve perturbation *prediction*; panel choice can dominate apparent model quality)

## What the agent does
Chooses *which genes the model is required to predict and scored on*. Options: (a) **restrict the LFC target to responsive genes** — e.g. top-k (commonly top-20) DE genes per perturbation; (b) **restrict to reliably-measured genes** — drop near-zero-count genes, drop mitochondrial/ribosomal genes, drop genes below a detection floor; (c) **re-select HVGs on the curated subset** rather than inheriting the dataset default; (d) decide full-transcriptome vs curated panel for scoring. Double-edged — hold both sides: narrowing sharpens the metric's signal-to-noise, but **genes outside the HVG/DE set can carry real perturbation signal**, so over-aggressive restriction discards true label content. Apply **lightly**: drop unreliable genes; be wary of HVG-only targets.

## The biology, explained
**Differentially expressed (DE) genes** for a perturbation are those whose expression changes most between perturbed and control cells — the perturbation's "fingerprint." **Highly variable genes (HVGs)** vary more across cells than expected from technical noise; standard pipelines pick ~2,000 HVGs as the informative feature set. **Mitochondrial genes** (the share of a cell's RNA from its mitochondria — the power plants) and **ribosomal genes** are frequently high-variance for *technical/stress* reasons (a high mito fraction often flags a dying or membrane-leaky cell), so they are often excluded from the target to avoid scoring on stress artifacts. **GEARS** (Roohani 2024) crystallized the **top-20-DE evaluation** convention: because most genes barely respond to any given perturbation, scoring across all ~5,000 genes lets a model win by predicting "≈ no change everywhere," so the field evaluates on the top-20 most perturbed genes to actually test whether the model captured the *response*.

## Why it improves the training data / prediction
Restricting to responsive/reliably-measured genes raises the **signal-to-noise of label and metric**: it removes genes whose LFC is dominated by sampling noise (low counts) or technical stress (mito/ribo), so loss and score reflect the perturbation, not measurement artifact; the top-20-DE convention specifically prevents the degenerate "predict no change" optimum. **The honest counterweight (faithful):** HVG/DE selection is *itself* estimated from data and biased toward high-abundance, high-variance genes; perturbation responses are partly carried by many small, broadly-distributed changes in non-HVG genes, so a target restricted to HVGs can be *less* informative than the full-gene LFC — exactly what this project observed (**0.46 full vs 0.11 HVG-only**). Re-selecting HVGs *on the curated subset* (not globally) partially mitigates a related leakage/mismatch. **Evidence strength:** Mixed and partly cautionary. The top-k-DE *evaluation* convention is well established and demonstrably affects perturbation-prediction rankings (Roohani 2024). But Ahlmann-Eltze, Huber & Anders 2025 (*Nat Methods*) show that on common gene-panel/DE evaluations, leading deep models do **not** beat simple linear baselines — i.e. the metric and gene-panel choice can dominate apparent model quality, so panel curation is **as much an evaluation-design hazard as an improvement**. Feature-selection best practices (Heumos 2023) support removing unreliable genes for general analysis but **do not** establish that HVG restriction improves perturbation *prediction*; the project's own full-gene-beats-HVG result argues for a *light* hand (drop unreliable genes; be wary of HVG-only targets).

## Use when
- The metric is visibly diluted by near-zero-count or mito/ribo genes (stress/measurement artifact).
- You need to prevent the "predict no change everywhere" degenerate optimum — adopt top-k-DE *for evaluation framing*.
- A `mixscale_score` lets you restrict DE selection to genuinely perturbed cells first (Jiang24).

## Do not use when / cautions
- You are tempted to make the target HVG-only — full-gene beat HVG-only 0.46 vs 0.11 here; don't discard small non-HVG signal.
- The dataset has no mito field (McFaline23) — base the reliability filter on detection/abundance, not mito fraction.
- You would select DE genes using test-split information — selection must be on TRAIN only (leakage hazard).
- You treat a metric improvement from panel narrowing as a model improvement — it can be pure evaluation-design effect.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: carries **real mito** plus `UMI_count`/`coverage` → mito exclusion *and* a detection floor; combos make per-perturbation top-DE selection especially important (combos have distinctive fingerprints).
- **Frangieh21 (Cas9 KO · covariate_transfer)**: carries a **real mitochondrial** field → mito-gene / high-mito-cell exclusion from the target is directly actionable.
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: **no mito field**, so the reliably-measured filter rests on detection/abundance thresholds; its very large grid (529 KO × 5 drugs × 3 doses per line) makes per-condition DE-panel selection the main lever for a tractable, high-SNR target.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: carries **real mitochondrial** fields, so mito exclusion is actionable; `mixscale_score` further restricts to genuinely perturbed cells before DE selection.

## Procedure
1. On the **TRAIN split only**, compute per-gene detection/abundance and drop genes below the detection floor.
2. Drop mitochondrial/ribosomal genes from the target where symbols/fields exist (skip mito for McFaline23 — use abundance only).
3. (Optional) Per perturbation, compute DE on the (Lever 1-baselined, Lever 2-aggregated, Lever 3-transformed) data; form a top-k (e.g. top-20) responsive panel — for evaluation framing and/or target.
4. (Optional) Re-select HVGs **on the curated subset**, never globally, to avoid leakage/mismatch.
5. Keep the touch light: prefer dropping clearly-unreliable genes over aggressive HVG-only narrowing.
6. Always report both full-gene and curated-panel metrics; adopt narrowing only if it survives the full-gene comparison.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit paired with rank ≈ 0.5 = mode collapse).
- Compare full-transcriptome vs curated-panel cosine-LFC side by side (guard against the 0.46→0.11 HVG-only collapse).
- Sanity-check that a trivial "predict no change" baseline scores poorly on the chosen panel (confirms top-k-DE framing works).

## Failure modes
- HVG-only targets discard the many small non-HVG changes that carry real perturbation signal (0.46 → 0.11).
- DE-gene selection leaking test-split information inflates the apparent score.
- A metric gain from panel curation mistaken for a model gain — leading deep models don't beat linear baselines on common panels (Ahlmann-Eltze 2025); panel choice can dominate.
- Over-aggressive mito/ribo/abundance filtering removes genuinely responsive genes alongside artifacts.

## Evidence / sources
- Roohani, Huang & Leskovec 2024, *Nature Biotechnology* 42:927–935, "Predicting transcriptional outcomes of novel multigene perturbations with GEARS" (top-20-DE evaluation). https://doi.org/10.1038/s41587-023-01905-6
- Ahlmann-Eltze, Huber & Anders 2025, *Nature Methods* 22:1657-1661, "Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines" (gene-panel/metric choice dominates apparent model quality). https://doi.org/10.1038/s41592-025-02772-6
- Heumos, Schaar, Lance, et al. 2023, *Nature Reviews Genetics* 24:550–572, "Best practices for single-cell analysis across modalities" (feature selection / HVG chapter; https://www.sc-best-practices.org). https://doi.org/10.1038/s41576-023-00586-w
