# Lever 3 — Technical-gene exclusion  (Core)

## One-line decision
Use this lever when mitochondrial, ribosomal, hemoglobin, immunoglobulin, ambient, or dissociation programs dominate leading components and track batch more than biology — then exclude a narrow, explicitly enumerated gene set from `var['curation_selected']`.

## Lever metadata
- **Group**: A — Representation and features
- **Strength**: Core
- **Acts on** (feature-mask lever — sets `var['curation_selected']`, drops no rows): gene-loading ranks, association of each gene family with batch/QC covariates, and expression across cell types and batches — all computed on train.
- **Evidence quality**: weak-to-moderate and highly dataset-specific. There is no universal technical-gene list, and scIB does not report technical-gene exclusion as a tested preprocessing axis. Require two pieces of train evidence before removing anything.

## What the agent does
Removes a **narrow, explicitly enumerated** set of genes from `var['curation_selected']` because they encode a technical program (mitochondrial, ribosomal, haemoglobin contamination, dissociation stress) rather than cell identity — and only after showing, on train, both that the family is associated with a technical covariate *within* broad biology and that it actually dominates the leading components. This is a **feature-mask lever: it excludes genes from one boolean mask; it does not drop training cells.** Record the exact symbols, the matching rule, and the per-family counts. **Use these symbol rules; the obvious prefixes are wrong on these panels:**
- mitochondrial: `startswith("MT-")` **with the hyphen**. `startswith("MT")` matches 76 pancreas genes — including the whole metallothionein program `MT1A/MT1B/MT1E/MT1F/MT1G/MT1H/MT1L/MT1M/MT1X/MT2A/MT3`, 8 of them in the HVG panel — and 57 immune genes (`MTOR`, `MTHFR`, `MTF1`, ...), with **zero** actual mitochondrial genes in either.
- ribosomal: `^RP[SL]\d+[A-Z]?$` plus explicit `RPLP0/RPLP1/RPLP2/RPSA` (all four ship in all three datasets). A loose `RPS`/`RPL` prefix matches `RPS6KA1`/`RPS6KC1`, which are kinases — 110 hits on pancreas versus 77 strict.
- hemoglobin: the explicit set `{HBA1, HBA2, HBB, HBD, HBE1, HBG1, HBG2, HBM, HBQ1, HBZ}` (only `HBA1`/`HBA2`/`HBB` of these exist on lung and immune). `startswith("HB")` also matches `HBEGF`, `HBP1`, `HBS1L`, and `HBBP1` on pancreas.
- immunoglobulin: `^IG[HKL][VDJC]` checked by eye — it is strict, matching 24 genes on pancreas, 5 on lung and **0** on immune. `startswith("IG")` matches `IGF1`, `IGFBP*`, `IGSF*`, and `IGHMBP2` (an RNA helicase).
- stress: explicit `HSPA1A/HSPA1B/HSPA6/HSPB1/HSPH1/DNAJB1` + `FOS/JUN/EGR1/ATF3/DUSP1`. `startswith("HSP")` matches `HSPG2` (perlecan, an ECM proteoglycan).

## The biology, explained
Each family is a real technical signal *and* a real biological signal, and which one you are looking at depends on the dataset. Mitochondrial transcripts mark damaged cells but also genuinely mitochondria-rich cell types. Ribosomal content tracks protocol and proliferation but also lymphocyte activation. Haemoglobin in a non-erythroid cell is ambient contamination from lysed red cells — but in an erythroid cell it *is* the cell's identity. Immunoglobulins mark ambient contamination near plasma cells — and mark plasma cells. Heat-shock and immediate-early genes mark dissociation — and mark signalling. The obvious prefix rules are wrong on exactly these panels, so a documented, enumerated symbol rule is mandatory.

## Why it improves the training data / prediction
If a technical family dominates the leading PCs, then the reference PCA basis — and therefore every distance, cluster and neighbour — is partly a coordinate system for tissue handling. Removing it can weaken a batch-associated axis without touching biology. The mechanism is real; the risk is that the same removal deletes a coherent biological program, and the metrics that would catch that (`isolated_label_f1`, `isolated_label_asw`, `clisi`) are exactly the ones that move last. **Evidence strength:** weak-to-moderate and highly dataset-specific. There is no universal technical-gene list, and scIB does not report technical-gene exclusion as a tested preprocessing axis. Require two pieces of train evidence before removing anything, and treat a small `label_asw` gain as insufficient justification for deleting a whole coherent program.

## Use when
- Mitochondrial, ribosomal, hemoglobin, immunoglobulin, ambient, or dissociation programs dominate leading components and track batch more than biology.

## Do not use when / cautions
- This is a feature-mask lever — it excludes genes from `var['curation_selected']`; it never drops training cells.
- **Revert if** a removed family carries expected cell identity, activation, erythroid, or tissue biology.
- "Technical" gene families are biological signals; broad removal erases plasma, erythroid, stressed, or activated populations.
- Do not use the loose prefix rules — `startswith("MT")`, `RPS`/`RPL`, `startswith("HB")`, `startswith("IG")`, `startswith("HSP")` each match non-target genes and can delete real biology from the HVG panel.

## Applies to (per dataset)
All counts below were measured on the shipped `var_names`; "in the panel" means in the canonical 2,000-gene `highly_variable` set.
- **pancreas** — the mitochondrial arm is **inert and dangerous**: there are **zero** `MT-` genes in the 19,093-gene panel, so a correct rule removes nothing and the naive `startswith("MT")` rule removes 8 metallothionein genes from the HVG panel. Ribosomal: the loose `RPS`/`RPL` prefix matches **110** genes, 6 of them in the panel; the strict `^RP[SL]\d+[A-Z]?$` rule matches 77, **none** of which is in the panel — so on the default panel this arm is nearly a no-op done correctly, and a small mistake done loosely. Immunoglobulin: `^IG[HKL]` matches **35** genes, 9 in the panel (a loose `startswith("IG")` would match 73, including `IGF1`, the `IGFBP*` and `IGSF*` families) — and pancreas has no plasma-cell label, so these are plausibly ambient, making this the one dataset where an IG audit is worth doing.
- **lung** — the only dataset with real `MT-` genes (13 of them) — and **none of them is in the canonical HVG panel**, so under `--features default` the mitochondrial arm is again a no-op; it only bites if your own mask reaches outside the default panel. `^IG[HKL]` matches 12 genes here and **11 of them are in the panel** — and the single one that is *not* is `IGHMBP2`, which is not an immunoglobulin at all, so every real immunoglobulin in this dataset is a selected feature carrying genuine B/plasma biology. `SFTPC`/`SFTPA1/2` dominate variance for real alveolar reasons and must not be treated as outliers.
- **immune** — **do not remove haemoglobin here.** `HBA1`, `HBA2` and `HBB` are the only true haemoglobin genes present (a loose `startswith("HB")` also hits `HBEGF`, `HBP1` and `HBS1L`, which are not), all three are in the HVG panel, and they are the defining markers of `Erythrocytes` (1,502 cells) and `Erythroid progenitors` (463) — both isolated labels on `val`. This is the single most destructive move available under this lever. Likewise the "immunoglobulin" filter is pointless: `^IG[HKL]` matches only `IGHMBP2` (a helicase), `IGLL1` and `IGLL5`, and the strict `^IG[HKL][VDJC]` rule matches **nothing at all**. And, as on pancreas, there are zero `MT-` genes.

## Procedure
1. On train, rank gene loadings on the leading components and identify candidate technical families.
2. For each candidate, show both (a) that the family is associated with a technical covariate *within* broad biology and (b) that it actually dominates the leading components.
3. Enumerate the exact symbols using the safe rules above (never the loose prefix); record the matching rule and per-family counts.
4. Exclude only the enumerated set from `var['curation_selected']` and run with `--features curated`.
5. Verify against `isolated_label_f1`, `isolated_label_asw`, `label_asw`, cLISI and rare-label scores before keeping.

## Validation checks
- **Keep if** batch-associated technical axes weaken while label ASW, cLISI, and rare-label scores remain stable.
- **Revert if** a removed family carries expected cell identity, activation, erythroid, or tissue biology.

## Failure modes
- "Technical" gene families are biological signals; broad removal erases plasma, erythroid, stressed, or activated populations.

## Evidence / sources
- [scIB immune preprocessing record](https://raw.githubusercontent.com/theislab/scib-reproducibility/main/notebooks/data_preprocessing/immune_cells/README.md) — names conservation of the erythrocyte-development trajectory as an explicit challenge of this task.
- Luecken & Theis, *Mol Syst Biol* 2019, https://doi.org/10.15252/msb.20188746 (mitochondrial/ribosomal covariates and their biological ambiguity).
- Heumos et al., *Nat Rev Genet* 24:550-572, 2023, https://doi.org/10.1038/s41576-023-00586-w (QC chapter: judge covariates jointly, never a single family in isolation).
- Ilicic et al., *Genome Biology* 17:29, 2016, https://doi.org/10.1186/s13059-016-0888-1 (what actually distinguishes low-quality cells; a single gene family does not).
