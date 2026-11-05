# Single-Cell Perturbation Curation — Lever Index & Knowledge Reference

The **action space and knowledge base** for curating single-cell perturbation-prediction
training data. The model, fitting recipe, held-out test split, and the metric's pseudobulk
aggregation are **frozen**; your only job is to curate a better **training** subset. That
action space is **22 levers**, each a SKILL.md card in this directory (`single-cell-perturbation/`).
This index is the hub: the strength tags, the lever table (with links), how to ground an
iteration, the four datasets, a biology glossary for ML readers, and consolidated sources.

> Ported from the task's `agent_docs/prior_knowledge.md` (deep per-lever reference) and
> `curation_actions.md` (the lever action cards). Read the matching card **in full** before
> adapting a lever — the cards are the procedure, this index is the map.

## How to use these cards

- **Levers are references, not a closed menu.** An iteration can draw on one lever, a
  combination, an adaptation, or an action you derive yourself. Cite it as `lever_ref` in
  `results.tsv` — a card's directory name, a combination, or `novel: <mechanism>`.
- **Read the chosen card in full** before editing `curate.py` — each card carries the
  deep rationale, the per-dataset instantiation, an honest evidence-strength statement, and
  the citations.
- **Invariants:** operate on **TRAIN cells only** (never include `test`); keep
  `layers['counts']`; keep `control` cells. Changing aggregation granularity (lever 2) or
  matched-control covariates (lever 1) is exercised through *which cells/controls you include
  and how you set `X`* — the final per-`(perturbation × covariate)` aggregation is done by
  the frozen harness.

## Strength tags (evidence source, not a usefulness ranking)

The tag says where a lever's prior comes from, not how much it moves *your* score — which
lever matters is dataset- and model-specific, found empirically. Do not rank by tag.

- **Core** — directly defines the supervised target, the metric, or the transfer task
  (Groups A, B). Getting these wrong biases the label and the score in lockstep.
- **Established** — published, benchmarked curation methods that sharpen the perturbation
  signal (Groups C, D).
- **Hygiene** — standard QC the field runs by default, not *specifically* benchmarked for
  perturbation-prediction (Group E). Aggressive QC can delete the perturbed/stressed cells
  whose signal we are learning — but it can also be the winning lever; test it like any other.

## The 22-lever curation action set

| Group | # | Lever | Strength | Card |
|---|---|---|---|---|
| **A — Target construction** *(what the label is)* | 1 | Control selection & matching | Core | [`lever-01-control-selection`](../lever-01-control-selection/SKILL.md) |
| | 2 | Pseudobulk aggregation & granularity | Core | [`lever-02-pseudobulk-aggregation`](../lever-02-pseudobulk-aggregation/SKILL.md) |
| | 3 | Normalization / depth-transform | Core | [`lever-03-normalization`](../lever-03-normalization/SKILL.md) |
| | 4 | Target gene-panel curation | Core | [`lever-04-target-gene-panel`](../lever-04-target-gene-panel/SKILL.md) |
| **B — Covariate-axis composition** *(which conditions to train on)* | 5 | Cell-type / line / donor composition | Core | [`lever-05-celltype-line-composition`](../lever-05-celltype-line-composition/SKILL.md) |
| | 6 | Stimulus / treatment-background selection | Core | [`lever-06-stimulus-background`](../lever-06-stimulus-background/SKILL.md) |
| | 7 | Dose selection *(McFaline23 only)* | Core | [`lever-07-dose-selection`](../lever-07-dose-selection/SKILL.md) |
| | 8 | Batch / replicate handling | Core | [`lever-08-batch-handling`](../lever-08-batch-handling/SKILL.md) |
| **C — Perturbation & guide selection** | 9 | Effect-strength / significance gating | Established | [`lever-09-effect-strength-gating`](../lever-09-effect-strength-gating/SKILL.md) |
| | 10 | Minimum-support thresholds | Established | [`lever-10-minimum-support`](../lever-10-minimum-support/SKILL.md) |
| | 11 | Guide-level efficacy / per-guide aggregation | Established | [`lever-11-guide-efficacy`](../lever-11-guide-efficacy/SKILL.md) |
| | 12 | Perturbation-space coverage | Established | [`lever-12-perturbation-coverage`](../lever-12-perturbation-coverage/SKILL.md) |
| **D — Cell-level cleaning & denoising** | 13 | Guide-assignment QC (MOI-aware) | Established | [`lever-13-guide-assignment-qc`](../lever-13-guide-assignment-qc/SKILL.md) |
| | 14 | Efficacy / escaper removal + on-target check | Established | [`lever-14-escaper-removal`](../lever-14-escaper-removal/SKILL.md) |
| | 15 | Ambient RNA decontamination | Established | [`lever-15-ambient-decontamination`](../lever-15-ambient-decontamination/SKILL.md) |
| | 16 | Sequencing-depth matching / equal subsampling | Established | [`lever-16-depth-matching`](../lever-16-depth-matching/SKILL.md) |
| **E — Hygiene defaults** *(standard QC, not prediction-proven)* | 17 | Cell QC re-thresholding | Hygiene | [`lever-17-cell-qc`](../lever-17-cell-qc/SKILL.md) |
| | 18 | Doublet removal | Hygiene | [`lever-18-doublet-removal`](../lever-18-doublet-removal/SKILL.md) |
| | 19 | Adaptive class / pathway balancing | Hygiene | [`lever-19-class-balancing`](../lever-19-class-balancing/SKILL.md) |
| **F — Reference & estimator** *(the label is a statistic you compute)* | 20 | Shared-reference leverage & precision economics | Core | [`lever-20-shared-reference-leverage`](../lever-20-shared-reference-leverage/SKILL.md) |
| | 21 | Shrinkage & variance moderation of the effect estimate | Established | [`lever-21-effect-shrinkage`](../lever-21-effect-shrinkage/SKILL.md) |
| | 22 | Robust location estimation for the effect | Established | [`lever-22-robust-effect-location`](../lever-22-robust-effect-location/SKILL.md) |

**Group F exists because this task differs from an annotation task in one structural way: the
label is not given, it is estimated.** Every perturbation's target is a contrast between two
aggregates you assembled, so each curation choice acts through an estimator, and the estimator's
bias and variance are as much of the answer as which cells you kept. Three consequences worth
holding: the control aggregate enters *every* target, so its error is common to all of them and
its precision has leverage nothing else has; a per-gene fold change has a variance that explodes
at low counts while a direction metric weights every gene equally; and a perturbed group is a
mixture of responders and non-responders, so its mean estimates no one's biology.

**Levers that want opposite things.** Stacking these without noticing produces a result you
cannot attribute:
- *Cutting controls vs matched controls.* Reference precision saturates quickly, but if controls
  must be matched per covariate cell the floor applies **per stratum** — a global count that looks
  ample can leave one stratum with almost none.
- *Cutting controls vs variance-based gates.* An E-distance or significance gate is computed
  against the control distribution's spread; narrowing the control pool to representative cells
  changes that spread and therefore changes the gate.
- *Robust location vs escaper removal.* These are the estimator side and the selection side of one
  problem. Applied naively together they trim twice; and the standard escaper score is a projection
  onto a direction computed *including* escapers, so a single pass is self-blunting.
- *Trimming vs minimum support.* Every robust estimator discards cells, so it spends the same
  budget that support thresholds are protecting.
- *Shrinkage vs target panel.* Restricting the panel zeroes a gene for every target; moderating it
  leaves targets with real evidence intact. Doing both, each justified by the other's rationale,
  leaves the joint effect unexamined.
- *Aggregation granularity vs support.* Finer covariate granularity means fewer cells per
  aggregate, so it buys specificity with exactly the precision the estimator needs.
- *Gating vs coverage.* Effect-strength and support gates remove targets; the removed ones are
  usually the weak-effect end, which is often the region the held-out targets sit in.

## How to ground an iteration

1. **Diagnose** the dominant failure mode mechanistically from the **whole `results.tsv`
   history** (e.g. "`rank_rmse ≈ 0.5` → mode collapse: too many near-control escaper cells"
   — not "cosine is low").
2. **Choose the action most likely to fix it** — a lever, a combination, or one you derive
   yourself; **read the relevant card(s) in full.** Do not prefer a lever by its strength tag.
3. **Implement** the smallest curation change that tests it; cite what you drew on as
   `lever_ref` (e.g. `lever-14-escaper-removal — keep mixscale_score>0.5 to drop escapers`,
   or `novel: <mechanism>`).
4. **Train + evaluate**; compare `cosine_logfc` **and** `rank_rmse` to the prior best; keep
   or revert. A run of marginal gains → try a genuinely different direction.

**Forbidden** (zero-research, won't generalize): per-perturbation count quotas by name,
magnitude thresholds picked by feel, or any change not traceable to a mechanism + an
observation in the data/eval.

## The four datasets these levers operate on

All four ship raw integer counts in `layers['counts']` (depth-transform/normalization levers
are live), per-cell guide/perturbation labels and QC fields, and a **fixed shipped
train/test split** (you curate only *which training cells to keep and how to process them*).

| Dataset | Cells × genes | Perturbation | Grid / covariate axes | Task | Notable fields |
|---|---|---|---|---|---|
| **Norman19** | 91k × 5,575 | CRISPRa (activation) | K562, 237 single- + 2-gene combinations | combination | `guide_identity`, `UMI_count`, `coverage`, real `percent_mito`, `gemgroup` (batch) |
| **Frangieh21** | 218k × 9,140 | CRISPR-Cas9 KO (Perturb-CITE-seq) | 1 melanoma line × 249 KO × 3 immune conditions | covariate_transfer | `MOI` (31% of cells MOI>1), `sgRNA`, `UMI_count`, real `percent_mito` |
| **McFaline23** | 878k × 15,009 | CRISPRi (knock-down) | 3 glioblastoma lines × 529 KO × 5 drugs × 3 doses | covariate_transfer | `gRNA_id`, `guide_number`, `total_counts`; **no mito field** |
| **Jiang24** | 1.63M × 15,473 | CRISPRi | 6 lines × 219 TF-KO × 5 cytokines | covariate_transfer | `guide`, **`mixscale_score`** (knock-down efficacy), real `percent.mito`, `Batch_info` |

> **Note on pseudobulk (lever 2):** a corpus check of 94 perturbation papers (86 doing
> perturbation prediction) found 55/86 (64%) use pseudobulk as the prediction target,
> evaluation metric, DE unit, and/or training input — so it is a common, tunable
> curation/target choice, not a fixed preprocessing step. (Prevalence reflects convention,
> not proof it helps here — verify empirically like any lever.)

## Biology & biotechnology glossary (for ML readers)

### 1. The measurement: single-cell RNA-seq and its data
- **Gene expression / transcript / mRNA.** A gene, when "expressed," is transcribed into mRNA transcripts; the per-gene transcript count is its expression level (a cell's feature vector ≈ per-gene counts, ~20,000 genes in human).
- **Single-cell RNA-seq (scRNA-seq).** Measures the mRNA of thousands of individual cells in parallel → a cells × genes count matrix; resolves cell-to-cell heterogeneity that bulk RNA-seq averages away.
- **Droplet / 10x.** The dominant platform encapsulates each cell with a barcoded bead in a droplet; all mRNA in that droplet gets the cell's barcode. Most droplets are empty (matters for ambient-RNA estimation).
- **UMI (Unique Molecular Identifier).** A random barcode attached to each mRNA *before* PCR; counting distinct UMIs removes amplification bias, so a UMI count ≈ true molecule count. `layers['counts']` is the raw UMI matrix.
- **Library size / sequencing depth.** A cell's total UMIs across genes ≈ how much mRNA was captured; varies by orders of magnitude across cells and is the dominant technical nuisance normalization must remove.
- **Dropout / sparsity.** scRNA-seq matrices are 90–95% zeros; a zero can be "gene off" or an uncaptured molecule (**dropout** = false zero). Zero-inflation is a defining property to handle.

### 2. Quality-control artifacts
- **Mitochondrial fraction.** Share of a cell's UMIs from mitochondrial genes; high = stressed/dying/ruptured cell (cytoplasmic mRNA leaked, mito mRNA trapped). Cells above ~5–20% are often filtered.
- **Ribosomal fraction.** Share from ribosomal-protein genes; a state/protocol covariate, sometimes regressed out; weaker death marker than mito.
- **Doublet.** A barcode that captured two+ cells → hybrid profile masquerading as a spurious intermediate type. Detected (Scrublet/DoubletFinder) and removed; rate scales with cells loaded.
- **Ambient RNA.** Free-floating mRNA ("the soup") from lysed cells, co-encapsulated and counted in *every* droplet — a sample-wide background contaminating each profile.
- **Decontamination.** Computational removal of ambient RNA, estimating contamination from empty droplets (**SoupX**) or clustering (**DecontX**). Matters because ambient guide/marker transcripts blur perturbation signals.

### 3. Cells, samples, and the perturbation experiment
- **Cell type vs cell line vs donor.** *Type* = functional identity (T cell, neuron). *Line* = immortalized clonal population grown indefinitely (K562, A549) — reproducible but artificial. *Donor* = the individual a sample came from; a batch/biological covariate.
- **CRISPR.** A guide RNA directs a Cas protein to a matched DNA/RNA site where Cas acts — the basis of modern genetic screens.
- **Cas9 knockout.** Cas9 cuts both DNA strands; error-prone repair disrupts the gene → permanent loss of function (**knockout**, gene off). *(Frangieh21.)*
- **CRISPRi (interference / knockdown).** Dead Cas9 (dCas9) + repressor blocks transcription → partial, reversible knockdown. *(McFaline23, Jiang24.)*
- **CRISPRa (activation).** dCas9 + activator at the promoter *increases* expression (overexpression / gain of function). *(Norman19.)*
- **Guide RNA (sgRNA / gRNA).** The ~20 nt RNA specifying the CRISPR target; in pooled screens the guide identity *is* the perturbation label.
- **Multiplicity of infection (MOI).** Average guides delivered per cell. **Low MOI (~0.3–0.6)** → most cells ≤1 guide (clean labels); **high MOI** → multiple guides/cell (combinatorial effects, ambiguous labels).
- **Perturb-seq / CROP-seq.** Pooled CRISPR screen + scRNA-seq readout, guide recorded via an expressed barcode → (perturbation → response) pairs per cell.
- **Guide assignment.** Deciding which guide(s) each cell received from noisy barcode counts; errors directly corrupt perturbation labels.

### 4. Controls, efficacy, and "did the perturbation work?"
- **Non-targeting / negative-control guide.** A guide with no genomic match; the cell undergoes the full CRISPR machinery but no gene is perturbed — the baseline for measuring real effects.
- **Vehicle control.** For drug perturbations: cells treated with solvent only (e.g. DMSO), no active compound.
- **On-target knockdown.** The intended drop in the *targeted* gene's own expression — a direct readout that a CRISPRi/Cas13 perturbation worked.
- **Escaping / escaper cell.** A cell that received a guide but shows little/no phenotype (incomplete editing, repair, resistance). Treating escapers as perturbed dilutes the measured effect → down-weight or remove.
- **Mixscape / Mixscale.** Mixscape models guide-bearing cells as perturbed vs escaping (two-component mixture) and removes escapers; Mixscale models *continuous* per-cell perturbation strength.
- **Perturbation efficacy.** How strongly a perturbation altered cell state (penetrance × magnitude). Weak efficacy → the "perturbed" label carries little signal — a key curation filter.

### 5. Downstream quantities and processing
- **Pseudobulk.** Summing/averaging single-cell counts within a group (one perturbation in one sample) → one bulk-like profile per group; far lower noise, valid sample-level statistics. In this codebase pseudobulk beats cell-level for cosine-logFC.
- **Differential expression / DEG.** Genes whose expression differs significantly between perturbed and control; the DEG set is the canonical description of a perturbation's effect.
- **Log fold-change (logFC).** log2(perturbed / control) per gene; the per-gene logFC vector is the standard prediction target.
- **E-distance.** Energy-statistics distance between perturbed and control *point clouds* (mean + spread). Large/significant → real strong perturbation; small → ineffective or noise. A perturbation-strength QC metric.
- **Highly variable genes (HVG).** The ~1–3k most variable genes (beyond technical noise); standard feature selection — but HVG selection can discard non-HVG genes that carry the perturbation logFC signal.
- **Normalization.** **CP10k** = counts per 10,000 (library-size rescale); **log1p** = log(1+x) variance stabilization; **CP10k→log1p** is the default. **Pearson residuals** (sctransform) = negative-binomial residuals normalizing depth + selecting variable genes in one step.
- **Batch effect.** Systematic technical variation between separately-processed cell groups; must be modeled/integrated and must not be aliased with the perturbation.
- **Cytokine.** A small signaling protein (interferons, interleukins, TNF); common perturbation *stimuli*. *(Jiang24.)*
- **Co-culture.** Growing two populations together (tumor + immune) so their interaction can be perturbed. *(Frangieh21.)*
- **Transcription factor (TF).** A DNA-binding protein switching gene sets on/off; high-value perturbation targets. *(Jiang24 = TF-KO.)*
- **Pathway.** A coordinated gene/protein set carrying out a function; structured priors for perturbation effects.

## Primary knowledge sources (consolidated)

- Luecken & Theis, *Mol. Syst. Biol.* 2019 — best practices. https://doi.org/10.15252/msb.20188746
- Heumos, Schaar, Lance, et al., *Nat. Rev. Genetics* 2023 — Best practices for single-cell analysis (https://www.sc-best-practices.org). https://doi.org/10.1038/s41576-023-00586-w
- Young & Behjati, SoupX, *GigaScience* 2020. https://doi.org/10.1093/gigascience/giaa151
- Dixit et al., Perturb-seq, *Cell* 2016. https://doi.org/10.1016/j.cell.2016.11.038
- Datlinger et al., CROP-seq, *Nat. Methods* 2017. https://doi.org/10.1038/nmeth.4177
- Braunger et al., crispat guide assignment, *Bioinformatics* 2024. https://doi.org/10.1093/bioinformatics/btae535
- Papalexi et al., mixscape, *Nat. Genetics* 2021. https://doi.org/10.1038/s41588-021-00778-2
- Squair et al., false discoveries in single-cell DE, *Nat. Communications* 2021. https://doi.org/10.1038/s41467-021-25960-2
- Crowell et al., muscat (pseudobulk DS), *Nat. Communications* 2020. https://doi.org/10.1038/s41467-020-19894-4
- Love et al., DESeq2, *Genome Biology* 2014. https://doi.org/10.1186/s13059-014-0550-8
- Peidli et al., scPerturb / E-distance, *Nat. Methods* 2024. https://doi.org/10.1038/s41592-023-02144-y
- Hafemeister & Satija, sctransform, *Genome Biology* 2019. https://doi.org/10.1186/s13059-019-1874-1
- Lause, Berens & Kobak, analytic Pearson residuals, *Genome Biology* 2021. https://doi.org/10.1186/s13059-021-02451-7
- Ahlmann-Eltze & Huber, transformation comparison, *Nat. Methods* 2023. https://doi.org/10.1038/s41592-023-01814-1
- Roohani, Huang & Leskovec, GEARS (top-20-DE), *Nat. Biotechnology* 2024. https://doi.org/10.1038/s41587-023-01905-6
- Ahlmann-Eltze, Huber & Anders, deep models vs linear baselines, *Nat. Methods* 2025. https://doi.org/10.1038/s41592-025-02772-6
