# Lever 13 — Guide-assignment QC (MOI-aware)  (Established)

## One-line decision
Use this lever when the shipped perturbation label is derived from raw per-cell guide-RNA counts and you suspect ambiguous/no-guide cells are polluting single-perturbation labels (especially at higher MOI). Treat lightly / avoid when assignments are already confident and low-MOI single-guide — and **never** apply a generic "drop multi-guide cells" filter to Norman19, whose designed 2-guide combos are the signal.

## Lever metadata
- **Group**: D — Cell-level cleaning & denoising
- **Strength**: Established
- **Acts on**: `obs` guide-identity fields (`guide_identity`, `gRNA_id`/`guide_number`, `guide`, `sgRNA`), `obs.MOI`, `obs.UMI_count`/`coverage`; the per-cell guide-count matrix used to re-derive labels
- **Evidence quality**: DE/QC-best-practice (strongly established as a determinant of screen-analysis quality; effect on perturbation-prediction accuracy is mechanistically direct but not isolated in a published prediction benchmark)

## What the agent does
Re-derives each cell's perturbation label from raw per-cell guide-RNA counts instead of trusting the shipped label. Concrete decisions: (a) **keep only confident single-guide cells** — assign a cell to a guide only when its read count sits confidently above the ambient background "smear"; (b) **drop no-guide cells** (unlabeled / unperturbed-but-unknown) and **ambiguous multi-guide cells** (unintended doublets that pollute a single-perturbation label); (c) **the Norman19 exception** — for designed combinatorial CRISPRa, the deliberately delivered 2-guide cells are the intended signal: **keep them**, label the cell by the pair, and drop only *unintended* ambiguous combinations; (d) **MOI-aware thresholding** — where `obs.MOI` is recorded (Frangieh21), use it to set expected guides-per-cell and tune the assignment threshold; (e) **method choice is itself a lever** — pick an assignment rule (independent-threshold, across-gRNA relative-frequency, or across-cell mixture) by checking assigned-cell count against achieved target-knockdown, not by assuming one rule. Keep cells whose labels survive.

## The biology, explained
A Perturb-seq cell's perturbation label is never measured directly — it is *inferred* from which guide-RNA barcode reads appear in that cell. **MOI** (multiplicity of infection) is the average guides delivered per cell: low MOI (≪1) is designed so most cells get exactly one guide (one clean perturbation), while combinatorial/dual-guide designs deliberately deliver more. Knowing MOI tells you whether a 2-guide cell is an *error* (low-MOI single-guide design) or the *intent* (combinatorial design). In droplet scRNA-seq, free-floating guide molecules contaminate droplets they don't belong to, so nearly every cell shows a low background smear of many guides; assignment must separate the true high-count guide(s) from this ambient noise. A **designed multi-guide cell** (Norman19) intentionally receives guides for gene A *and* gene B to measure their combined, often non-additive, effect — the scientific point of the screen, not contamination. (Upstream caveat: lentiviral template switching / guide-barcode swapping can paste a guide's barcode onto the wrong cell — Hill et al. — but that is fixed at vector-design/alignment time, not on a shipped `.h5ad`; the only on-disk remedy is the on-target check of lever 14.)

## Why it improves the training data / prediction
The perturbation label *is the supervision signal*. A mislabeled or ambiguous cell injects label noise: its expression vector is attributed to the wrong intervention, corrupting that intervention's learned effect and the control distribution. Confident, background-aware assignment directly cleans the label column the model conditions on. Braunger & Velten (crispat) show the choice of assignment method materially changes which cells/perturbations pass (~4×) and the target-gene downregulation achieved — i.e. guide assignment is a consequential, non-trivial QC decision, not a solved preprocessing detail. Crispat found Cell Ranger's default GMM **too lenient on genome-scale screens** (>600,000 cells assigned, mostly multi-guide, with excess false discoveries); conversely a simple max-count rule is *not* generically wrong — in low-MOI/few-guide settings it can match a mixture model. **Evidence strength (faithful):** strongly established as a determinant of screen-analysis quality (DE calls, hit detection); its effect on *perturbation-prediction accuracy* specifically is plausible and mechanistically direct (cleaner labels) but not, to our knowledge, isolated in a published prediction benchmark. The Norman19 keep-the-combos rule is essential and dataset-specific.

## Use when
- The label is re-derivable from raw per-cell guide counts and you suspect ambient-driven mislabeling.
- MOI is high enough that unintended multi-guide cells are plausible.
- `obs.MOI` is recorded (Frangieh21) and can set the expected guides-per-cell threshold.
- Cell Ranger's default GMM is the shipped caller on a large/genome-scale screen (lenient — likely over-assigning).

## Do not use when / cautions
- **Norman19 designed 2-guide combos** — never apply a generic multi-guide drop; that deletes the entire combinatorial signal.
- Assignments are already confident, low-MOI, single-guide, and target-knockdown checks pass — don't re-derive needlessly.
- Picking an assignment method blindly: verify assigned-cell count against achieved knockdown rather than assuming one rule (max-count can equal a mixture model in low-MOI/few-guide settings).
- Expecting this to fix guide-barcode swapping — that is an upstream alignment problem; on-disk, use the lever-14 on-target check instead.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: via `obs.guide_identity` (+ `UMI_count`, `coverage`). **Keep designed 2-guide cells**, labeling by the pair; drop only unintended ambiguous combinations and no-guide cells. Respect `gemgroup` batch.
- **Frangieh21 (Cas9 KO · covariate_transfer · MOI)**: via `obs.sgRNA` plus `obs.MOI` and `obs.UMI_count` — use MOI to set the per-cell guide threshold; at high MOI drop ambiguous multi-guide cells (single-target design, so multi-guide = error).
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: via `obs.gRNA_id` / `guide_number` (single-target CRISPRi) — drop ambiguous and no-guide cells.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: via `obs.guide` (single TF-KO per cell) — drop ambiguous and no-guide cells.

## Procedure
1. On the **TRAIN split only**, read the per-cell guide-count fields and (where present) `obs.MOI`.
2. Choose an assignment rule (independent-threshold / across-gRNA relative-frequency / across-cell mixture); for genome-scale screens, do not trust a default GMM unchecked.
3. Set the background-aware threshold; where `MOI` exists, use it to set expected guides-per-cell.
4. Assign confident single-guide cells; flag no-guide and unintended multi-guide cells for removal.
5. **Norman19 only**: retain designed 2-guide cells, label by the pair; remove only unintended ambiguous combos.
6. Validate: check assigned-cell count *together with* achieved target-knockdown; A/B against the shipped labels and keep the re-derivation only if the validation metric improves.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- Assigned-cell count and target-gene downregulation must be read **together** — a lenient rule inflates cell count while diluting knockdown.
- After re-assignment, Norman19's designed combo perturbations must still be present (combo count unchanged).
- Spot-check that re-labeled single-guide cells show the expected on-target direction (cross-ref lever 14).

## Failure modes
- Applying a generic multi-guide drop to Norman19 — silently deletes the combinatorial signal the dataset exists to measure.
- Trusting a default GMM on a large screen — over-assigns hundreds of thousands of mostly multi-guide cells, inflating false discoveries.
- Over-strict thresholds — discard real single-guide cells, shrinking each perturbation's support.
- Treating guide-barcode swapping as fixable here — it is upstream; only the on-target check removes its on-disk residue.

## Evidence / sources
- Braunger JM & Velten B, "Guide assignment in single-cell CRISPR screens using crispat," *Bioinformatics* 40(9):btae535, 2024. https://doi.org/10.1093/bioinformatics/btae535
- Papalexi E, Mimitou EP, Butler AW, et al., "Characterizing the molecular regulation of inhibitory immune checkpoints with multimodal single-cell screens," *Nature Genetics* 53:322–331, 2021. https://doi.org/10.1038/s41588-021-00778-2
- Hill AJ, McFaline-Figueroa JL, Starita LM, et al., "On the design of CRISPR-based single-cell molecular screens," *Nature Methods* 15:271–274, 2018 (guide-barcode swapping / chimeric reads; MOI and capture-rate trade-offs). https://doi.org/10.1038/nmeth.4604
