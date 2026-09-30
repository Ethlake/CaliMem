# Lever 14 — Perturbation-efficacy / escaper removal + on-target check
## One-line decision
Use this lever when correctly-labeled cells include **escapers** (received the guide, target gene didn't move) that blur the perturbed-vs-control contrast — strongest where a per-cell efficacy score exists (Jiang24's `mixscale_score`). Treat lightly / avoid on CRISPRa (Norman19), where the seed mixscape escaper filter does not transfer and a no-filtering strategy can be preferable; and avoid aggressive filtering that biases the data toward strong-effect cells.

## Lever metadata
- **Group**: D — Cell-level cleaning & denoising
- **Strength**: Established
- **Acts on**: `obs.mixscale_score` (Jiang24, precomputed), guide-identity fields, the count matrix (to compute a mixscape-style call where no score is shipped); on-target readout = target gene's expression vs control
- **Evidence quality**: demonstrated-for-screen-signal (mixscape signal-to-noise gains and Mixscale DE-power gains are published; whether escaper filtering helps a given perturbation-prediction metric should be checked empirically)

## What the agent does
Among cells *correctly labeled* as carrying a perturbation, removes **escapers** and verifies the **on-target effect**. Concrete options: (i) apply a **mixscape**-style classification splitting each perturbation's cells into a "perturbed" (responding) component and a "non-perturbed/escaper" component, keeping only the former; (ii) where a continuous per-cell efficacy score is provided — **Jiang24 ships precomputed `obs.mixscale_score`** — filter or down-weight weak-effect cells (e.g. keep `mixscale_score > τ`); or compute a mixscape/Mixscale-style score from counts where none is shipped. Then **confirm on-target direction**: the targeted gene's measured expression in kept cells must move the right way — **down for CRISPRi / Cas9-KO**, **up for CRISPRa (Norman19)**. The escaper-removal step as specified applies to **CRISPRi/KO**; on CRISPRa it is *not* applied as-is — only the up-regulation on-target check is run. (MUSIC-style efficacy filtering removes ~41% of cells on average — a reminder this can be an aggressive cut.)

## The biology, explained
An **escaper / non-perturbed cell** carries the guide barcode but, due to variable CRISPR efficiency, chromatin state, or guide potency, shows little or no change in the target gene — its profile looks like a control, so labeling it "perturbed" blurs the contrast. **Mixscape** (Papalexi 2021) models each perturbation's cells as a *mixture* of perturbed (KO) and escaper (NP) cells via a per-cell perturbation score, assigns a three-class label — **KO** (perturbed), **NP** (escaper), **NT** (non-targeting reference, anchoring the null) — and discards NP cells to improve signal-to-noise. **Mixscale** (Satija lab, 2024/2025) is the quantitative successor: instead of a binary call it estimates a *continuous* per-cell perturbation strength by projecting each cell onto its perturbation's expression-change vector, capturing graded CRISPRi efficiency (e.g. 1–3 nt mismatch guides titrate strength); Jiang24's `mixscale_score` is this kind of score. **On-target** = the *intended* gene's expression actually moved, distinguishing a real perturbation from off-target/no-effect cells; **CRISPRa activates** the target, so the directionality flips from down to up.

## Why it improves the training data / prediction
A perturbation's training signal is the *difference* between perturbed and control cells. Escapers are control-like cells wearing a perturbed label — they shrink the apparent effect size toward zero and add within-label heterogeneity the model must explain as noise. Removing them sharpens each perturbation's response distribution so the prediction target (e.g. log fold-change vs control) reflects a *true* effect. **Evidence strength (faithful):** mixscape's signal-to-noise improvement is well established for screen *analysis* (Papalexi 2021 recovered regulators otherwise masked by escapers), and Mixscale extends this with demonstrated gains in DE statistical power. Honest caveats: aggressive escaper removal can **bias the data toward strong-effect cells** and *reduce* the realism of "average across all infected cells" predictions; whether filtering helps a given perturbation-prediction metric should be checked empirically; and on **CRISPRa** the seed methods do not transfer (pertpy's own analysis found a *no-filtering* strategy preferable on a CRISPRa dataset, since CRISPRa does not suffer escape via in-frame mutations — empirical support for the carve-out).

## Use when
- A precomputed per-cell efficacy score exists (Jiang24 `mixscale_score`) to filter/down-weight weak-effect cells.
- Escapers visibly attenuate a CRISPRi/KO perturbation's effect (response distribution smeared toward control).
- You can verify the target gene moved the expected direction (down for CRISPRi/KO) in kept cells.
- Mixscape was developed on the screen type at hand (Cas9-KO, e.g. Frangieh21) so escaper classification transfers directly.

## Do not use when / cautions
- **CRISPRa (Norman19)** — do not apply the seed escaper filter; run only the on-target *up*-regulation check (no-filtering can be preferable).
- The filter would discard a large fraction of cells (MUSIC ~41% on average) and bias toward strong-effect cells — confirm the prediction metric actually benefits.
- True Cas9-KO on-target readout (frameshift/NMD-driven mRNA loss) is **less guaranteed** than a CRISPRi knockdown — a weak mRNA drop may not mean an escaper.
- You need "average across all infected cells" realism — aggressive removal trades that away.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: on-target **activation** (*up*-regulation) check only; mixscape escaper-removal as specified does **not** apply (pertpy found no-filtering preferable on CRISPRa).
- **Frangieh21 (Cas9 KO · covariate_transfer · MOI)**: from `obs.sgRNA` + counts — mixscape was developed on Cas9-KO screens, so escaper classification applies directly; on-target readout is frameshift/NMD mRNA loss (less guaranteed than CRISPRi).
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: CRISPRi, no shipped score — compute a mixscape/Mixscale-style efficacy call from counts + on-target *down*-regulation check per KO.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: directly via `obs.mixscale_score` (precomputed) — filter/down-weight low-score cells; on-target *down* check on each TF target. The most directly score-aligned of the four.

## Procedure
1. On the **TRAIN split only**, restrict to correctly-labeled perturbed cells (post-lever-13).
2. If `mixscale_score` is shipped (Jiang24), choose a threshold τ; otherwise compute a mixscape/Mixscale-style score from counts.
3. **CRISPRi/KO**: keep responding cells (`score > τ` / mixscape KO class), drop NP/escaper cells; **CRISPRa (Norman19)**: skip removal.
4. Run the on-target check: target gene expression in kept cells vs control — **down** (CRISPRi/KO) or **up** (CRISPRa).
5. Record the fraction removed (watch for ~40%+ cuts); A/B against no-filtering and keep only if the validation metric improves.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- On-target direction must be correct per dataset: **down for CRISPRi/Cas9-KO, up for CRISPRa (Norman19)** — a wrong-direction "improvement" signals a labeling or polarity bug.
- Track the removed-cell fraction; a large cut (≈41%, MUSIC-scale) is a flag to re-check threshold and strong-effect bias.
- Confirm each retained perturbation still has enough cells to estimate its effect.

## Failure modes
- Applying CRISPRi escaper removal to CRISPRa (Norman19) — removes valid cells and contradicts the no-filtering finding.
- Over-aggressive τ — biases toward strong-effect cells, hurting "average infected cell" realism and discarding usable data.
- Trusting a weak Cas9-KO mRNA drop as proof of editing — frameshift/NMD loss is less guaranteed than CRISPRi knockdown.
- Treating mixscape's analysis-grade signal-to-noise gain as a benchmarked prediction-accuracy gain — it is demonstrated for screen signal, not isolated for prediction.

## Evidence / sources
- Papalexi E, Mimitou EP, Butler AW, et al., "Characterizing the molecular regulation of inhibitory immune checkpoints with multimodal single-cell screens," *Nature Genetics* 53:322–331, 2021 (introduces mixscape). https://doi.org/10.1038/s41588-021-00778-2
- Jiang L, Dalgarno C, Papalexi E, et al. (Satija lab), "Systematic reconstruction of molecular pathway signatures using scalable single-cell perturbation screens" (Mixscale), *Nature Cell Biology* 27:505–517, 2025. https://doi.org/10.1038/s41556-025-01622-z · code: https://github.com/satijalab/Mixscale
- Heumos L, et al. (scverse), "Pertpy: an end-to-end framework for perturbation analysis," 2025 (PMC12904789) — found a no-filtering preprocessing strategy preferable on a CRISPRa screen, supporting the Norman19/CRISPRa carve-out. https://github.com/scverse/pertpy
