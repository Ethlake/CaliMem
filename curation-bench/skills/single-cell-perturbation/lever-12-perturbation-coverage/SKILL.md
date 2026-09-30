# Lever 12 — Perturbation-space coverage selection
## One-line decision
Use this lever when the training pool must span the region of perturbation space the held-out test generalizes over — above all, for **Norman19 combos, retaining BOTH constituent singles of every held-out 2-gene pair**. Treat lightly / avoid when the split is single-gene with dense, already-uniform gene coverage.

## Lever metadata
- **Group**: C — Perturbation & guide selection
- **Strength**: Established
- **Acts on**: `guide_identity` (Norman19 combos/singles), gene identity, GO/co-expression graph position, batch (`gemgroup`/`Batch_info`), condition axes
- **Evidence quality**: demonstrated-for-perturbation-prediction (GEARS shows performance is governed by the combo_seen regime; the *optimal active-selection policy* is an emerging, unsettled direction)

## What the agent does
Choose *which* perturbations to retain so training spans the test's neighbourhood. Two moves: (a) **spread retained gene KOs across a gene-gene graph** (GO or co-expression) so training isn't clustered in one functional neighbourhood, leaving test genes far from any example; and (b) for **combinations, keep in the training pool BOTH constituent single-gene perturbations of each held-out pair** plus a representative single:combo mix. The train/test split itself is **fixed** in these datasets — this lever selects *what to retain within the training pool*, not how to define the split.

## The biology, explained
Genes fall into pathways/modules, captured by a **gene-gene graph** — the **Gene Ontology (GO)** hierarchy (curated graph linking genes by shared function) or an empirical **co-expression** graph. A model like **GEARS** represents each perturbation by its graph position and predicts an unseen one by interpolating from graph-neighbouring perturbations it *has* seen — which only works if training perturbations are scattered near the test ones. For **combinations** (two genes at once, as in Norman19's 2-gene CRISPRa pairs), the held-out task is split by *how much* of the pair was seen: **combo_seen 2** (both singles seen individually), **combo_seen 1** (one), **combo_seen 0** (neither). Difficulty rises sharply as fewer constituents are seen, because the model has less to compose from.

## Why it improves the training data / prediction
Generalization here is fundamentally *extrapolation in perturbation space*: error grows with graph distance from test perturbations to the nearest training ones. Curating for coverage (a) shrinks that worst-case distance and (b) makes the split *honest* — guaranteeing both singles of a held-out combo are present defines exactly the "combo_seen 2" regime where composition is even feasible, while controlling the single:combo ratio stops the model from either never seeing interactions or drowning the singles. **Honest evidence strength:** GEARS *demonstrates* that performance is governed by the combo_seen regime and that GO/co-expression structure carries predictive signal for unseen perturbations — so coverage-aware retention is directly prediction-relevant. The finer "actively select perturbations to maximize graph coverage" formulation is an active, evolving direction (recent graph-coverage / active-selection work) rather than a settled best practice — treat the *optimal* policy as open while the *principle* (cover the test's neighbourhood; guarantee constituents) is established.

## Use when
- The dataset has combinations (Norman19) — this is the central, highest-leverage case.
- Test genes/conditions must be reached by graph interpolation from training (single-gene transfer too).
- You are deciding what to prune under levers 9–11 and must avoid eroding test-neighbourhood coverage.

## Do not use when / cautions
- You are tempted to redefine the split — it is fixed; combo_seen is a property of that fixed split, not something this lever sets.
- Coverage would be confounded with batch — respect `gemgroup`/`Batch_info` so retained coverage isn't a batch artifact.
- The "optimal" active-selection reference is treated as settled — it is emerging; verify any specific citation before relying on it.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: **central.** Single + 2-gene CRISPRa combos via `guide_identity`. Retain **both constituent singles for each held-out pair** and a representative single:combo mix in the pool (combo_seen is a property of the fixed split, not redefined here). Respect `gemgroup` so coverage isn't confounded with batch.
- **Frangieh21 (Cas9 KO · covariate_transfer)**: single-gene only — coverage applies to the gene axis and to the 3 immune conditions the model must generalize across via `sgRNA`.
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: 529 KO across 3 GBM lines — spread `gRNA_id`→gene over a GO/co-expression graph and cover the drug×dose condition grid the model transfers over.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: 219 TF-KO — TFs form a well-annotated graph; spread retained TFs across regulatory modules and cover the cytokine-condition axis; respect `Batch_info`.

## Procedure
1. On the **TRAIN split only**, read the fixed test perturbations to learn which neighbourhood must be covered (do **not** modify the split).
2. **Norman19 (do this first):** for every held-out 2-gene combo, ensure **both** constituent single-gene perturbations remain in the training pool (target the combo_seen-2 regime); never prune a single that is a constituent of a held-out pair.
3. Set a representative single:combo ratio so interactions are seen without drowning singles.
4. For single-gene datasets, place retained genes on a GO/co-expression graph and prune toward uniform coverage, keeping genes near each test gene.
5. Cover the condition axes (drug×dose, cytokine, immune state) and keep retention balanced across batches (`gemgroup`/`Batch_info`).
6. Reconcile with levers 9–11: if gating/support/efficacy filters would remove a needed constituent, flag the conflict rather than dropping it.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- **Norman19:** assert that for 100% of held-out combos, both singles are present in the training pool (no combo silently demoted to combo_seen 1/0 by upstream pruning).
- Check max graph distance from each test perturbation to its nearest training perturbation hasn't grown after pruning.
- Confirm retained perturbations are not concentrated in a few batches/conditions.

## Failure modes
- Upstream filters (levers 9–11) silently remove a constituent single, collapsing combo_seen-2 into a harder regime — guard against this explicitly.
- Over-pruning singles to balance the ratio leaves combos uncomposable.
- Treating an unverified active-selection method as settled — the optimal policy is still open.

## Evidence / sources
- Roohani, Huang, Leskovec (2024), *GEARS*, Nature Biotechnology 42:927-935 — GO/co-expression perturbation graph, single→combo composition, combo_seen 0/1/2 split design. https://doi.org/10.1038/s41587-023-01905-6
- Norman, Horlbeck, Replogle, et al. (2019), Science 365(6455):786-793 — the Norman19 combinatorial CRISPRa dataset and genetic-interaction manifold. https://doi.org/10.1126/science.aax4438
- Ashburner, Ball, Blake, et al. (2000), *Gene Ontology*, Nature Genetics 25:25-29 — the GO graph used for coverage/similarity. https://doi.org/10.1038/75556
- Recent active-selection / graph-coverage perturbation-selection literature (2025–2026) — emerging direction, not settled practice; verify the specific reference before freezing.
