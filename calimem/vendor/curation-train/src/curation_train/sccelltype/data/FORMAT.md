# Unified AnnData format

Each canonical file is `data/<dataset>.h5ad`, cells × genes, sparse CSR. The
schema is deliberately identical across tasks except for a documented source-
layer distinction.

## Matrices

| slot | meaning |
|---|---|
| `X` | float32 `log1p(expression / row_sum × 10,000)` convenience representation |
| `layers['counts']` | authoritative nonnegative raw integer UMI counts, when full-matrix validation passes |
| `layers['source_expression']` | authoritative publisher values when the source is not raw integer counts |

The authoritative slot is always named by
`uns['schema']['authoritative_layer']`; never assume `counts` exists. Three
tasks pass integer validation. `pancreas_crosstech` does not: the scIB atlas
calls its layer `counts`, but the Grun, Muraro, Lawlor and Xin blocks hold
fractional transcript estimates or RPKM-scaled values. Those values are
preserved in `source_expression`, and `raw_integer_counts=False`. Rounding them
would invent counts and is forbidden.

## Observation contract

The index is unique and named `cell_barcode`. Required columns:

| column | meaning |
|---|---|
| `cell_type` | canonical training label; unknown-source labels map to `unknown` |
| `cell_type_original` | exact publisher label, retained even for unknowns |
| `evaluation_label` | scoring label (`unknown` for test-only open-set populations) |
| `cell_type_coarse` | broad biological class |
| `cell_ontology_id` | Cell Ontology identifier when safely mapped, else `not_mapped` |
| `is_unknown` | population intentionally absent from training |
| `study`, `protocol`, `batch`, `donor` | harmonized provenance axes; unavailable values are explicit strings |
| `split` | immutable `train`, `val`, or `test` |
| `ncounts`, `ngenes` | per-cell source-expression sum / detected features |
| `percent_mito`, `percent_ribo` | percentage of source values using gene-symbol prefixes |
| `label_confidence` | publisher ground-truth confidence (1.0 here) |
| `source_index`, `source_barcode` | immutable row identity and original barcode |

All per-cell QC is descriptive; it is not used to remove cells during building.
The curation agent makes any training-only filtering decision explicitly.

### Gene symbols follow R's `make.names`

`pbmc_open_set` and `pbmc_crossprotocol` were exported from R, where
`make.names` replaces every character that is illegal in an R identifier with a
period. Mitochondrial genes therefore appear as `MT.CO1`, `MT.ND1`, … and never
as `MT-CO1`. `pancreas_crosstech`
carries no mitochondrial genes at all because the atlas pre-filtered them.

This is not cosmetic. Builder and validator both canonicalise `.` to `-` before
any prefix test — a plain `MT-` mask matched nothing and made `percent_mito`
identically `0.0` for all 7,331 + 16,977 PBMC cells, which is exactly the QC
statistic a curation agent would filter on. The validator now fails a build
whose feature axis carries mitochondrial genes while every `percent_mito` is
zero. **Any marker-gene list a curation lever supplies must be matched against
these symbols too**, or a hand-written `MT-`/`HLA-DRA`-style panel will silently
select zero genes on these two datasets.

## Feature contract

`var_names` are unique source gene symbols in a fixed order. All feature-level
statistics are computed using **training rows only**:

| column | meaning |
|---|---|
| `ncounts` | training-source sum for the gene |
| `ncells` | number of training cells with a nonzero value |
| `highly_variable` | top 2,000 dispersion-ranked genes learned on training only |
| `n_sources` | number of training groups (`task_config['group_key']`) in which the gene is detected |

Here, dispersion is variance/mean on `log1p(CP10k)` training values; it is not
mean-bin normalized. HVG rank is descending dispersion, then ascending gene
name for exact ties. Evaluation rows therefore cannot influence a fitted
feature statistic inherited by a training slice.
`uns['schema']['var_statistics_scope']='train_only'` records the rule. The
PBMC cross-protocol feature axis is a fixed, label-free intersection of source
headers; this structural alignment sees feature names but no evaluation
expression statistic.

## `uns`

- `schema`: format version, dataset/task name, authoritative layer, raw-integer
  claim, normalization, exact feature list, split provenance/counts, source
  filenames/record/checksum, frozen Cell Ontology release/manual-mapping
  version, validation statement, and task-specific details.
- `task_config`: serialized frozen label/group/rejection/headline settings, plus
  `group_split_rule`, `scored`, `role`, and `baseline_headline`.
- `licenses`: code and dataset license scopes.

`group_split_rule` states how the fixed split relates to the group axis, and the
validator asserts it rather than trusting prose:

| value | asserted property | datasets |
|---|---|---|
| `partition` | every group lies in exactly one split | `pancreas_crosstech`, `pbmc_crossprotocol` |
| `train_holdout` | training groups are disjoint from evaluation groups, which may be shared between val and test | *(supported by the validator; no current dataset uses it)* |
| `within_group` | one group, split deterministically within itself | `pbmc_open_set` |

`scored=False` would mark a dataset kept as a saturated pass/fail pipeline check
rather than a comparable curation target; every dataset currently shipped is a
scored curation target, so nothing sets it. `baseline_headline` records the
measured uncurated baseline so each task's headroom is visible without
rediscovering it.

## Curated training files

A legal curated file is an arbitrary subset/reordering of canonical training
rows with the complete canonical feature axis. `data.curated.validate_curated_train`
matches rows by `source_index` and checks:

1. every selected row comes from canonical train and appears once;
2. canonical `obs` columns and observation names match row-for-row;
3. every canonical `var` column and value is unchanged;
4. no feature column is added except a complete boolean `curation_selected`;
5. `X` and every canonical layer value exactly match the selected rows;
6. no extra layer, embedding, pairwise matrix, raw slot, or observation column
   is introduced.
7. canonical `uns` is recursively identical; optional `uns['curation']` may be
   added as an ignored metadata mapping describing the selection recipe.

This contract exposes row/gene selection without permitting silent edits to
expression, the fixed HVG flag, train-derived statistics, or learned embeddings.
