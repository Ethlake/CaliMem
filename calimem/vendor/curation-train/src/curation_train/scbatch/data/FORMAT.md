# Unified AnnData format - single-cell batch integration

The benchmark harmonizes three scIB H5AD files to one schema. Runtime files are `data/pancreas.h5ad`,
`data/lung.h5ad`, and `data/immune.h5ad`. Source downloads remain unchanged under `data/source/`, which is
**build-only**: it is excluded from the published repo and re-obtainable from the provenance in
`data/manifest.json` via `python -m data.download_data`. `python -m data.validate` and
`python -m data.download_data --verify-only --scope canonical` work without it.

`X` and `layers['counts']` are stored **CSR sparse** (bit-exact for float32), which cuts the RAM needed to
open pancreas and immune by roughly half.

## Source-to-canonical mapping

| alias | source filename | shape | source batch | source label |
|---|---|---:|---|---|
| `pancreas` | `human_pancreas_norm_complexBatch.h5ad` | 16,382 x 19,093 | `tech` | `celltype` |
| `lung` | `Lung_atlas_public.h5ad` | 32,472 x 15,148 | `batch` | `cell_type` |
| `immune` | `Immune_ALL_human.h5ad` | 33,506 x 12,303 | `batch` | `final_annotation` |

Canonical preparation copies the source fields to common aliases; it does not delete the original
metadata. **Name collisions are preserved, not overwritten.** Where a source `obs` column already used a
harmonized name (`dataset`, `batch`, `cell_type`, `split`, `source_cell_id`), the original is moved to
`source_<name>` and the move is recorded in `uns['schema']['preserved_source_columns']`. This matters: the
lung atlas ships its own `dataset` column carrying the real cohort covariate (`10x_Biopsy` /
`10x_Transplant` / `Dropseq_transplant`), which an unconditional `obs['dataset'] = alias` silently destroyed
— removing exactly the kind of nested experimental structure a curation agent is meant to balance over. It
is now available as `obs['source_dataset']`; immune likewise keeps `obs['source_batch']`.

## Matrices and gene axis

| slot | meaning | mutability in curated artifact |
|---|---|---|
| `X` | frozen source-normalized/log expression | values must match canonical retained rows exactly |
| `layers['counts']` | upstream scIB count/count-like representation | values must match canonical retained rows exactly |
| `var_names` | ordered, unique canonical gene IDs/symbols | must be identical and identically ordered |
| `var['curation_selected']` | optional boolean train-derived feature mask | curator may add/change this field only |

The full gene axis always stays in the H5AD. The model wrapper applies `curation_selected`; it is not legal to subset,
add, rename, or reorder genes.

Canonical `var` additionally contains `source_gene_id`, train-derived `highly_variable`, `hvg_score`, `train_mean`,
`train_variance`, and `train_n_cells`. The default mask contains up to 2,000 genes ranked by train-only dispersion;
ties are resolved deterministically by gene name.

### Counts provenance warning

`layers['counts']` is the name used by the upstream scIB files, but it is **not** a guarantee of raw integer
UMI data, and every dataset here sets `allow_count_models=false`. `--layer counts` is refused by the runner.

The audit is recorded per dataset in `uns['schema']['count_audit']` and is computed over **nonzero** entries
as well as over the full grid. That distinction matters: a fraction taken over the dense grid is diluted
roughly eightfold by structural zeros, which made a layer that is 92% noninteger among observed values look
like a 12% problem. Measured on the shipped files:

| dataset | noninteger fraction (grid) | noninteger fraction (**nonzero**) | batches with no integer values at all |
|---|---:|---:|---|
| `pancreas` | 0.076 | **0.428** | `celseq`, `celseq2`, `smarter` (3 of 9) |
| `lung` | 0.118 | **0.918** | 12 of 16 |
| `immune` | 0.010 | **0.079** | none |

For pancreas, the affected batches are the CEL-Seq, CEL-Seq2 and SMARTer blocks — note that the earlier
version of this document attributed the problem to "the Xin source", a name that appears nowhere in the
data (Xin's cells carry the batch value `smarter`), and understated it as one source rather than three of
nine. For lung, 12 of 16 batches carry values in the range 2e-4 to 8.3, i.e. normalized expression rather
than counts.

Do not round, exponentiate, or reinterpret these values. A future source version must pass its own
integrity/provenance audit before a count-dependent model can be enabled.

## Canonical `obs`

Required common fields:

| field | contract |
|---|---|
| index named `cell_id` | immutable, globally unique canonical ID |
| `source_cell_id` | original source index before canonical qualification |
| `dataset` | one of `pancreas`, `lung`, `immune` |
| `batch` | canonical technical batch exposed to the integrator |
| `cell_type` | canonical biological label; hidden from model-visible evaluation rows |
| `split` | immutable `train`, `val`, or `test` |

Original source columns are retained when available. Important examples include:

- pancreas: `tech`, `celltype`, `size_factors`;
- lung: `donor`, `dataset`, `protocol`, `location`, `sampling_method`, `patientGroup`, `nGene`, `nUMI`,
  `percent.mito`, `size_factors`;
- immune: `sample_ID`, `study`, `chemistry`, `tissue`, `species`, `data_type`, `n_counts`, `n_genes`, `mt_frac`,
  `dpt_pseudotime`, `size_factors`.

Use canonical `batch` and `cell_type` for task code. Source columns exist for provenance and train-only curation
diagnostics, not as permission to redefine the evaluation task.

## Deterministic split

Preparation assigns cells with SHA-256 ordering and frozen split seed `20250805`, stratified by
`(batch, cell_type)`, targeting:

- 70% train;
- 15% validation;
- 15% test.

The resulting release counts are pancreas `11,472 / 2,455 / 2,455`, lung `22,732 / 4,870 / 4,870`, and immune
`23,454 / 5,026 / 5,026` for train/validation/test.

Strata with fewer than three cells remain train-only. Every larger stratum receives at least one validation and one
test cell; rounded 15% allocations are reduced deterministically if they would consume the stratum. Never use a
runtime language hash, which may vary between processes.

**A second, label-level pass guarantees split coverage.** Stratifying only on `(batch, cell_type)` is not
enough: a rare type scattered thinly across many batches lands in only-tiny strata and therefore never
reaches `val` or `test` at all. Pancreas's `t_cell` (7 cells across four strata of at most 2) disappeared
from the scored cohort exactly this way, while the dataset still advertised 14 cell types and the curated
validator still required every curator to retain cells of a type that could never be measured. Any cell type
with at least `min_cells_for_split_coverage` (3) cells that is missing from `val` or `test` after the first
pass is therefore re-stratified **by label alone**, which costs a little batch balance for that one type and
buys back its measurability. `uns['schema']` records `scored_cell_types` and `n_scored_cell_types`, and
`data/validate.py` asserts that the advertised label space equals the scored label space.

The split is also **verifiable**: `uns['schema']['split_sha256']` hashes the full `cell_id=split` assignment,
`uns['schema']['split_counts']` is checked against the shipped rows on every load, and
The shipped split was verified during development by re-deriving it from `stable_splits` and requiring
exact equality; `python -m data.validate --deep` re-checks the released files against the same contract.

The split is an information boundary:

- curation reads train only;
- validation labels are read only by the scorer during iteration;
- the CLI and Python runner refuse test scoring unless the final run explicitly supplies `--final`/`final=True`;
- no cell moves between splits after canonical preparation.

The H5AD is necessarily a locally readable research artifact, not an access-control system: direct loader/file
access can expose test rows. The protocol prohibition on reading test expression or metadata during curation remains
binding even though the runner gate prevents accidental scoring.

## `uns` provenance

Canonical files retain a versioned `uns['schema']` record containing:

- format version and dataset alias;
- source filename and source-to-canonical key mapping;
- `X` and layer representation descriptions;
- split algorithm and seed;
- default-expression/count semantics and a count-integrity audit;
- count-model eligibility, label-visibility rule, and curation boundary.

`uns['split_counts']` stores canonical train/validation/test totals. Download URL, collection DOI/version, source MD5,
local SHA-256, size, and licensing live in the immutable `data/manifest.json`; they are not duplicated into every
H5AD.

A curated artifact should add a separate curation manifest containing lever references, input canonical hash,
selection parameters, seed, retained cell counts by batch/type, selected-feature hash, and software versions. It must
not overwrite canonical schema provenance.

## Curated train-only H5AD contract

For dataset `D`, a valid curated file is a row subset of canonical `D[split == 'train']` plus an optional feature
mask. Validation enforces:

1. one dataset only and the claimed alias matches;
2. unique canonical cell IDs, all members of train;
3. zero validation/test IDs;
4. unchanged ordered `var_names`;
5. exact `X` and `layers['counts']` values for retained cells, allowing only representation-safe dtype comparison
   defined by the validator;
6. unchanged values for every canonical `obs` column, including all source metadata;
7. boolean, length-matched, nonempty `var['curation_selected']` if present;
8. finite values required by the selected model;
9. support floors, all read from `configs/datasets.json` `curated_artifact` and all enforced:

   | rule | value | why |
   |---|---|---|
   | `min_cells_per_batch` | 10 | ComBat's empirical Bayes and Harmony's ridge design need enough cells per batch to estimate anything |
   | `min_cells_per_cell_type` | 5 | a type with fewer cells cannot support the geometry it is scored on |
   | `min_train_fraction` | 0.25 | forbids the degenerate "delete almost everything" artifact |
   | `min/max_selected_features` | 3 / 2,000 | 2,000 is the canonical HVG panel size; a wider mask changes the frozen recipe rather than the data |

   A canonical group smaller than its floor is required in full rather than at the floor, so the rule is
   strict without being unsatisfiable;
10. deterministic row identity and no duplicate/unknown IDs;
11. a **strict slot whitelist**: no `obsm`, `varm`, `obsp` or `varp`; layers exactly matching canonical;
    `uns` keys exactly matching canonical except for an added `curation` mapping, whose canonical entries
    must compare equal.

Corrected matrices, integrated embeddings, synthetic cells, duplicated oversamples, relabeled metadata, and
train/validation concatenations are rejected. The validator is a whitelist: anything the contract does not
name is rejected rather than silently ignored, so an agent can tell what is actually part of the contract.

## Loader, runner, and validator responsibilities

The data package exposes the canonical registry, loading by alias/split, and curated-artifact validation. The runner
keeps the evaluation cell-type vector outside `IntegrationInput`, constructs that input from expression, batch, cell
IDs, and gene IDs, concatenates rows as curated train followed by immutable evaluation, and requires every model to
echo those IDs in the same row order. It rejects missing/reordered IDs, then selects the evaluation suffix and
rebuilds the evaluation-only neighbor graph. Hidden labels are never stored in the object passed to model code.

## Source file identity

| source | bytes | upstream MD5 |
|---|---:|---|
| pancreas | 315,955,785 | `5aa155652b998c90395a0c9bd731b4b3` |
| lung | 1,019,664,664 | `aac0832c3e3413ae279343f5de02a2c6` |
| immune | 2,064,748,344 | `482a6a3117432d41a46effd8376b8ee0` |

Direct URLs and per-file checksums are in [`manifest.json`](manifest.json); the source studies each
atlas is assembled from are listed in [`DATASETS.md`](DATASETS.md).
