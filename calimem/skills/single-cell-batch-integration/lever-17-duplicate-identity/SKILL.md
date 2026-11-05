# Lever 17 — Duplicate cell/barcode and gene-identity consistency  (Hygiene)

## One-line decision
Use this lever when IDs repeat, identical expression rows occur unexpectedly, or gene symbols/IDs are ambiguous — but on these three atlases the verified answer is that there is nothing to fix, so the correct output is a passing identity report, not a removal.

## Lever metadata
- **Group**: E — Identity, metadata, and stability hygiene
- **Strength**: Hygiene
- **Acts on**: exact and near-duplicate train rows, `obs['source_cell_id']`, batch-qualified barcodes, unique `var_names`, and one-to-one source/canonical mappings (train only)
- **Evidence quality**: correctness/reproducibility — this lever enforces reproducible AnnData identity and the benchmark validator ([`../data/validate.py`](../data/validate.py)) rather than optimizing a biological score

## What the agent does
Verifies identity invariants and, at most, retains one deterministically-chosen copy of a *proven* duplicate training cell. It never merges counts, averages cells, renames or reorders genes, or collapses distinct cells that merely share a barcode across batches. Concretely: retain one deterministically selected copy of a *proven* duplicate training cell only when both the source identifiers match *and* the authoritative expression is identical (or explicit source provenance says so); do not collapse distinct cells that share a barcode across batches; never rename or reorder genes.

## The biology, explained
Droplet barcodes are drawn from a fixed whitelist of ~700,000 sequences and are reused across libraries, so the *same* 16-nucleotide barcode routinely appears in two different samples belonging to two different cells. Canonical identity therefore has to combine source context with the barcode. An exact duplicate needs stronger evidence than a matching string: matching source identifiers *and* identical authoritative expression, or explicit source provenance. Duplicate gene symbols (two rows mapping to one symbol) are a real upstream problem, but they must be fixed during canonical preparation, not in a submission.

## Why it improves the training data / prediction
True duplicates inflate local neighbour density, which biases kNN graphs, silhouettes and LISI — and the scorer already flags rows whose `k`-th neighbour is inside a partly-included group of *identical* embedding rows as `ambiguous` and excludes them, so duplication also erodes `metric_coverage`. **Evidence strength:** this lever enforces reproducible AnnData identity and the benchmark validator; it is not a biological-score lever.

## Use when
- IDs repeat, identical expression rows occur unexpectedly, or gene symbols/IDs are ambiguous.

## Do not use when / cautions
- **Cross-batch barcode reuse is normal** — treating it as duplication silently deletes entire samples. A bare barcode does not imply a collision.
- Revert if duplicate evidence rests only on barcode text or low-dimensional proximity.
- Never collapse distinct cells that share a barcode, merge counts, average cells, or rename/reorder genes.

## Applies to (per dataset)
- **All three** — **verified: there is nothing to fix.** `obs_names` are `{dataset}:{source_cell_id}` and `source_cell_id` is already unique within every dataset (16,382/16,382; 32,472/32,472; 33,506/33,506), `var_names` are unique and ordered, and the validator independently rejects any change to the gene axis. The correct output of this lever on this package is a passing report.
- **immune** — the source IDs already carry the batch suffix (`AAACCTGCAGCGAACA-1-Oetjen_A`), so cross-batch reuse was resolved upstream.
- **lung** — source IDs are bare 12-mers (`GAGGGGCCAGCC`) and are nonetheless all distinct; do not assume a bare barcode implies a collision.
- **pancreas** — IDs are per-source well/cell names (`D101_5`, `human1_lib1.final_cell_0001`, `Sample_1`).

## Procedure
1. On the **TRAIN split only**, confirm `obs_names` (`{dataset}:{source_cell_id}`) and `source_cell_id` are unique, and that `var_names` are unique and ordered.
2. Look for exact/near-duplicate train rows; require matching source identifiers *and* identical authoritative expression (or explicit source provenance) before calling any pair a duplicate.
3. If a duplicate is *proven*, retain one deterministically selected copy; do not collapse cells that merely share a barcode across batches.
4. Never rename or reorder genes; never merge or average counts.
5. Emit a passing identity report and record that batch/type composition changed only as documented (here: not at all).

## Validation checks
- Keep if identity invariants pass and batch/type composition changes only as documented.
- Revert if duplicate evidence rests only on barcode text or low-dimensional proximity.
- Confirm `var_names` are unchanged and ordered, and that removing duplicates did not silently drop a sample.

## Failure modes
- Cross-batch barcode reuse is normal; treating it as duplication silently deletes entire samples.

## Evidence / sources
- [`../data/validate.py`](../data/validate.py) - the whitelist contract this lever enforces (unique `obs_names`, identical ordered `var_names`, row-by-row immutable `obs`/`var`, unchanged `X` and `layers['counts']`).
- Luecken & Theis, *Mol Syst Biol* 15:e8746, 2019, https://doi.org/10.15252/msb.20188746 (cell-barcode identity and its pitfalls).
