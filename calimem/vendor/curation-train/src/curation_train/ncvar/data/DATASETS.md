# Datasets — what each label is, and what it is not

Three datasets, **one per evidence type**. That is the selection rule, and it follows directly from
the defining problem of this task: there is no clean ground-truth set of causal non-coding variants.
Every available label is a proxy, and each proxy fails in its own way. A curation strategy that only
works on one of them has found a property of that proxy rather than of non-coding variant effect.

| alias | evidence type | source | variants | positive rate | chromosomes |
|---|---|---|---:|---:|---:|
| `clinvar_splice` | clinical annotation | ClinVar via BEND | 15,000 | 20.4% | 24 |
| `eqtl_grasp` | population genetics | GRASP/1000G via BEND (DeepSEA's set) | 15,000 | 7.5% | 2 |
| `mpra_hepg2` | experimental reporter | IGVF, Ahituv lab | 15,002 | 6.9% | 24 |

Every variant is a single-nucleotide substitution on **GRCh38/hg38**, carrying the 501 bp of
reference sequence centred on it with the **alternate** allele substituted at the middle position.

## What each label actually means — and its failure mode

Read this before designing a curation. The three labels disagree about what "functional" means, and
each carries a bias that a curation can accidentally amplify.

**`clinvar_splice` — clinical annotation.** Positive = Pathogenic or Likely pathogenic; negative =
Benign or Likely benign, as deposited in ClinVar. *Failure mode:* the annotations are partly
circular. A variant is often called pathogenic partly because a computational predictor said so, and
those predictors were trained on earlier ClinVar releases. Submission is also heavily ascertained —
genes that get sequenced get variants, and clinically-actionable genes get sequenced.

**`eqtl_grasp` — population genetics.** Positive = reported as an eQTL in GRASP; negative = a 1000
Genomes variant not so reported. *Failure mode:* linkage disequilibrium. An eQTL is an
**association**, and the variant carrying the association is usually not the causal one — it is
merely correlated with it. So an unknown fraction of the positives are innocent bystanders, and the
model is being asked to predict a property the label only partially reflects.

**`mpra_hepg2` — experimental reporter assay.** Positive = expression-modulating variant (emVar) at
FDR < 0.05 in a HepG2 massively parallel reporter assay. *Failure mode:* an MPRA measures a short
sequence on an **episome**, outside its chromosomal context — no native chromatin, no distal
enhancers, one cell type. A variant can modulate a reporter and do nothing at its own locus, and the
reverse. The measurement is direct and causal, but about a proxy system.

None of the three is the truth. That is the task.

## A property of `clinvar_splice` you must know

**98.2% of ClinVar's non-coding pathogenic variants are splice-proximal** — 21,078 of 21,458 in the
source. This dataset is therefore restricted to splice-proximal consequences, and the restriction is
in the name rather than hidden.

The measured alternative was to keep the other consequence classes. Their positive rates are
0.14% (deep intronic), 0.40% (UTR and promoter-proximal) and 0.30% (non-coding exonic) — a handful
of positives per chromosome, too few for a held-out cohort to score. So "ClinVar non-coding" is, as
a prediction problem, very nearly a *splicing* problem, and this package says so instead of shipping
a dataset whose name promises regulatory variants and whose labels deliver splicing.

Consequence is carried in the `consequence` column, so the composition is inspectable and is
available as a curation lever.

## Splits

Chromosome-disjoint, because variants at the same locus share sequence context and a random split
would let a model memorise a region instead of learning a rule.

| | `clinvar_splice` | `eqtl_grasp` | `mpra_hepg2` |
|---|---|---|---|
| train | 11,163 (20.5% pos) | 11,431 (8.6% pos) | 10,978 (7.1% pos) |
| val | 2,054 (20.2% pos) | 1,784 (5.2% pos) | 2,147 (6.6% pos) |
| test | 1,783 (20.4% pos) | 1,785 (3.1% pos) | 1,877 (6.2% pos) |

`val` is chr5+chr6+chr7 and `test` is chr8+chr9+chr10; everything else is train. Those blocks were
chosen **on cohort size**, not by convention: the headline is auPRC on an imbalanced label, and auPRC
over a few dozen positives is noise. Three-chromosome blocks give ~14% val and ~12% test against
4% and 8% for the single-chromosome choice tried first. No claim is made that these are the
chromosomes any published model held out.

**Two deviations, stated rather than buried:**

1. **`eqtl_grasp` cannot have a three-way chromosome split.** The source spans chr1 (80,214 variants)
   and chr10 (25,048); chr9 contains exactly **one** variant. So train is chr1 and val/test are the
   two halves of chr10 split at its median position. Train never shares a chromosome with an
   evaluation cohort — the leakage that matters — but val and test share chr10 and are only
   position-disjoint. `data/validate.py` asserts the position-disjointness instead.
2. **`eqtl_grasp` has a real distribution shift.** Its positive rate falls 8.6% → 5.2% → 3.1% across
   train → val → test. That is a property of chr1 versus the two halves of chr10, not a bug, and it
   makes the dataset harder than its train split suggests. A curation tuned on val will meet a
   sparser test cohort.

## What the chromosome-disjoint split does NOT buy you

Holding out whole chromosomes guarantees the model has never seen the **locus**. It does not
guarantee it has never seen the **sequence**: repeats, paralogues and transposable elements recur
across chromosomes, so an evaluation window can be near-identical to a training window on another
chromosome.

Measured as the fraction of evaluation windows sharing at least one exact 32-mer with any training
window (stride 1 on both sides,
[`benchmark_evidence/cross_split_homology.json`](../benchmark_evidence/cross_split_homology.json)):

| dataset | val | test |
|---|---:|---:|
| `clinvar_splice` | 5.6% | 5.9% |
| `eqtl_grasp` | **34.1%** | **27.6%** |
| `mpra_hepg2` | 11.6% | 12.9% |

`eqtl_grasp` is the one to watch: a third of its validation windows share exact 32-mers with
training. A 32-mer match is not proof of leakage — genomes are repetitive and some recurrence is
expected at this length — but it does mean "unseen chromosome" and "unseen sequence" are different
claims on this dataset, and only the first is guaranteed. Read a strong `eqtl_grasp` result with
that in mind, and note that no curation can fix it: the evaluation cohort is immutable, so this is a
property of the benchmark to be aware of rather than a lever to pull.

## Size and the 15,000-variant subsample

The sources hold 103k–147k variants. Each is subsampled to 15,000 by uniform random draw **within
each (split, label) cell**, which preserves both the split proportions and the natural positive rate.
Seed 0, recorded in `configs/datasets.json`.

Two reasons, both measured. Embedding 100k windows with the frozen DNA language model costs about
5 hours of CPU per dataset, which makes the first iteration of a curation loop impractical. And
15,000 already yields 1,000+ positives and evaluation cohorts in the thousands.

**The subsample preserves the natural class balance rather than rebalancing it.** That is
deliberate: class balance is one of the levers an agent is scored on, so shipping a pre-balanced
dataset would pre-empt a decision the benchmark exists to measure.

## Sequence windows

501 bp, centred on the variant, alternate allele at index 250. The size is forced from both ends:
DNABERT-6 tokenises overlapping 6-mers and accepts 512 positions, so 501 bp (496 tokens) is the
largest window that fits without truncation; a shorter window loses flanking regulatory context.

The **reference** window is not stored — it is the same string with `ref` put back at index 250, and
`data.load.reference_sequence()` reconstructs it. Deriving it means the two alleles cannot drift
apart and halves the file size.

Windows containing an `N` are dropped at build time: an unresolved base is not a measurement.
`gc_content` is precomputed and shipped so it cannot drift from the sequence — and because it is the
confounder this task most needs to be able to measure.

## Provenance, licences, rebuilding

| source | licence | obtained from |
|---|---|---|
| BEND variant files | CC BY 4.0 | `https://sid.erda.dk/share_redirect/f6hdp1zTzh/data/variant_effects/` |
| IGVF MPRA (IGVFFI4378PZYI) | **see the note below — not an explicit licence** | `https://api.data.igvf.org/tabular-files/IGVFFI4378PZYI/@@download/IGVFFI4378PZYI.bed.gz` |
| GRCh38/hg38 | public domain (UCSC) | `https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz` |

**A licensing caveat you must read before redistributing `mpra_hepg2`.** The other two datasets are
BEND-derived and carry an explicit **CC BY 4.0**, which is what the package frontmatter declares. The
IGVF file does not: it is *released* consortium data (Ahituv lab, award HG011966), and "released" is a
status in the IGVF data-release lifecycle, **not a licence grant**. This package could not establish an
explicit upstream licence for it.

What that means in practice: `mpra_hepg2` (15,002 of the 45,002 shipped rows) is redistributed here on
the basis that IGVF released data is intended for unrestricted research use, with attribution to the
consortium and the award. That is a reasonable reading and it is **not a licence you can rely on**. If
you redistribute this package commercially, or need a defensible licence chain, confirm the terms with
IGVF or drop `mpra_hepg2` and rebuild — `data/prepare_data.py --dataset clinvar_splice` and
`--dataset eqtl_grasp` produce the two cleanly-licensed datasets on their own.

Cite the underlying studies, not only the redistributors: ClinVar (Landrum et al., *NAR* 2018),
DeepSEA's eQTL assembly (Zhou & Troyanskaya, *Nat. Methods* 2015) drawing on GRASP and 1000 Genomes,
BEND (Marin et al., 2023), and the IGVF Consortium.

`data/source/` holds the untouched publisher files (~31 MB) and is **build-only** — excluded from the
published repo. The genome is not shipped at all (2.5 GB uncompressed). To rebuild:

```bash
# fetch hg38 once, then:
python -m data.prepare_data --force --genome /path/to/hg38.fa
python -m data.validate
```

`prepare_data` **refuses to build** if a source file's SHA-256 differs from the one recorded in
`data/manifest.json`, printing both. A published dataset can be re-released in place; without the
check the manifest would simply record the new hash and every score published from this package
would refer to data nobody could identify afterwards. `--accept-new-sources` records them
deliberately, and invalidates comparison against every earlier result.

## The coordinate convention, verified

`position` is **0-based**: the reference base of a variant is `genome[chromosome][position]`. This was
established by measurement, not assumption — on 2,000 sampled variants from each of the three
datasets the 0-based reading matches the stated `ref` allele in **100.0%** of cases, while the
1-based reading matches only 22.7–30.9%. `prepare_data` re-checks the reference base for every row it
writes and drops any that disagrees.
