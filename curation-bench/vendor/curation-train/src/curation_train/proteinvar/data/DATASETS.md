# Datasets — what each assay is, and why it is in the package

Four deep mutational scanning (DMS) assays, taken unchanged from
[ProteinGym](https://doi.org/10.5281/zenodo.15293562) v1.3 (Notin et al., *NeurIPS 2023 Datasets &
Benchmarks*; MIT). ProteinGym curates 217 substitution assays; this package selects four and maps
ProteinGym's own cross-validation folds onto a fixed train/val/test partition. **No split is invented
here**, and no measurement is altered.

## Selection rule: one assay per experimental modality

The obvious selection rule — "take the four biggest assays" — is the wrong one. What a curation agent
has to cope with is the *noise structure* of the measurement, and that is set by what the experiment
physically measures, not by how many variants it covers. ProteinGym labels each assay with a modality;
these four are one each, so a curation strategy that only works on one kind of readout cannot look
general.

| alias | ProteinGym ID | modality | what is physically measured |
|---|---|---|---|
| `blat_ecolx` | `BLAT_ECOLX_Firnberg_2014` | OrganismalFitness | bacterial growth under ampicillin |
| `pten_human` | `PTEN_HUMAN_Mighell_2018` | Activity | lipid phosphatase catalytic activity |
| `tpmt_human` | `TPMT_HUMAN_Matreyek_2018` | Expression | steady-state protein abundance (VAMP-seq) |
| `cp2c9_human` | `CP2C9_HUMAN_Amorosi_2021_activity` | Binding | CYP2C9 substrate turnover |

The distinction between `tpmt_human` and the rest is the one worth internalising. VAMP-seq reports how
much protein survives in the cell, not whether it works. A variant that folds perfectly and has a dead
active site scores *high* on TPMT and *low* on PTEN. Any curation heuristic phrased in terms of
"destabilising" versus "functional" behaves differently across these two, and a lever that helps on one
while hurting the other is measuring that difference rather than a flaw in the lever.

## Size, split, and the property the split is for

| alias | length | variants | train / val / test | positions train / val / test | score range | frac. labelled functional |
|---|---:|---:|---|---|---|---:|
| `blat_ecolx` | 286 | 4,783 | 2,894 / 953 / 936 | 159 / 52 / 52 | 0.00 – 2.90 | 0.501 |
| `pten_human` | 403 | 7,260 | 4,387 / 1,443 / 1,430 | 243 / 80 / 80 | −5.75 – 2.82 | 0.741 |
| `tpmt_human` | 245 | 3,648 | 2,188 / 726 / 734 | 145 / 48 / 48 | −0.69 – 2.15 | 0.806 |
| `cp2c9_human` | 490 | 6,142 | 3,736 / 1,183 / 1,223 | 287 / 95 / 95 | −0.05 – 1.30 | 0.500 |

The split comes from ProteinGym's `fold_modulo_5` column: folds 0–2 are train, fold 3 is val, fold 4 is
test. Under `fold_modulo_5` the folds are assigned by residue position, so **train, val and test share
no residue position at all**. The position counts above add up to the number of positions used and never
overlap — `python -m data.validate` re-derives this from the shipped rows rather than trusting it.

That property is the whole point. A model does not get to interpolate between two measured
substitutions at the same site; it has to transfer what it learned at one residue to a residue it has
never seen labelled. That is the setting in which a *representation* matters, and it is why a
position-indexed one-hot cannot score here at all (see `models/README.md`).

ProteinGym also ships `fold_random_5` (interpolation within a site — much easier, and the numbers are
not comparable) and `fold_contiguous_5` (whole-domain extrapolation — harder). `configs/datasets.json`
records `split_scheme` per dataset; changing it changes what the benchmark measures, so it is frozen.

**Be precise about how hard `fold_modulo_5` is: the held-out positions are INTERLEAVED with training
positions, not distant from them.** Modulo-5 folding takes every fifth residue, so a held-out position
is unseen but is a near neighbour of positions that are not. Measured on the shipped validation
cohorts, the distance from each held-out position to the nearest training position is:

| dataset | val positions | nearest training position is adjacent (±1) | max distance |
|---|---:|---:|---:|
| `blat_ecolx` | 52 | 52 (100%) | 1 |
| `pten_human` | 80 | 80 (100%) | 1 |
| `tpmt_human` | 48 | 47 (98%) | 2 |
| `cp2c9_human` | 95 | 93 (98%) | 2 |

So the generalisation being scored is **transfer to an unlabelled residue that sits between labelled
ones** — genuinely harder than `fold_random_5`, and genuinely easier than holding out a whole domain.
Read "extrapolation" elsewhere in this package as shorthand for "the position carries no labelled
variant in training", which is true; it does not mean the position is far from the training data.
Every claim of the second kind would be false at a mean neighbour distance of 1.0 residues.

## Why these four assays specifically

**`blat_ecolx` — TEM-1 β-lactamase** (Firnberg et al., *Mol. Biol. Evol.* 31:1581–1592, 2014;
[10.1093/molbev/msu081](https://doi.org/10.1093/molbev/msu081)). The most-used single protein in the
variant-effect literature and a fixture of every DMS benchmark since the field started. Its MSA is deep,
its selection is clean, and it carries the strongest signal of the four — so it is the dataset where a
method that cannot show a gain probably has nothing.

**`pten_human` — PTEN phosphatase** (Mighell et al., *Am. J. Hum. Genet.* 102:943–955, 2018;
[10.1016/j.ajhg.2018.03.018](https://doi.org/10.1016/j.ajhg.2018.03.018)). A tumour suppressor whose
variants of uncertain significance are an active clinical problem, which is the applied setting this
task exists to serve. **The largest of the four** (7,260 variants) — but *not* the hardest, despite the
size: `tpmt_human` scores lowest for `aa_property_ridge`, `esm2_ridge` and `esm2_mlp`, and
`cp2c9_human` scores lowest for `seq_cnn`. `pten_human` is the middle of the pack on every model.

**`tpmt_human` — thiopurine methyltransferase** (Matreyek et al., *Nat. Genet.* 50:874–882, 2018;
[10.1038/s41588-018-0122-z](https://doi.org/10.1038/s41588-018-0122-z)). A pharmacogene where variant
interpretation changes thiopurine dosing. Included for its readout: VAMP-seq measures abundance, giving
the roster a stability-driven target alongside three activity-driven ones.

**`cp2c9_human` — cytochrome P450 2C9** (Amorosi et al., *Am. J. Hum. Genet.* 108:1735–1751, 2021;
[10.1016/j.ajhg.2021.07.001](https://doi.org/10.1016/j.ajhg.2021.07.001)). Metabolises warfarin, so its
variants have direct dosing consequences. Longest sequence in the set at 490 residues, and the one assay
where the from-scratch CNN fails outright — it scores +0.023 ± 0.030 there across five seeds while every
other model reaches 0.31–0.53. Sequence length is the most plausible explanation (the CNN mean-pools over
all L positions, so a one-residue difference is diluted by 1/L), but with four proteins that cannot be
separated from everything else that differs between them. See `models/README.md`.

## Files, provenance, and rebuilding

Runtime files are `data/{alias}.parquet`, one row per variant, schema in [`FORMAT.md`](FORMAT.md).
`data/manifest.json` records the SHA-256 of every publisher archive the build consumed and the SHA-256
of every parquet it produced.

Untouched publisher downloads live in `data/source/` and are **build-only** — excluded from the
published repo, ~55 MB. To rebuild from scratch, fetch ProteinGym v1.3
(`cv_folds_singles_substitutions.zip`, `DMS_ProteinGym_substitutions.zip`, `DMS_substitutions.csv`)
from the Zenodo record into `data/source/` and run:

```bash
python -m data.prepare_data --force
python -m data.validate
```

`prepare_data` **refuses to build** if a source archive's SHA-256 differs from the one recorded in
`data/manifest.json`, printing both hashes. Zenodo records can be re-released under the same DOI, and an
upstream fix to one assay would otherwise flow silently into a rebuilt benchmark — the manifest would
just record the new hash and every published score would refer to data nobody could identify. Accepting
new sources is a deliberate act: `--accept-new-sources` records them, and invalidates comparison against
every result produced from the old data.

## Licence and redistribution

ProteinGym is MIT-licensed and its DMS assemblies are redistributable with attribution. The underlying
measurements belong to the four publications above; cite them, not just ProteinGym, when reporting
results on a specific assay.
