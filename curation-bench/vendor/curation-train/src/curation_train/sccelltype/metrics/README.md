# Metrics

`evaluate_predictions` returns a JSON-safe report at cell resolution.

The panel is deliberately small. Metrics were selected on **how commonly the field reports
them**, and the ranking below is the record of that decision — including what was retired and
the measurement that justified each cut.

## How commonly the field reports each metric

| rank | meaning |
|---|---|
| **R1** | universal — reported in essentially every annotation paper |
| **R2** | field standard — reported by the reference benchmarks of this task |
| **R3** | occasional — a minority of papers, or common in general ML but not single-cell |
| **R4** | rare in this literature |
| **G** | not a field metric at all — a benchmark integrity guard (see below) |

### Retained

| metric | rank | who reports it |
|---|:--:|---|
| `macro_f1` *(headline)* | **R1** | universal; the correct default under label imbalance |
| `accuracy` | **R1** | universal |
| `per_class` (P/R/F1/support) | **R1** | universal diagnostic |
| `confusion_matrix` | **R1** | universal diagnostic |
| `median_per_class_f1` | **R2** | the headline of Abdelaal et al., *Genome Biology* 20:194 (2019) — this task's reference benchmark |
| `by_group` | **R2** | stratifying by study/protocol is standard benchmark practice |
| `coverage` | **R2** | Abdelaal's "percentage of unlabeled cells" |
| `balanced_accuracy` | **R3** | common in general ML; occasional here |
| `expected_calibration_error` | **R4** | standard in the ML calibration literature (Guo et al. 2017), rare in single-cell annotation — kept because it is the only probability-quality statistic and is not redundant with any F1 |
| `open_macro_f1`, `known_macro_f1`, `unknown_auroc`, `unknown_aupr`, `unknown_f1` | **R2–R3** | R2 within the novel-cell-type subfield (scArches, scNym, scmap's rejection); R3 in general annotation |

### Retired, and why

Two independent criteria had to fail before a metric was cut: **low field adoption**, *and*
**no decision-relevant information** — measured, on 27 real runs (9 models × 3 datasets),
as "does it ever rank the models differently from the headline?"

| metric | rank | measurement that justified the cut |
|---|:--:|---|
| `macro_recall` | R3 | **exact duplicate of `balanced_accuracy`** — identical to `0.0e+00` on 200 random multiclass problems and on all 27 real runs. Reporting both was reporting one number twice |
| `micro_f1` | R3 | never reorders the models on any dataset; ρ with macro F1 = 0.62 / 0.58 / 0.98 |
| `weighted_f1` | R3 | never reorders; ρ = 0.58 / 0.75 / 0.98 |
| `matthews_correlation` | R4 | never reorders; ρ = 0.87 / 0.65 / 0.98. Common in general ML, uncommon in single-cell annotation |
| `macro_precision` | R4 | **this one did carry information** (ρ = 0.25–0.43) and the loss is recorded rather than glossed: it was the statistic that exposed an abstaining model buying precision with coverage. Cut on adoption alone; per-class precision is still in `per_class` |
| `selective_accuracy` | R4 | became an **exact duplicate of `accuracy`** when `scmap` left the roster — it is accuracy among non-abstaining cells, and no remaining model abstains |
| `negative_log_likelihood_known` | R4 | near-absent from the single-cell annotation literature; ECE already covers the probability-quality axis |
| `multiclass_brier_known` | R4 | same |

### Guards are ranked differently, and were not cut

`min_per_class_recall`, `n_predicted_classes` vs `n_truth_classes`, `predicted_only_labels`,
`known_call_rate`, `unknown_detection_informative` and `score_valid` are **not field metrics**
and must not be judged on commonality. They exist because this is a *curation* benchmark: an
agent varies the training data, so the headline can be gamed in ways an ordinary benchmark
never has to defend against. Each one catches a failure that was actually observed here.

The clearest example, from the real runs:

```
pbmc_open_set  actinn   macro_f1 = 0.633   min_per_class_recall = 0   n_predicted = 7/7
```

A class is entirely lost while the headline reads as a respectable 0.633 **and** all seven
labels are still being emitted somewhere. Neither `macro_f1` nor `n_predicted_classes` can
see that on its own. `coverage` is retained for the same reason even though it is now
constant at 1.0 — it is the `minimum_coverage` contract check, and a guard that never fires
is the point of a guard, not evidence that it is dead weight.

## Closed-set core

- accuracy and balanced accuracy;
- macro and median-per-class F1;
- per-class precision/recall/F1/support;
- fixed-label confusion matrix;
- study/protocol-stratified accuracy and macro F1.

Macro F1 is the headline because label imbalance is substantial. The
median-per-class F1 preserves direct comparability with Abdelaal et al. Accuracy
is diagnostic, not sufficient by itself.

## Calibration

- 15-bin expected calibration error (ECE), plus its open-set decomposition
  (`expected_calibration_error_accepted`, `known_posterior_ece`);
- `calibration_known_n`, the number of cells the statistic was computed on.

For open-set rejection, `known_confidence` is the maximum known-class score used
for detection. A rejected call's displayed confidence is `1-known_confidence`;
this makes ECE refer to the emitted `unknown` call. It is only a complement
heuristic—not a learned unknown posterior—and the result JSON states that.

## Open set

Listed by their **exact JSON key**, so a reader of a result file can find each one here.

| key | what it is |
|---|---|
| `open_macro_f1` | macro F1 over every known class plus `unknown` — **the final-test headline** |
| `known_macro_f1` | macro F1 over known classes only — the registered *development* metric, because validation has no unknown positives |
| `known_accuracy` | accuracy restricted to ground-truth-known cells |
| `unknown_auroc` | AUROC of `1 - known_confidence` as an unknown detector; `null` when only one class is present |
| `unknown_aupr` | average precision for the same ranking; its no-skill baseline is `unknown_prevalence`, not 0.5 |
| `unknown_precision`, `unknown_recall`, `unknown_f1` | the *thresholded* detector at the frozen 0.70 operating point |
| `unknown_prevalence` | fraction of evaluation cells whose true label is `unknown` |
| `known_call_rate` | fraction of ground-truth-known cells **not** rejected — the open-set collapse guard |
| `unknown_detection_informative` | `true` only when `unknown_auroc > 0.5` **and** `unknown_aupr > unknown_prevalence` |
| `unknown_class_metrics_defined`, `unknown_ranking_metrics_defined` | availability flags, so a `null` is never confused with a zero |
| `rejected_fraction` *(calibration block)* | fraction of cells emitted as `unknown`, reported alongside `expected_calibration_error_accepted` |

`unknown_detection_informative` deserves its own line. A detector that ranks true unknowns *below* true
knowns is worse than no detector, and no amount of training-data curation can repair it — it means the
held-out populations are transcriptionally absorbed by a retained class. An earlier build of this dataset
measured AUROC **0.286**, well below chance, and this flag is what made that visible rather than letting
it be reported as a number.

Generic `coverage` means “fraction not emitted as `unassigned`.” An intentional
`unknown` is a valid prediction, so open-set `coverage` remains 1.0. The open-set
minimum guard therefore uses `known_call_rate`; closed-set abstention uses
`coverage`. Correctly rejecting a true unknown does not reduce known-call rate.
These quantities must not be substituted for one another.

**No shipped model currently abstains.** `scmap` was the only one that did, and it left the
roster when it was capped at five, so `coverage` is 1.0 on every closed-set run today. The
machinery is retained deliberately: `unassigned` remains a legal emission, the contract check
still runs, and a model that started emitting it — or a bug that did — would be visible
immediately rather than silently averaged in.

Validation contains no unknown positives, so its registered development metric
is `known_macro_f1`; open macro F1 reduces to the observed known-label set there.
Unknown precision/recall/F1 and AUROC/AUPR are JSON `null`, with explicit
availability flags, rather than misleading zeroes. On final test, where known
and unknown examples are present, open macro F1 is the registered headline and
all unknown metrics are defined. Other zero-denominator per-class cases use zero.
