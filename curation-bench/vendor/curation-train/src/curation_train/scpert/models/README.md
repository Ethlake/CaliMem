# Models

Fixed baseline models for the data-curation task (the model + recipe + eval are frozen; the agent curates only the
training cells). All implement one interface so they are evaluated identically.

## Interface (`base.py`)

```python
class PerturbationModel:
    def fit(self, adata, group_key="perturbation", control_label="control",
            covariate_keys=None, layer=None): ...
    def predict_delta(self, queries) -> {key: Δ̂ (G,)}     # predicted control-referenced effect
    def predict(self, queries)       -> {key: ŷ (G,)}     # predicted mean expression = control + Δ̂
```

A `query` is a perturbation label (combo joined by `_`) optionally paired with a covariate tuple matching
`covariate_keys`, e.g. `"KLF1_MAP2K6"` or `("ATF3", "mcf7", "IFNG")`. `key` aligns predictions with truth.

`PerturbationTask(group_key, covariate_keys, layer)` wires a model to the unified dataset format and the metrics:

```python
from data.load import load_dataset, task_config
from models import LinearAdditiveModel, PerturbationTask

a = load_dataset("norman19")
cfg = task_config("norman19")                      # {'task','group_key','covariate_keys'}
task = PerturbationTask(group_key=cfg["group_key"], covariate_keys=cfg["covariate_keys"])
model = task.fit(LinearAdditiveModel(mode="auto"), a[a.obs.split=="train"].copy())
metrics, detail = task.evaluate(model, a[a.obs.split=="test"].copy())
```

`evaluate` references the test-set truth to the model's **train-derived control means** (held-out test splits
usually contain no control cells, and prediction & truth must share the same baseline).

## Models

### `LinearAdditiveModel` — the fully-implemented baseline
The field-standard reality-check (Ahlmann-Eltze, Huber & Anders 2025: deep models do not yet beat it). Learns each
perturbation's pseudobulk effect Δ from training and predicts:
- **transfer**: `Δ̂(p, held-out context) = mean over training contexts of Δ(p, ·)` — used for McFaline23/Jiang24/Frangieh21.
- **additive**: `Δ̂(A_B) = Δ̂(A) + Δ̂(B)` — used for unseen Norman19 combinations.

`mode='auto'` (whole-label effect if seen, else additive), `'additive'`, or `'mean'`. `shrinkage=λ` gives a
ridge-like `n/(n+λ)` shrinkage of each learned Δ. **Measured**: Norman19 held-out combos cos=0.895, pearson-Δ=0.892,
rank_rmse=0.024 (consistent with published additive-baseline numbers); the `MeanBaseline` collapses (rank=1.0).

### `MeanBaseline`
Trivial "predict control / no change" (Δ̂ ≡ 0) — the reference the metrics warn can be competitive on RMSE for
transfer yet fails rank/cosine/DEG.

### `GEARSModel` (wrapper) — `gears_wrapper.py`
Graph neural network for genetic + combination prediction (Roohani et al. 2024). Translates the unified format to
GEARS's `PertData` schema (`condition` with `ctrl`/`A+B`, `var['gene_name']`, raw counts in `X`; heavy import lazy
inside `fit()`). Install: `pip install torch torch-geometric cell-gears`. The wrapper's calls match the GEARS API
(`PertData.new_data_process/prepare_split/get_dataloader`, `GEARS.model_initialize/train/predict`). The in-package
default baseline is `LinearAdditiveModel`; use GEARS when you specifically want the graph model.

### `CPAModel` (wrapper) — `cpa_wrapper.py`
Compositional Perturbation Autoencoder (Lotfollahi et al. 2023); disentangles perturbation/dose/covariate, fitting
drug/dose/transfer (McFaline23, Jiang24). Predicts counterfactually (relabel control cells → target). Install:
`pip install cpa-tools` (note: `cpa-tools` pins `torch<2`, so install it in a separate environment from a `torch>=2`
setup). The wrapper maps the unified format to `cpa.CPA.setup_anndata(...)` / `train` / `predict`.

## Run

```bash
python run_baseline.py                          # all datasets, LinearAdditive + No-Change baselines
python run_baseline.py norman19 --model additive mean --out results.json
```
