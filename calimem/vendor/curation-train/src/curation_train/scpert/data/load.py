"""
Single entry point for the harmonized datasets. Downstream code (models/, metrics/) loads here so the access
pattern is identical across the four datasets.

    from data.load import load_dataset, task_config, DATASETS
    adata = load_dataset("norman19", splits=["train"])          # AnnData (unified format)
    cfg   = task_config("norman19")                             # dict: group_key, covariate_keys, task type
"""
from __future__ import annotations
import os
import anndata as ad

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

DATASETS = ["mcfaline23", "jiang24", "frangieh21", "norman19"]

# How each dataset is evaluated (which axes are held out). Combos = additive within one context; the three
# transfer datasets hold out (perturbation × covariate) cells, scored per (perturbation, *covariate) group.
_TASK = {
    "norman19":   dict(task="combination",       group_key="perturbation", covariate_keys=None),
    "frangieh21": dict(task="covariate_transfer", group_key="perturbation", covariate_keys=["cell_line", "condition"]),
    "jiang24":    dict(task="covariate_transfer", group_key="perturbation", covariate_keys=["cell_line", "condition"]),
    "mcfaline23": dict(task="covariate_transfer", group_key="perturbation", covariate_keys=["cell_line", "condition", "dose"]),
}


def path(name):
    return os.path.join(DATA_DIR, f"{name}.h5ad")


def load_dataset(name, splits=None, backed=None):
    """Load `<name>.h5ad`. `splits` (list of 'train'/'val'/'test') subsets `obs['split']`."""
    assert name in DATASETS, f"unknown dataset {name}; choose from {DATASETS}"
    a = ad.read_h5ad(path(name), backed=backed)
    if splits is not None:
        if isinstance(splits, str):
            splits = [splits]
        a = a[a.obs["split"].isin(splits)]
        a = a.copy() if backed is None else a
    return a


def task_config(name):
    assert name in _TASK, f"unknown dataset {name}"
    return dict(_TASK[name])


def lever_axes(name):
    """The curation-lever covariate columns recorded in uns['schema'] (read from the file header)."""
    a = ad.read_h5ad(path(name), backed="r")
    return list(a.uns["schema"]["lever_axis_columns"])
