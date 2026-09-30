#!/usr/bin/env python
"""scpert-native trainer — fit one of the self-contained native PyTorch perturbation
models (CPA / LatentAdditive / SAMS-VAE / Biolord / GEARS, ported from PerturBench into
our ``PerturbationModel`` interface — NO PerturBench / lightning / hydra / torch_geometric
dependency) on the curated TRAIN AnnData and pickle it. GPU/torch.

Runs under the ISOLATED scpert-native venv (torch + numpy>=2 + scipy + anndata + pandas +
scanpy), invoked by ``curation_train.runner._run_scpert_torch`` via that venv's python
(BENCHMARK_SCPERT_VENV):

    python train_scpert_native.py --config_json <train_config.json> --output_dir <dir>

Config-json contract (same shape as train_scpert_gears.py):
``{data_path, extra:{dataset_name, model_name, precision?, val_frac?, seed?, <hp overrides>}}``.
``model_name`` ∈ {cpa, latent, sams, biolord, gears} selects the concrete class; per-dataset
tuned hyperparameters come from each class's ``.for_dataset``. ``data_path`` is the curated
submission dir (train-only cells). Writes ``<output_dir>/model.pkl`` =
{"model": <fitted model>, "task_config", "dataset_name"} so the model-agnostic eval backend
(``scpert_eval_entry.py``, also run under THIS venv) can unpickle + ``predict_delta``.

Two native-specific concerns handled here:
  * The NN family early-stops on a REQUIRED validation set. curation-bench's curated submission
    is train-only (no ``val`` cells), so we manufacture a stratified (perturbation × covariate)
    val split from the curated train pool and pass it via ``PerturbationTask.fit(..., adata_val=)``.
  * The fitted model holds its trained ``torch.nn.Module`` in-object. We detach it to CPU (and
    drop the GradScaler) before pickling so ``model.pkl`` is device-neutral; the model's
    ``__setstate__`` re-homes the net onto whatever GPU the eval process sees.
"""
import argparse
import glob
import json
import math
import os
import pickle
import sys

# The vendored native biotask code (models/, metrics/, data/) lives next to this script under
# scpert/; add it to the path so its top-level imports resolve, exactly as train_scpert_gears.py does.
_SCPERT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scpert")
sys.path.insert(0, _SCPERT)

# Deterministic GPU pinning (must precede `import torch`). On this box `apptainer --nv` remaps GPUs so a
# CUDA_VISIBLE_DEVICES INHERITED from the shell (session.py sets it from the profile's BENCHMARK_TRAIN_GPUS)
# resolves to the wrong physical GPU (everything collapses to GPU4). Empirically, RE-ASSIGNING it in-process
# (a fresh putenv from Python, before CUDA initializes) restores the correct mapping; PCI_BUS_ID makes the
# index == physical GPU. The stage injects all GPUs (SCPERT_STAGE_GPUS) so the target is reachable.
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# apptainer --nv mangles the INHERITED CUDA_VISIBLE_DEVICES to "4" inside python; the profile's
# BENCHMARK_TRAIN_GPUS (a plain var, NOT mangled) carries the true target GPU. Set CVD from it, in-process
# before torch. Verified: BENCHMARK_TRAIN_GPUS=5 -> physical GPU5.
_gpu = os.environ.get("BENCHMARK_TRAIN_GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES")
if _gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = _gpu

import numpy as np  # noqa: E402
import anndata as ad  # noqa: E402
import torch  # noqa: E402

# Match the repo's run_baseline default: enable TF32 tensor-core GEMM on Ampere/Hopper (A100/H100) for a
# ~2-4x fp32 speedup (~1e-3 rel error, immaterial for these cosine/correlation metrics). No-op on Blackwell
# (bf16 autocast path) and CPU.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from data.load import task_config  # noqa: E402
from models.base import PerturbationTask  # noqa: E402
from models.cpa_nn import CPANN  # noqa: E402
from models.latent_additive_nn import LatentAdditiveNN  # noqa: E402
from models.sams_vae_nn import SAMSVAENN  # noqa: E402
from models.biolord_nn import BiolordNN  # noqa: E402
from models.gears_nn import GEARSNN  # noqa: E402

_MODELS = {
    "cpa": CPANN,
    "latent": LatentAdditiveNN,
    "sams": SAMSVAENN,
    "biolord": BiolordNN,
    "gears": GEARSNN,
}

# hyperparameters that a task's training_config.extra may override (e.g. max_epochs=1 for a smoke).
# Everything else in extra (dataset_name/model_name/precision/val_frac/seed) is consumed directly.
_OVERRIDE_KEYS = ("max_epochs", "min_epochs", "batch_size", "epochs", "lr", "weight_decay",
                  "early_stop_patience", "sched_patience", "n_infer_controls", "n_infer_samples")


def _find_h5ad(data_path):
    if os.path.isfile(data_path) and data_path.endswith(".h5ad"):
        return data_path
    hits = sorted(glob.glob(os.path.join(data_path, "*.h5ad")))
    if not hits:
        sys.exit(f"train_scpert_native: no .h5ad found under {data_path}")
    return hits[0]


def _manufacture_val_split(adata, group_key, covariate_keys, val_frac=0.1, seed=245):
    """Carve a validation split out of the curated TRAIN pool for the NN family's early stopping.

    Stratified by (perturbation × covariate) so every held-out group also has training cells:
    each group with >=2 cells contributes ceil(val_frac*n) cells to val (always keeping >=1 in
    train); singleton groups go entirely to train. Falls back to a random slice if the stratified
    pass yields no val cells (degenerate all-singleton curation). Returns (train_adata, val_adata).
    """
    obs = adata.obs
    n = adata.n_obs
    rng = np.random.default_rng(seed)
    if covariate_keys:
        cols = [group_key] + list(covariate_keys)
        grp = obs[cols].astype(str).apply(lambda r: "||".join(r.to_numpy()), axis=1).to_numpy()
    else:
        grp = obs[group_key].astype(str).to_numpy()
    val_mask = np.zeros(n, dtype=bool)
    idx = np.arange(n)
    for g in np.unique(grp):
        gi = idx[grp == g]
        if len(gi) < 2:
            continue
        k = max(1, min(int(math.ceil(val_frac * len(gi))), len(gi) - 1))  # >=1 in val, >=1 in train
        val_mask[rng.choice(gi, size=k, replace=False)] = True
    if not val_mask.any():  # degenerate: nothing stratifiable -> random slice (keep >=1 in train)
        k = max(1, min(int(math.ceil(val_frac * n)), n - 1))
        val_mask[rng.choice(idx, size=k, replace=False)] = True
    return adata[~val_mask].copy(), adata[val_mask].copy()


def _make_native_model(model_name, dataset, device, precision, extra):
    key = str(model_name).lower()
    if key not in _MODELS:
        sys.exit(f"train_scpert_native: unknown model_name '{model_name}' "
                 f"(expected one of {sorted(_MODELS)})")
    model = _MODELS[key].for_dataset(dataset, device=device, precision=precision)
    # Apply optional hyperparameter overrides from the task. NN baselines store hp as direct
    # attributes; GEARS keeps them in a `p` dict — support both, preserving the original type.
    for k in _OVERRIDE_KEYS:
        if k not in extra or extra[k] is None:
            continue
        v = extra[k]
        if hasattr(model, k):
            cur = getattr(model, k)
            setattr(model, k, int(v) if isinstance(cur, int) else (float(v) if isinstance(cur, float) else v))
        elif isinstance(getattr(model, "p", None), dict) and k in model.p:
            cur = model.p[k]
            model.p[k] = int(v) if isinstance(cur, int) else (float(v) if isinstance(cur, float) else v)
    return model


_FEAT_FIT_ONLY = ("X", "pert_all", "cov_all", "covtup_all", "pidx", "is_ctrl")


def _detach_for_pickle(model):
    """Make model.pkl device-neutral AND compact.

    (1) Move the trained net to CPU and drop the GradScaler (may hold a CUDA tensor; unused by
        predict) so the pickle carries no device-pinned tensors — the model's __setstate__ re-homes
        the net to the eval process's GPU on unpickle (plain pickle has no map_location).
    (2) Null the NN featurizer's fit-only per-cell arrays. predict_delta only reads the control
        matrices (feat.control_X — an independent copy of the control rows, made at fit time),
        control means, and the label vocab; the full dense train matrix feat.X and the per-cell
        pert/cov encodings are dead weight after fit (feat.X alone is ~14 GB for jiang24). Verified:
        nulling these leaves eval metrics unchanged. GEARS has no `feat` and keeps its own state."""
    try:
        if getattr(model, "net", None) is not None:
            model.net.to("cpu")
        model.device = "cpu"
        if hasattr(model, "_scaler"):
            model._scaler = None
        feat = getattr(model, "feat", None)  # NN family only; GEARS has no featurizer
        if feat is not None:
            for attr in _FEAT_FIT_ONLY:
                if hasattr(feat, attr):
                    setattr(feat, attr, None)
    except Exception as e:  # never let a pickle-prep hiccup lose a completed fit
        print(f"train_scpert_native: warning — pickle-prep (CPU-move / featurizer trim) failed: {e}",
              file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_json", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    with open(args.config_json) as f:
        cfg = json.load(f)
    extra = cfg.get("extra") or {}
    name = extra.get("dataset_name")
    model_name = extra.get("model_name")
    if not name:
        sys.exit("train_scpert_native: extra.dataset_name is required")
    if not model_name:
        sys.exit("train_scpert_native: extra.model_name is required (cpa|latent|sams|biolord|gears)")

    tcfg = task_config(name)  # {task, group_key, covariate_keys}
    adata = ad.read_h5ad(_find_h5ad(cfg["data_path"]))
    os.makedirs(args.output_dir, exist_ok=True)

    val_frac = float(extra.get("val_frac", 0.1))
    seed = int(extra.get("seed", 245))
    precision = str(extra.get("precision", "auto"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_adata, val_adata = _manufacture_val_split(
        adata, tcfg["group_key"], tcfg["covariate_keys"], val_frac=val_frac, seed=seed)

    model = _make_native_model(model_name, name, device, precision, extra)
    task = PerturbationTask(group_key=tcfg["group_key"], covariate_keys=tcfg["covariate_keys"])
    task.fit(model, train_adata, adata_val=val_adata)

    _detach_for_pickle(model)
    with open(os.path.join(args.output_dir, "model.pkl"), "wb") as f:
        pickle.dump({"model": model, "task_config": tcfg, "dataset_name": name}, f)
    print(f"train_scpert_native: fit {model_name} on {train_adata.n_obs} train + "
          f"{val_adata.n_obs} val cells x {adata.n_vars} genes ({name}) -> model.pkl")


if __name__ == "__main__":
    main()
