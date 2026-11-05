#!/usr/bin/env python
"""Build the four canonical cell-type annotation benchmark files.

The builders intentionally start from publisher-supplied files, retain the
full fixed feature axes, and create sparse AnnData matrices without ever
materialising a filtered dense copy of a source matrix.  Split rules are
dataset-specific and deterministic.  Cross-protocol feature axes may use a
fixed, label-free structural intersection so matrices align; every fitted
feature statistic and ranking uses training rows only.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
import hashlib
import os
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .configs import DATASETS, get_config
from .download import (
    ARCHIVE_MD5,
    ARCHIVE_URL,
    COMPACT_ARCHIVE_MD5,
    COMPACT_RECORD_URL,
    PANCREAS_ATLAS_FILENAME,
    PANCREAS_ATLAS_MD5,
    PANCREAS_ATLAS_RECORD_URL,
    PANCREAS_ATLAS_SHA256,
    PBMC_PROTOCOL_KEYS,
    download_pancreas_atlas,
    download_pbmc_crossprotocol,
)
from .load import task_config
from .validate import validate_adata


CELL_ONTOLOGY_RELEASE = "v2026-03-26"
CELL_ONTOLOGY_SOURCE = (
    "https://github.com/obophenotype/cell-ontology/releases/tag/v2026-03-26"
)
ONTOLOGY_MAPPING_VERSION = "manual-cl-mapping-v2"


DATA_DIR = Path(__file__).resolve().parent
SOURCE_DIR = DATA_DIR / "source"
DEFAULT_COMPACT_ARCHIVE = DATA_DIR.parents[1] / ".downloads" / "annotation_datasets_7922657.zip"
N_HVG = 2_000

PANCREAS_ATLAS_SHAPE = (16_382, 19_093)
PANCREAS_TECHNOLOGIES = {
    # scIB 'tech' -> originating study, sequencing technology, fixed split.
    # Whole technologies move together, so train shares no donor, study, or
    # chemistry with either evaluation split.
    "inDrop1": ("Baron", "inDrop", "train"),
    "inDrop2": ("Baron", "inDrop", "train"),
    "inDrop3": ("Baron", "inDrop", "train"),
    "inDrop4": ("Baron", "inDrop", "train"),
    "celseq2": ("Muraro", "CEL-Seq2", "val"),
    "fluidigmc1": ("Lawlor", "Fluidigm C1", "val"),
    "celseq": ("Grun", "CEL-Seq", "test"),
    "smartseq2": ("Segerstolpe", "SMART-Seq2", "test"),
    "smarter": ("Xin", "SMARTer", "test"),
}
# A label enters the scored space only when the fixed split can actually score
# it. Below these floors a class contributes a structural zero (or a two-cell
# coin flip) to macro F1 rather than curation headroom.
PANCREAS_MIN_TRAIN_CELLS = 10
PANCREAS_MIN_EVALUATION_CELLS = 5

# The publisher's own rejection design, from
# 'Rejection/Unseen populations/Statistics.xlsx' sheet 1: each row names a
# held-out test population and the size it must have. Membership is derived
# from the labels and checked against these sizes on every build.
PBMC_REJECTION_POPULATIONS = {
    "T cells": (
        (
            "CD4+ T Helper2",
            "CD4+/CD25 T Reg",
            "CD4+/CD45RA+/CD25- Naive T",
            "CD4+/CD45RO+ Memory",
            "CD8+ Cytotoxic T",
            "CD8+/CD45RA+ Naive Cytotoxic",
        ),
        5_310,
    ),
    "CD4+ T cells": (
        (
            "CD4+ T Helper2",
            "CD4+/CD25 T Reg",
            "CD4+/CD45RA+/CD25- Naive T",
            "CD4+/CD45RO+ Memory",
        ),
        1_235,
    ),
    "CD4+/CD45RO+ Memory": (("CD4+/CD45RO+ Memory",), 337),
}
# Chosen by measurement over all three populations; see DATASETS.md for the
# comparison table. All three detect unknowns above chance, but 'CD4+ T cells'
# has by far the largest AUPR margin over its no-skill baseline, a prevalence
# near 0.5 so both ranking metrics stay informative, and the largest surviving
# known-class space.
PBMC_REJECTION_VARIANT = "CD4+ T cells"

PBMC_SHARED_LABELS = {
    "B cell",
    "CD14+ monocyte",
    "CD4+ T cell",
    "Cytotoxic T cell",
    "Megakaryocyte",
}
PBMC_PROTOCOL_NAMES = {
    "v2": "10x Chromium v2",
    "v3": "10x Chromium v3",
    "id": "inDrops",
    "dr": "Drop-seq",
    "sw": "Seq-Well",
}
PBMC_PROTOCOL_SPLITS = {
    "v2": "train",
    "v3": "train",
    "id": "val",
    "dr": "test",
    "sw": "test",
}


def _read_labels(path: Path) -> np.ndarray:
    frame = pd.read_csv(path)
    if frame.shape[1] != 1:
        raise ValueError(f"expected a one-column label file, got {frame.shape[1]}: {path}")
    if frame.iloc[:, 0].isna().any():
        raise ValueError(f"missing labels in {path}")
    labels = frame.iloc[:, 0].astype(str).to_numpy()
    return labels


def _header(path: Path) -> list[str]:
    return pd.read_csv(path, nrows=0, index_col=0).columns.astype(str).tolist()


def _read_count_matrix(
    path: Path,
    *,
    features: Sequence[str] | None = None,
    row_mask: np.ndarray | None = None,
    chunksize: int = 256,
    require_integer: bool = True,
) -> tuple[sparse.csr_matrix, list[str], list[str]]:
    """Stream a cell-by-gene CSV (optionally zipped) into sparse CSR.

    ``require_integer`` is deliberately explicit.  Several historical
    benchmark READMEs use "counts" loosely even when one constituent source
    contains library-scaled fractional values.
    """

    available = _header(path)
    selected = available if features is None else list(features)
    missing = set(selected).difference(available)
    if missing:
        preview = ", ".join(sorted(missing)[:5])
        raise ValueError(f"{path} lacks {len(missing)} requested genes (e.g. {preview})")

    # A callable retains the unnamed row-id field and avoids parsing thousands
    # of columns that will be discarded in the cross-protocol intersection.
    usecols: Any = None
    if features is not None:
        keep = set(selected)
        usecols = lambda name: name.startswith("Unnamed:") or name == "" or name in keep

    blocks: list[sparse.csr_matrix] = []
    barcodes: list[str] = []
    offset = 0
    reader = pd.read_csv(
        path,
        index_col=0,
        # A scalar dtype is also applied to the row-id column by pandas.  An
        # explicit mapping keeps barcodes as strings and numeric columns small.
        dtype={gene: np.float32 for gene in selected},
        chunksize=chunksize,
        usecols=usecols,
    )
    for frame in reader:
        if features is not None:
            frame = frame.loc[:, selected]
        values = frame.to_numpy(dtype=np.float32, copy=False)
        if not np.isfinite(values).all() or np.min(values, initial=0) < 0:
            raise ValueError(f"non-finite or negative expression in {path}")
        rounded = np.rint(values)
        if require_integer and not np.allclose(values, rounded, atol=1e-5):
            raise ValueError(
                f"{path} is not raw integer UMI counts; refusing to label it as counts"
            )
        keep_rows = np.ones(len(frame), dtype=bool)
        if row_mask is not None:
            keep_rows = np.asarray(row_mask[offset : offset + len(frame)], dtype=bool)
        if keep_rows.any():
            payload = (
                rounded[keep_rows].astype(np.int32, copy=False)
                if require_integer
                else values[keep_rows].astype(np.float32, copy=False)
            )
            blocks.append(sparse.csr_matrix(payload))
            barcodes.extend(frame.index.astype(str).to_numpy()[keep_rows].tolist())
        offset += len(frame)

    if row_mask is not None and offset != len(row_mask):
        raise ValueError(f"row mask length {len(row_mask)} != source rows {offset} for {path}")
    matrix = sparse.vstack(
        blocks,
        format="csr",
        dtype=np.int32 if require_integer else np.float32,
    )
    matrix.eliminate_zeros()
    return matrix, barcodes, selected


def _normalize_cp10k(counts: sparse.csr_matrix) -> sparse.csr_matrix:
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    scale = np.divide(10_000.0, totals, out=np.zeros_like(totals), where=totals > 0)
    normalized = counts.astype(np.float32, copy=True)
    normalized.data *= np.repeat(scale.astype(np.float32), np.diff(normalized.indptr))
    np.log1p(normalized.data, out=normalized.data)
    return normalized


def _stable_order(values: Iterable[str], salt: str) -> np.ndarray:
    hashes = [
        hashlib.sha256(f"{salt}\0{value}".encode("utf-8")).digest()
        for value in values
    ]
    return np.argsort(np.asarray(hashes, dtype="|S32"), kind="stable")


def _stratified_fraction_split(
    labels: Sequence[str],
    ids: Sequence[str],
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> np.ndarray:
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("split fractions must sum to one")
    labels = np.asarray(labels, dtype=str)
    ids = np.asarray(ids, dtype=str)
    result = np.empty(len(labels), dtype=object)
    for label in sorted(set(labels)):
        positions = np.flatnonzero(labels == label)
        order = _stable_order(ids[positions], f"split:{label}")
        positions = positions[order]
        n_train = int(np.floor(len(positions) * fractions[0]))
        n_val = int(np.floor(len(positions) * fractions[1]))
        result[positions[:n_train]] = "train"
        result[positions[n_train : n_train + n_val]] = "val"
        result[positions[n_train + n_val :]] = "test"
    return result.astype(str)


PANCREAS_COARSE_LABELS = {
    "acinar": "pancreatic acinar cell",
    "activated_stellate": "pancreatic stellate cell",
    "alpha": "pancreatic endocrine cell",
    "beta": "pancreatic endocrine cell",
    "delta": "pancreatic endocrine cell",
    "ductal": "pancreatic ductal cell",
    "endothelial": "endothelial cell",
    "epsilon": "pancreatic endocrine cell",
    "gamma": "pancreatic endocrine cell",
    "macrophage": "macrophage",
    "mast": "mast cell",
    "quiescent_stellate": "pancreatic stellate cell",
    "schwann": "Schwann cell",
    "t_cell": "T cell",
}
PANCREAS_ONTOLOGY_IDS = {
    "acinar": "CL:0002064",
    # 'activated' and 'quiescent' name transcriptional states of one Cell
    # Ontology class, not two classes; the state stays in cell_type_original.
    "activated_stellate": "CL:0002410",
    "quiescent_stellate": "CL:0002410",
    "alpha": "CL:0000171",
    "beta": "CL:0000169",
    "delta": "CL:0000173",
    "ductal": "CL:0002079",
    "endothelial": "CL:0000115",
    "epsilon": "CL:0005019",
    "gamma": "CL:0002275",
    "macrophage": "CL:0000235",
    "mast": "CL:0000097",
    "schwann": "CL:0002573",
    "t_cell": "CL:0000084",
}


def _coarse_label(label: str) -> str:
    if label in PANCREAS_COARSE_LABELS:
        return PANCREAS_COARSE_LABELS[label]
    lower = label.lower()
    if "megakaryocyte" in lower:
        return "megakaryocyte"
    if "dendritic" in lower:
        return "dendritic cell"
    if "monocyte" in lower or "mono" in lower:
        return "monocyte"
    if "nk" in lower or "natural killer" in lower:
        return "natural killer cell"
    if "b cell" in lower or "cd19" in lower:
        return "B cell"
    if "t cell" in lower or "cd4" in lower or "cd8" in lower:
        return "T cell"
    if "cd34" in lower:
        return "hematopoietic progenitor cell"
    return label


def _ontology_id(label: str) -> str:
    if label in PANCREAS_ONTOLOGY_IDS:
        return PANCREAS_ONTOLOGY_IDS[label]
    # CD34 positivity spans stem/progenitor states; do not collapse it to the
    # narrower hematopoietic stem-cell class without source-level evidence.
    if label == "CD34+":
        return "not_mapped"
    exact = {
        "B cell": "CL:0000236",
        "CD14+ monocyte": "CL:0000576",
        "Megakaryocyte": "CL:0000556",
    }
    if label in exact:
        return exact[label]
    coarse = _coarse_label(label)
    return {
        "T cell": "CL:0000084",
        "B cell": "CL:0000236",
        "monocyte": "CL:0000576",
        "natural killer cell": "CL:0000623",
        "dendritic cell": "CL:0000451",
        "megakaryocyte": "CL:0000556",
    }.get(coarse, "not_mapped")


def _assemble(
    name: str,
    counts: sparse.csr_matrix,
    features: Sequence[str],
    barcodes: Sequence[str],
    labels_original: Sequence[str],
    split: Sequence[str],
    study: Sequence[str],
    protocol: Sequence[str],
    batch: Sequence[str],
    donor: Sequence[str],
    *,
    source_index: Sequence[str],
    source_files: Sequence[str],
    split_source: str,
    source_record: str,
    source_checksum: str,
    unknown_mask: Sequence[bool] | None = None,
    n_sources: int | None = None,
    raw_integer_counts: bool = True,
    extra_schema: dict[str, Any] | None = None,
) -> ad.AnnData:
    n = counts.shape[0]
    arrays = [barcodes, labels_original, split, study, protocol, batch, donor, source_index]
    if any(len(values) != n for values in arrays):
        raise ValueError("metadata and count row lengths differ")
    labels_original = np.asarray(labels_original, dtype=str)
    unknown = np.zeros(n, dtype=bool) if unknown_mask is None else np.asarray(unknown_mask, dtype=bool)
    labels = labels_original.copy()
    labels[unknown] = get_config(name).unknown_label
    evaluation = labels.copy()

    totals_raw = np.asarray(counts.sum(axis=1)).ravel()
    totals = (
        totals_raw.astype(np.int64)
        if raw_integer_counts
        else totals_raw.astype(np.float64)
    )
    detected = counts.getnnz(axis=1).astype(np.int32)
    # Matrices exported from R carry `make.names` symbols, so 'MT-CO1' arrives
    # as 'MT.CO1'. Testing the 'MT-' prefix alone matched nothing and made
    # percent_mito identically 0.0 for every cell of both PBMC datasets.
    canonical_genes = np.char.replace(
        np.char.upper(np.asarray(features, dtype=str)), ".", "-"
    )
    mito = np.char.startswith(canonical_genes, "MT-")
    ribo = np.char.startswith(canonical_genes, "RPS") | np.char.startswith(
        canonical_genes, "RPL"
    )

    def fraction(mask: np.ndarray) -> np.ndarray:
        numerator = np.asarray(counts[:, mask].sum(axis=1)).ravel() if mask.any() else np.zeros(n)
        return np.divide(numerator, totals, out=np.zeros(n, dtype=float), where=totals > 0) * 100.0

    prefixed_barcodes = [f"{name}:{value}" for value in barcodes]
    if len(set(prefixed_barcodes)) != len(prefixed_barcodes):
        # Some publisher matrices reuse barcodes. The source index makes the
        # canonical observation id unique without destroying the original id.
        prefixed_barcodes = [f"{name}:{value}:{i}" for i, value in enumerate(barcodes)]
    obs = pd.DataFrame(
        {
            "cell_type": labels,
            "cell_type_original": labels_original,
            "evaluation_label": evaluation,
            "cell_type_coarse": [_coarse_label(value) for value in labels_original],
            "cell_ontology_id": [_ontology_id(value) for value in labels_original],
            "is_unknown": unknown,
            "study": np.asarray(study, dtype=str),
            "protocol": np.asarray(protocol, dtype=str),
            "batch": np.asarray(batch, dtype=str),
            "donor": np.asarray(donor, dtype=str),
            "split": np.asarray(split, dtype=str),
            "ncounts": totals,
            "ngenes": detected,
            "percent_mito": fraction(mito).astype(np.float32),
            "percent_ribo": fraction(ribo).astype(np.float32),
            "label_confidence": np.ones(n, dtype=np.float32),
            "source_index": np.asarray(source_index, dtype=str),
            "source_barcode": np.asarray(barcodes, dtype=str),
        },
        index=pd.Index(prefixed_barcodes, name="cell_barcode"),
    )
    for column in (
        "cell_type",
        "cell_type_original",
        "evaluation_label",
        "cell_type_coarse",
        "cell_ontology_id",
        "study",
        "protocol",
        "batch",
        "donor",
        "split",
    ):
        obs[column] = obs[column].astype("category")

    normalized = _normalize_cp10k(counts)
    train = obs["split"].astype(str).to_numpy() == "train"
    train_x = normalized[train]
    mean = np.asarray(train_x.mean(axis=0)).ravel()
    second = np.asarray(train_x.power(2).mean(axis=0)).ravel()
    variance = np.maximum(second - mean**2, 0)
    dispersion = np.divide(variance, mean, out=np.zeros_like(variance), where=mean > 0)
    hvg = np.zeros(counts.shape[1], dtype=bool)
    n_hvg = min(N_HVG, counts.shape[1], int(np.count_nonzero(mean)))
    if n_hvg:
        ranking_score = dispersion.copy()
        ranking_score[mean <= 0] = -np.inf
        # Primary key: descending score. Secondary key: ascending gene name.
        # This avoids argpartition's unspecified choice at tied cutoffs.
        order = np.lexsort((np.asarray(features, dtype=str), -ranking_score))
        hvg[order[:n_hvg]] = True

    if n_sources is None:
        n_sources = len(set(study))
    train_counts = counts[train]
    source_presence = np.zeros(counts.shape[1], dtype=np.int16)
    # n_sources counts the dataset's own group axis, whatever it is; hardcoding
    # study/protocol here silently produced the wrong statistic for any dataset
    # grouped on another column.
    group_axes = {"study": study, "protocol": protocol, "batch": batch, "donor": donor}
    source_values = np.asarray(group_axes[get_config(name).group_key], dtype=str)[train]
    for source in sorted(set(source_values)):
        source_presence += (
            train_counts[source_values == source].getnnz(axis=0) > 0
        ).astype(np.int16)
    var = pd.DataFrame(
        {
            "ncounts": (
                np.asarray(train_counts.sum(axis=0)).ravel().astype(np.int64)
                if raw_integer_counts
                else np.asarray(train_counts.sum(axis=0)).ravel().astype(np.float64)
            ),
            "ncells": train_counts.getnnz(axis=0).astype(np.int32),
            "highly_variable": hvg,
            "n_sources": source_presence,
        },
        index=pd.Index(np.asarray(features, dtype=str), name="gene_symbol"),
    )
    authoritative_layer = "counts" if raw_integer_counts else "source_expression"
    adata = ad.AnnData(
        X=normalized,
        obs=obs,
        var=var,
        layers={authoritative_layer: counts},
    )
    split_counts = {str(k): int(v) for k, v in obs["split"].value_counts().items()}
    schema: dict[str, Any] = {
        "format_version": "1.0.0",
        "dataset_name": name,
        "task_type": get_config(name).task_type,
        "authoritative_layer": authoritative_layer,
        "raw_integer_counts": bool(raw_integer_counts),
        "X_representation": "log1p(CP10k)",
        "normalization_target_sum": 10_000,
        "feature_names": list(map(str, features)),
        "feature_selection": (
            "full source axis; all var statistics and highly_variable fit on "
            "train only; HVG ties broken by ascending gene name"
        ),
        "var_statistics_scope": "train_only",
        "ontology_name": "Cell Ontology",
        "ontology_release": CELL_ONTOLOGY_RELEASE,
        "ontology_source": CELL_ONTOLOGY_SOURCE,
        "ontology_mapping_version": ONTOLOGY_MAPPING_VERSION,
        "n_highly_variable": int(hvg.sum()),
        "split_source": split_source,
        "split_counts": split_counts,
        "source_files": list(source_files),
        "source_record": source_record,
        "source_checksum": source_checksum,
        "source_matrix_orientation": "cells_by_genes",
        "source_value_validation": (
            "finite, nonnegative, integer checked during streaming import"
            if raw_integer_counts
            else "finite and nonnegative checked; fractional publisher values preserved"
        ),
        "n_sources": int(n_sources),
    }
    if extra_schema:
        schema.update(extra_schema)
    adata.uns["schema"] = schema
    adata.uns["task_config"] = task_config(name)
    adata.uns["licenses"] = {
        "dataset": "CC BY 4.0",
        "code": "MIT",
    }
    return adata


def _pancreas_scored_labels(
    labels: np.ndarray, split: np.ndarray
) -> tuple[list[str], dict[str, str]]:
    """Split the atlas label space into scored labels and documented exclusions."""

    table = pd.crosstab(labels, split)
    scored: list[str] = []
    excluded: dict[str, str] = {}
    for label in sorted(table.index):
        support = {
            subset: int(table.loc[label, subset]) if subset in table.columns else 0
            for subset in ("train", "val", "test")
        }
        if support["train"] < PANCREAS_MIN_TRAIN_CELLS:
            excluded[label] = (
                f"train support {support['train']} < {PANCREAS_MIN_TRAIN_CELLS}"
            )
        elif min(support["val"], support["test"]) < PANCREAS_MIN_EVALUATION_CELLS:
            excluded[label] = (
                f"val/test support {support['val']}/{support['test']} < "
                f"{PANCREAS_MIN_EVALUATION_CELLS}"
            )
        else:
            scored.append(label)
    return scored, excluded


def _sparsify_rows(
    dense: np.ndarray, keep: np.ndarray, *, block_size: int = 2_048
) -> sparse.csr_matrix:
    """Sparsify selected rows of a dense source matrix block by block.

    The atlas ships a dense 16,382 x 19,093 float32 layer; materialising a
    filtered dense copy of it doubles peak memory for no benefit.
    """

    blocks: list[sparse.csr_matrix] = []
    for start in range(0, dense.shape[0], block_size):
        block = np.asarray(dense[start : start + block_size], dtype=np.float32)
        if not np.isfinite(block).all() or block.min(initial=0.0) < 0:
            raise ValueError(f"non-finite or negative expression at row {start}")
        selected = block[keep[start : start + block_size]]
        if len(selected):
            blocks.append(sparse.csr_matrix(selected))
    matrix = sparse.vstack(blocks, format="csr", dtype=np.float32)
    matrix.eliminate_zeros()
    return matrix


def build_pancreas_crosstech(source_dir: Path) -> ad.AnnData:
    path = source_dir / "pancreas" / PANCREAS_ATLAS_FILENAME
    source = ad.read_h5ad(path)
    if source.shape != PANCREAS_ATLAS_SHAPE:
        raise ValueError(f"unexpected pancreas atlas dimensions: {source.shape}")
    technology = source.obs["tech"].astype(str).to_numpy()
    labels_all = source.obs["celltype"].astype(str).to_numpy()
    unmapped = sorted(set(technology).difference(PANCREAS_TECHNOLOGIES))
    if unmapped:
        raise ValueError(f"unmapped pancreas technologies: {unmapped}")
    split_all = np.asarray(
        [PANCREAS_TECHNOLOGIES[value][2] for value in technology], dtype=str
    )
    scored, excluded = _pancreas_scored_labels(labels_all, split_all)
    keep = np.isin(labels_all, scored)

    counts = _sparsify_rows(source.layers["counts"], keep)
    features = np.asarray(source.var_names, dtype=str)
    barcodes = np.asarray(source.obs_names, dtype=str)[keep]
    positions = np.flatnonzero(keep)
    technology = technology[keep]
    labels = labels_all[keep]
    study = np.asarray([PANCREAS_TECHNOLOGIES[value][0] for value in technology])
    protocol = np.asarray([PANCREAS_TECHNOLOGIES[value][1] for value in technology])
    return _assemble(
        "pancreas_crosstech",
        counts,
        features,
        barcodes,
        labels,
        split_all[keep],
        study,
        protocol,
        technology,
        np.full(len(labels), "not_available"),
        source_index=[f"pancreas:{i}" for i in positions],
        source_files=[PANCREAS_ATLAS_FILENAME],
        split_source=(
            "Whole scIB 'tech' batches; train=Baron inDrop1-4, val=Muraro "
            "CEL-Seq2 + Lawlor Fluidigm C1, test=Grun CEL-Seq + Segerstolpe "
            "SMART-Seq2 + Xin SMARTer"
        ),
        source_record=PANCREAS_ATLAS_RECORD_URL,
        source_checksum=f"md5:{PANCREAS_ATLAS_MD5};sha256:{PANCREAS_ATLAS_SHA256}",
        n_sources=len(PANCREAS_TECHNOLOGIES),
        raw_integer_counts=False,
        extra_schema={
            "shared_labels": scored,
            "excluded_labels": excluded,
            "scored_label_rule": (
                f"at least {PANCREAS_MIN_TRAIN_CELLS} training cells and "
                f"{PANCREAS_MIN_EVALUATION_CELLS} cells in each of val and test"
            ),
            "technology_split_map": {
                key: value[2] for key, value in PANCREAS_TECHNOLOGIES.items()
            },
            "underlying_studies": {
                "Baron": "GSE84133 (inDrop1-4)",
                "Muraro": "GSE85241 (CEL-Seq2)",
                "Grun": "GSE81076 (CEL-Seq)",
                "Lawlor": "GSE86469 (Fluidigm C1)",
                "Segerstolpe": "E-MTAB-5061 (SMART-Seq2)",
                "Xin": "GSE81608 (SMARTer)",
            },
            "source_value_semantics": (
                "scIB 'counts' layer; the Grun, Muraro, Lawlor and Xin blocks "
                "hold fractional transcript or RPKM-scaled values, so this file "
                "does not claim raw integer counts"
            ),
        },
    )


def _rejection_population(labels: np.ndarray, variant: str) -> np.ndarray:
    """Return the publisher's held-out population, checked against its size.

    Statistics.xlsx reports only a name and a size per rejection experiment,
    so membership is reconstructed from the labels and then confirmed against
    the reported size.  A mismatch means the label file is not the one the
    publisher described, and the build must not proceed.
    """

    masks: dict[str, np.ndarray] = {}
    for name, (population, expected) in PBMC_REJECTION_POPULATIONS.items():
        mask = np.isin(labels, list(population))
        if int(mask.sum()) != expected:
            raise ValueError(
                f"rejection population {name!r} covers {int(mask.sum())} cells; "
                f"Statistics.xlsx reports {expected}"
            )
        masks[name] = mask
    return masks[variant]


def build_pbmc_open_set(source_dir: Path) -> ad.AnnData:
    root = source_dir / "pbmc_open_set"
    matrix_path = root / "Rejection_data.csv"
    labels = _read_labels(root / "Rejection_Labels.csv")
    counts, barcodes, features = _read_count_matrix(matrix_path)
    if counts.shape[0] != 7_331 or len(labels) != counts.shape[0]:
        raise ValueError(f"unexpected PBMC open-set dimensions: {counts.shape}, {len(labels)} labels")
    unknown = _rejection_population(labels, PBMC_REJECTION_VARIANT)
    split = np.full(len(labels), "test", dtype=object)
    known_positions = np.flatnonzero(~unknown)
    split[known_positions] = _stratified_fraction_split(
        labels[known_positions], np.asarray(barcodes)[known_positions]
    )
    population, size = PBMC_REJECTION_POPULATIONS[PBMC_REJECTION_VARIANT]
    return _assemble(
        "pbmc_open_set",
        counts,
        features,
        barcodes,
        labels,
        split.astype(str),
        np.full(len(labels), "Zheng 68K PBMC"),
        np.full(len(labels), "10x Chromium"),
        np.full(len(labels), "Zheng 68K PBMC"),
        np.full(len(labels), "not_available"),
        source_index=[f"pbmc_open:{i}" for i in range(len(labels))],
        source_files=[
            "Rejection_data.csv",
            "Rejection_Labels.csv",
            "Rejection_folds.RData",
            "Statistics.xlsx",
            "ReadME.txt",
        ],
        split_source=(
            "Publisher Statistics.xlsx rejection population "
            f"{PBMC_REJECTION_VARIANT!r} ({size:,} cells) is a test-only "
            "unknown; known labels use deterministic per-label 70/15/15 hashing"
        ),
        source_record=ARCHIVE_URL,
        source_checksum=f"md5:{ARCHIVE_MD5}",
        unknown_mask=unknown,
        n_sources=1,
        extra_schema={
            "unknown_source_labels": sorted(population),
            "unknown_evaluation_label": "unknown",
            "open_set_protocol": "confidence rejection",
            "rejection_variant": PBMC_REJECTION_VARIANT,
            "rejection_variant_provenance": (
                "Abdelaal et al. 'Rejection/Unseen populations' Statistics.xlsx, "
                "sheet 1, 'Test set' rows; membership reconstructed from the "
                "publisher labels and verified against the reported size"
            ),
            # A list, not a mapping: two of the publisher's population names
            # contain '/', which HDF5 cannot use as a group key.
            "rejection_variants_available": [
                f"{name}: {expected:,} cells"
                for name, (_, expected) in PBMC_REJECTION_POPULATIONS.items()
            ],
            "known_labels": sorted(set(labels[~unknown])),
        },
    )


def build_pbmc_crossprotocol(source_dir: Path) -> ad.AnnData:
    root = source_dir / "pbmc_crossprotocol"
    matrix_paths = {key: root / f"{key}.csv.zip" for key in PBMC_PROTOCOL_KEYS}
    label_paths = {key: root / f"{key}_label.csv" for key in PBMC_PROTOCOL_KEYS}
    missing = [str(path) for path in (*matrix_paths.values(), *label_paths.values()) if not path.exists()]
    if missing:
        raise FileNotFoundError("missing compact PBMC source files: " + ", ".join(missing))

    headers = {key: _header(path) for key, path in matrix_paths.items()}
    common = set.intersection(*(set(values) for values in headers.values()))
    # Preserve the training source's feature order rather than arbitrary set order.
    features = [gene for gene in headers["v2"] if gene in common]
    if len(features) != 2_191:
        raise ValueError(f"unexpected five-protocol gene intersection: {len(features)}")

    matrices: list[sparse.csr_matrix] = []
    all_barcodes: list[str] = []
    all_labels: list[str] = []
    all_studies: list[str] = []
    all_protocols: list[str] = []
    all_splits: list[str] = []
    all_source_index: list[str] = []
    for key in PBMC_PROTOCOL_KEYS:
        labels = _read_labels(label_paths[key])
        keep = np.isin(labels, sorted(PBMC_SHARED_LABELS))
        matrix, barcodes, observed_features = _read_count_matrix(
            matrix_paths[key], features=features, row_mask=keep
        )
        if observed_features != features or matrix.shape[0] != int(keep.sum()):
            raise ValueError(f"failed feature/row alignment for protocol {key}")
        labels = labels[keep]
        kept_positions = np.flatnonzero(keep)
        matrices.append(matrix)
        all_barcodes.extend([f"{key}:{value}" for value in barcodes])
        all_labels.extend(labels.tolist())
        all_studies.extend(["Ding et al. multi-protocol PBMC"] * len(labels))
        all_protocols.extend([PBMC_PROTOCOL_NAMES[key]] * len(labels))
        all_splits.extend([PBMC_PROTOCOL_SPLITS[key]] * len(labels))
        all_source_index.extend([f"pbmc_{key}:{i}" for i in kept_positions])
    counts = sparse.vstack(matrices, format="csr", dtype=np.int32)
    protocol_values = np.asarray(all_protocols, dtype=str)
    return _assemble(
        "pbmc_crossprotocol",
        counts,
        features,
        all_barcodes,
        all_labels,
        all_splits,
        all_studies,
        all_protocols,
        protocol_values,
        np.full(counts.shape[0], "not_available"),
        source_index=all_source_index,
        source_files=[
            name
            for key in PBMC_PROTOCOL_KEYS
            for name in (f"{key}.csv.zip", f"{key}_label.csv")
        ],
        split_source=(
            "Five labels present in every protocol; train=10x v2+v3, "
            "val=inDrops, test=Drop-seq+Seq-Well"
        ),
        source_record=COMPACT_RECORD_URL,
        source_checksum=f"md5:{COMPACT_ARCHIVE_MD5}",
        n_sources=5,
        extra_schema={
            "shared_labels": sorted(PBMC_SHARED_LABELS),
            "protocol_split_map": {
                PBMC_PROTOCOL_NAMES[key]: PBMC_PROTOCOL_SPLITS[key]
                for key in PBMC_PROTOCOL_KEYS
            },
            "feature_intersection": "strict intersection across all five source matrices",
        },
    )


BUILDERS = {
    "pancreas_crosstech": build_pancreas_crosstech,
    "pbmc_open_set": build_pbmc_open_set,
    "pbmc_crossprotocol": build_pbmc_crossprotocol,
}


def build_dataset(
    name: str,
    *,
    source_dir: Path = SOURCE_DIR,
    output_dir: Path = DATA_DIR,
    force: bool = False,
) -> Path:
    output = output_dir / get_config(name).filename
    if output.exists() and not force:
        print(f"[keep] {output}; pass --force to rebuild")
        validate_adata(ad.read_h5ad(output), name)
        return output
    print(f"[build] {name}")
    adata = BUILDERS[name](source_dir)
    report = validate_adata(adata, name)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    if temporary.exists():
        temporary.unlink()
    try:
        adata.write_h5ad(temporary, compression="gzip")
        os.replace(temporary, output)
    except Exception:
        # A half-written .part must not survive: the next run would delete it
        # anyway, but leaving one behind invites it being mistaken for output.
        temporary.unlink(missing_ok=True)
        raise
    print(f"[written] {output} shape={report['shape']} splits={report['split_counts']}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--compact-archive",
        type=Path,
        default=DEFAULT_COMPACT_ARCHIVE,
        help="verified mtANN Zenodo bundle used for pbmc_crossprotocol",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="fail instead of extracting/downloading missing publisher sources",
    )
    args = parser.parse_args()
    names = list(DATASETS) if args.dataset == "all" else [args.dataset]
    if not args.skip_download:
        if "pancreas_crosstech" in names:
            download_pancreas_atlas(args.source_dir, force=False)
        if "pbmc_crossprotocol" in names:
            download_pbmc_crossprotocol(
                args.source_dir,
                archive_path=args.compact_archive,
                force=False,
            )
    for name in names:
        build_dataset(
            name,
            source_dir=args.source_dir,
            output_dir=args.output_dir,
            force=args.force,
        )


if __name__ == "__main__":
    main()
