#!/usr/bin/env python3
"""Attach raw counts from the full AnnData to the harmonized object."""
from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import site
import sys

_USER_SITE = os.path.expanduser("~/.local/lib/python3.10/site-packages")
try:
    _SITE_PACKAGES = set(site.getsitepackages())
except AttributeError:
    _SITE_PACKAGES = set()
if os.path.isdir(_USER_SITE):
    if _USER_SITE not in sys.path:
        sys.path.insert(0, _USER_SITE)
    if _USER_SITE not in _SITE_PACKAGES:
        site.addsitedir(_USER_SITE)

import anndata as ad  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Attach raw counts from the original AnnData to the harmonized object "
            "without changing the existing metadata."
        )
    )
    parser.add_argument(
        "--harmony",
        default="Spatial3/combined_high_quality_harmony_with_merged.h5ad",
        help="Path to the harmonized AnnData (authoritative metadata).",
    )
    parser.add_argument(
        "--raw",
        default="Spatial3/combined_high_quality3.h5ad",
        help="Path to the AnnData containing raw counts.",
    )
    parser.add_argument(
        "--output",
        default="Spatial3/combined_high_quality_harmony_with_counts.h5ad",
        help="Destination for the harmonized AnnData with counts attached.",
    )
    parser.add_argument(
        "--cluster-key",
        default="cluster_merged",
        help="obs column used to verify labels remain unchanged.",
    )
    parser.add_argument(
        "--prefer-layer",
        default="counts",
        help="Layer name in the raw AnnData to pull counts from (if it exists).",
    )
    return parser.parse_args()


def load_sparse_matrix(h5_path: pathlib.Path, dataset_path: str) -> sparse.csr_matrix:
    """Load a CSR matrix (data/indices/indptr) from an h5ad dataset."""
    with h5py.File(h5_path, "r") as handle:
        if dataset_path not in handle:
            raise KeyError(f"Dataset '{dataset_path}' not present in {h5_path}")
        group = handle[dataset_path]
        if group.attrs.get("encoding-type") != "csr_matrix":
            raise ValueError(
                f"{dataset_path} does not store a CSR matrix "
                f"(found {group.attrs.get('encoding-type')})"
            )
        data = group["data"][()]
        indices = group["indices"][()]
        indptr = group["indptr"][()]
        shape = tuple(int(x) for x in group.attrs["shape"])
    return sparse.csr_matrix((data, indices, indptr), shape=shape)


def resolve_counts_dataset(
    h5_path: pathlib.Path, prefer_layer: str | None
) -> str:
    """Prefer layers/<prefer_layer>, fall back to raw/X, then X."""
    with h5py.File(h5_path, "r") as handle:
        if prefer_layer and "layers" in handle:
            layer_key = f"layers/{prefer_layer}"
            if layer_key in handle:
                return layer_key
        if "raw" in handle and "X" in handle["raw"]:
            return "raw/X"
        return "X"


def main() -> None:
    args = parse_args()
    harmony_path = pathlib.Path(args.harmony)
    raw_path = pathlib.Path(args.raw)
    output_path = pathlib.Path(args.output)

    if not harmony_path.exists():
        raise FileNotFoundError(f"Harmonized AnnData not found: {harmony_path}")
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw AnnData not found: {raw_path}")

    adata = ad.read_h5ad(harmony_path)
    if args.cluster_key not in adata.obs:
        raise KeyError(
            f"'{args.cluster_key}' missing from harmonized obs. "
            f"Available columns: {list(adata.obs.columns)}"
        )
    before_counts = (
        adata.obs[args.cluster_key].astype(str).value_counts().sort_index()
    )

    raw_backed = ad.read_h5ad(raw_path, backed="r")
    raw_obs = pd.Index(raw_backed.obs_names.to_numpy())
    raw_var = pd.Index(raw_backed.var_names.to_numpy())

    overlapping_cells = pd.Index(adata.obs_names).intersection(raw_obs)
    overlapping_genes = pd.Index(adata.var_names).intersection(raw_var)
    print(
        f"Overlapping cells: {len(overlapping_cells)} / {adata.n_obs} "
        f"(raw total {raw_obs.size})"
    )
    print(
        f"Overlapping genes: {len(overlapping_genes)} / {adata.n_vars} "
        f"(raw total {raw_var.size})"
    )
    if len(overlapping_cells) != adata.n_obs:
        missing = pd.Index(adata.obs_names).difference(raw_obs)
        raise ValueError(
            f"{len(missing)} cells from the harmonized object are missing in the raw "
            f"counts file (examples: {list(missing[:5])})."
        )
    if len(overlapping_genes) != adata.n_vars:
        missing = pd.Index(adata.var_names).difference(raw_var)
        raise ValueError(
            f"{len(missing)} genes from the harmonized object are missing in the raw "
            f"counts file (examples: {list(missing[:5])})."
        )

    obs_indexer = raw_obs.get_indexer(adata.obs_names)
    var_indexer = raw_var.get_indexer(adata.var_names)
    if np.any(obs_indexer < 0) or np.any(var_indexer < 0):
        raise AssertionError("Indexer contains -1 despite overlap checks.")

    dataset_path = resolve_counts_dataset(raw_path, args.prefer_layer)
    print(f"Reading counts from '{dataset_path}' inside {raw_path.name}")
    counts_matrix = load_sparse_matrix(raw_path, dataset_path)

    counts_subset = counts_matrix[obs_indexer, :]
    counts_subset = counts_subset[:, var_indexer]
    counts_subset = counts_subset.tocsr()
    adata.layers["counts"] = counts_subset

    if adata.layers["counts"].shape != (adata.n_obs, adata.n_vars):
        raise ValueError(
            "counts layer shape mismatch: "
            f"{adata.layers['counts'].shape} vs {(adata.n_obs, adata.n_vars)}"
        )

    is_sparse = sparse.issparse(adata.layers["counts"])
    dtype = adata.layers["counts"].dtype
    print(
        f"counts layer attached with shape {adata.layers['counts'].shape}, "
        f"sparse={is_sparse}, dtype={dtype}"
    )

    after_counts = (
        adata.obs[args.cluster_key].astype(str).value_counts().sort_index()
    )
    before_hash = hashlib.sha256(before_counts.to_json().encode()).hexdigest()
    after_hash = hashlib.sha256(after_counts.to_json().encode()).hexdigest()
    if not before_counts.equals(after_counts):
        raise RuntimeError(
            "Cluster counts changed after attaching raw counts; "
            f"before hash {before_hash}, after hash {after_hash}"
        )
    print(
        f"cluster_merged value_counts unchanged "
        f"(hash={before_hash}, rows={before_counts.sum()})"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write(output_path)
    print(f"Saved harmonized AnnData with counts to {output_path}")

    raw_backed.file.close()


if __name__ == "__main__":
    main()
