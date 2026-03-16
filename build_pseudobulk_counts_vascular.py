#!/usr/bin/env python3
"""Build pseudobulk counts for the vascular subset using Leiden clusters."""
from __future__ import annotations

import argparse
import os
import pathlib
import site
import sys
from typing import Dict, List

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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from scipy import sparse  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Subset the AnnData object to vascular clusters, recluster with Leiden, "
            "and build pseudobulk counts per vascular cluster × species × region."
        )
    )
    parser.add_argument(
        "--adata",
        default="Spatial3/combined_high_quality_harmony_with_counts.h5ad",
        help="Path to the harmonized AnnData with counts layer.",
    )
    parser.add_argument(
        "--subset-column",
        default="cluster_merged",
        help="obs column defining which clusters to keep for the vascular subset.",
    )
    parser.add_argument(
        "--subset-values",
        default="2,4,6",
        help="Comma-separated cluster values within subset-column to retain.",
    )
    parser.add_argument(
        "--neighbors-rep",
        default="X_harmony",
        help="Embedding key to use for sc.pp.neighbors (set to 'none' to use default).",
    )
    parser.add_argument(
        "--leiden-key",
        default="leiden_vascular",
        help="obs column name to store the vascular Leiden clusters.",
    )
    parser.add_argument(
        "--leiden-resolution",
        type=float,
        default=1.0,
        help="Resolution for sc.tl.leiden on the vascular subset.",
    )
    parser.add_argument(
        "--leiden-random-state",
        type=int,
        default=0,
        help="Random state for the Leiden clustering.",
    )
    parser.add_argument(
        "--output-prefix",
        default="outputs/quantifications/pseudobulk_counts_vascular",
        help="Prefix for the aggregated counts and metadata CSVs.",
    )
    parser.add_argument(
        "--replicate-mode",
        choices=["region", "spatial_cluster"],
        default="region",
        help=(
            "How to define replicate_id/sample grouping. "
            "'region' pairs by heart_region (default), "
            "'spatial_cluster' treats each spatial cluster within a region as a replicate."
        ),
    )
    return parser.parse_args()


def build_aggregates(
    subset: sc.AnnData,
    cluster_key: str,
    replicate_mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "counts" not in subset.layers or subset.layers["counts"] is None:
        raise KeyError("subset.layers['counts'] missing; run attach_counts_to_harmony.py first.")

    counts = subset.layers["counts"]
    obs = subset.obs.copy()
    obs["cluster"] = obs[cluster_key].astype(str)
    obs["species"] = obs["species"].astype(str)
    obs["heart_region"] = obs["heart_region"].astype(str)
    region_label = obs["heart_region"].str.extract(r"(region\d+)", expand=False).fillna(obs["heart_region"])
    if replicate_mode == "region":
        obs["replicate_id"] = region_label
        sample_components = ["cluster", "species", "heart_region"]
    elif replicate_mode == "spatial_cluster":
        if "spatial_cluster" not in obs:
            raise KeyError(
                "spatial_cluster column missing from AnnData observations; cannot use spatial_cluster replicate-mode."
            )
        obs["replicate_id"] = region_label + "_sc" + obs["spatial_cluster"].astype(str)
        sample_components = ["cluster", "species", "heart_region", "spatial_cluster"]
    else:
        raise ValueError(f"Unsupported replicate_mode '{replicate_mode}'")

    obs["sample_id"] = obs[sample_components].astype(str).agg("|".join, axis=1)

    sample_records: List[Dict[str, object]] = []
    count_records: List[Dict[str, object]] = []
    var_names = np.array(subset.var_names)

    grouped = obs.groupby("sample_id")
    for sample_id, idx in grouped.indices.items():
        idx_array = np.fromiter(idx, dtype=int)
        if idx_array.size == 0:
            continue
        info = obs.iloc[idx_array[0]]
        sub_counts = counts[idx_array, :]
        if sparse.issparse(sub_counts):
            summed = sub_counts.sum(axis=0).A1
        else:
            summed = np.asarray(sub_counts.sum(axis=0)).ravel()
        library_size = float(summed.sum())

        sample_records.append(
            {
                "sample_id": sample_id,
                "cluster": info["cluster"],
                "species": info["species"],
                "heart_region": info["heart_region"],
                "replicate_id": info["replicate_id"],
                "n_cells": int(idx_array.size),
                "library_size": library_size,
            }
        )

        for gene, value in zip(var_names, summed):
            count_records.append(
                {
                    "sample_id": sample_id,
                    "cluster": info["cluster"],
                    "species": info["species"],
                    "heart_region": info["heart_region"],
                    "replicate_id": info["replicate_id"],
                    "gene": gene,
                    "count": float(value),
                }
            )

    counts_df = pd.DataFrame(count_records)
    samples_df = pd.DataFrame(sample_records)
    return counts_df, samples_df


def main() -> None:
    args = parse_args()
    adata = sc.read_h5ad(args.adata)

    subset_values = [v.strip() for v in args.subset_values.split(",") if v.strip()]
    if not subset_values:
        raise ValueError("No --subset-values provided.")

    if args.subset_column not in adata.obs:
        raise KeyError(f"{args.subset_column} not found in adata.obs.")

    mask = adata.obs[args.subset_column].astype(str).isin(subset_values)
    if mask.sum() == 0:
        raise ValueError(f"No cells matched {subset_values} in column {args.subset_column}.")
    subset = adata[mask].copy()
    print(f"Subset size: {subset.n_obs} cells")

    rep = args.neighbors_rep
    if rep.lower() == "none":
        rep = None
    elif rep not in subset.obsm:
        raise KeyError(f"Representation '{rep}' missing from subset.obsm.")

    sc.pp.neighbors(subset, use_rep=rep)
    sc.tl.leiden(
        subset,
        key_added=args.leiden_key,
        resolution=args.leiden_resolution,
        random_state=args.leiden_random_state,
    )
    print(f"Identified {subset.obs[args.leiden_key].nunique()} vascular clusters.")

    counts_df, samples_df = build_aggregates(subset, args.leiden_key, args.replicate_mode)

    prefix = pathlib.Path(args.output_prefix)
    counts_path = prefix.with_suffix(".csv")
    samples_path = prefix.with_name(prefix.name + "_samples.csv")
    counts_df.to_csv(counts_path, index=False)
    samples_df.to_csv(samples_path, index=False)
    print(f"Saved vascular pseudobulk counts to {counts_path}")
    print(f"Saved vascular pseudobulk metadata to {samples_path}")


if __name__ == "__main__":
    main()
