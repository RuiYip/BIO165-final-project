#!/usr/bin/env python3
"""UMAP for vascular subset with EC category labels."""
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

import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402


CATEGORY_MAP: Dict[str, str] = {
    "0": "Endocardium",
    "1": "EC1",
    "2": "EC1",
    "3": "EC1",
    "4": "EC1",
    "5": "EC1",
    "6": "EC1",
    "7": "EC2",
    "8": "EC2",
    "9": "EC1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot vascular UMAP with EC categories"
    )
    parser.add_argument(
        "--adata",
        default="Spatial3/combined_high_quality_harmony_with_merged.h5ad",
        help="Path to AnnData file",
    )
    parser.add_argument(
        "--subset-column",
        default="cluster_merged",
        help="obs column to select vascular cells",
    )
    parser.add_argument(
        "--subset-values",
        default="2,4,6",
        help="Comma-separated values identifying vascular clusters",
    )
    parser.add_argument(
        "--neighbors-rep",
        default="X_harmony",
        help="Embedding used for neighbors/UMAP",
    )
    parser.add_argument(
        "--leiden-key",
        default="leiden_vascular",
        help="obs key storing cluster labels",
    )
    parser.add_argument(
        "--leiden-resolution",
        type=float,
        default=1.0,
        help="Leiden resolution",
    )
    parser.add_argument(
        "--leiden-random-state",
        type=int,
        default=0,
        help="Random seed for Leiden",
    )
    parser.add_argument(
        "--output",
        default="outputs/umap_vascular_categories.png",
        help="Path to save the category-colored UMAP",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adata_path = pathlib.Path(args.adata)
    if not adata_path.exists():
        raise FileNotFoundError(f"AnnData file not found: {adata_path}")

    subset_values = [v.strip() for v in args.subset_values.split(",") if v.strip()]
    adata = sc.read_h5ad(adata_path)
    if args.subset_column not in adata.obs:
        raise KeyError(
            f"Subset column '{args.subset_column}' missing. Available: {list(adata.obs.columns)}"
        )

    mask = adata.obs[args.subset_column].astype(str).isin(subset_values)
    if mask.sum() == 0:
        raise ValueError(
            f"No cells matched values {subset_values} in column '{args.subset_column}'."
        )
    subset = adata[mask].copy()
    print(f"Subset contains {subset.n_obs} cells across {subset_values}.")

    rep = args.neighbors_rep if args.neighbors_rep.lower() != "none" else None
    if rep and rep not in subset.obsm:
        raise KeyError(
            f"Representation '{rep}' missing from subset.obsm. Available: {list(subset.obsm.keys())}"
        )

    sc.pp.neighbors(subset, use_rep=rep)
    sc.tl.umap(subset, random_state=0)
    sc.tl.leiden(
        subset,
        key_added=args.leiden_key,
        resolution=args.leiden_resolution,
        random_state=args.leiden_random_state,
    )

    clusters = subset.obs[args.leiden_key].astype(str)
    subset.obs["ec_category"] = clusters.map(CATEGORY_MAP).fillna("Other")

    fig = sc.pl.umap(
        subset,
        color=["ec_category", args.leiden_key],
        ncols=2,
        size=10,
        legend_loc="right margin",
        return_fig=True,
        show=False,
        title=["EC categories", "Leiden clusters"],
    )
    if isinstance(fig, list):
        fig = fig[0]

    # Add text labels at centroids for categories
    coords = pd.DataFrame(
        subset.obsm["X_umap"], columns=["UMAP1", "UMAP2"], index=subset.obs_names
    )
    coords["ec_category"] = subset.obs["ec_category"].values
    ax = fig.axes[0]
    for category, group in coords.groupby("ec_category"):
        centroid = group.mean().values
        ax.text(
            centroid[0],
            centroid[1],
            category,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7, lw=0),
        )

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    print(f"Saved EC category UMAP to {output_path}")


if __name__ == "__main__":
    main()
