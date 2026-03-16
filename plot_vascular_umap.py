#!/usr/bin/env python3
"""Subset vascular clusters and save a Leiden-colored UMAP plot."""
from __future__ import annotations

import argparse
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

import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate UMAP for vascular clusters")
    parser.add_argument(
        "--adata",
        default="Spatial3/combined_high_quality_harmony_with_merged.h5ad",
        help="Path to AnnData file",
    )
    parser.add_argument(
        "--subset-column",
        default="cluster_merged",
        help="obs column for selecting clusters",
    )
    parser.add_argument(
        "--subset-values",
        default="2,4,6",
        help="Comma-separated values to keep in subset-column",
    )
    parser.add_argument(
        "--neighbors-rep",
        default="X_harmony",
        help="Embedding to use in sc.pp.neighbors",
    )
    parser.add_argument(
        "--leiden-key",
        default="leiden_vascular",
        help="obs key name for new Leiden clustering",
    )
    parser.add_argument(
        "--leiden-resolution",
        type=float,
        default=1.0,
        help="Resolution parameter for Leiden clustering",
    )
    parser.add_argument(
        "--leiden-random-state",
        type=int,
        default=0,
        help="Random seed for Leiden to keep cluster labels stable",
    )
    parser.add_argument(
        "--marker-table",
        default="outputs/rank_gene_groups_vascular.csv",
        help="CSV with marker genes for labeling clusters (optional)",
    )
    parser.add_argument(
        "--label-top-n",
        type=int,
        default=3,
        help="Number of top genes per cluster to show in text labels",
    )
    parser.add_argument(
        "--output",
        default="outputs/umap_vascular.png",
        help="Path to save the PNG figure",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adata_path = pathlib.Path(args.adata)
    if not adata_path.exists():
        raise FileNotFoundError(f"AnnData file not found: {adata_path}")

    subset_values = [v.strip() for v in args.subset_values.split(",") if v.strip()]
    if not subset_values:
        raise ValueError("No subset values provided")

    adata = sc.read_h5ad(adata_path)

    if args.subset_column not in adata.obs:
        raise KeyError(
            f"Subset column '{args.subset_column}' not in observations. "
            f"Available columns: {list(adata.obs.columns)}"
        )

    mask = adata.obs[args.subset_column].astype(str).isin(subset_values)
    if mask.sum() == 0:
        raise ValueError(
            f"No cells matched {subset_values} in column '{args.subset_column}'."
        )
    subset = adata[mask].copy()
    print(f"Subset contains {subset.n_obs} cells (values={subset_values}).")

    rep = args.neighbors_rep if args.neighbors_rep.lower() != "none" else None
    if rep and rep not in subset.obsm:
        raise KeyError(
            f"Representation '{rep}' missing from subset.obsm. "
            f"Available: {list(subset.obsm.keys())}"
        )

    sc.pp.neighbors(subset, use_rep=rep)
    sc.tl.umap(subset, random_state=0)
    sc.tl.leiden(
        subset,
        key_added=args.leiden_key,
        resolution=args.leiden_resolution,
        random_state=args.leiden_random_state,
    )

    label_map = {}
    marker_path = pathlib.Path(args.marker_table)
    if marker_path.exists():
        markers = pd.read_csv(marker_path)
        if {"group", "names", "scores"}.issubset(markers.columns):
            markers["group"] = markers["group"].astype(str)
            for cluster, sub in markers.groupby("group"):
                top = sub.sort_values("scores", ascending=False).head(args.label_top_n)[
                    "names"
                ]
                label_map[cluster] = "/".join(top)
        else:
            print(
                f"Marker table {marker_path} missing required columns; skipping labels."
            )
    else:
        print(f"Marker table {marker_path} not found; falling back to numeric labels.")

    fig = sc.pl.umap(
        subset,
        color=args.leiden_key,
        size=10,
        legend_loc="none",
        return_fig=True,
        show=False,
        title=f"Vascular subset ({args.leiden_key})",
    )
    if isinstance(fig, list):
        fig = fig[0]

    ax = fig.axes[0]
    coords = pd.DataFrame(
        subset.obsm["X_umap"], columns=["UMAP1", "UMAP2"], index=subset.obs_names
    )
    coords["cluster"] = subset.obs[args.leiden_key].astype(str).values
    centroids = coords.groupby("cluster").median()

    for cluster, row in centroids.iterrows():
        marker_text = label_map.get(cluster, "")
        label = f"{cluster}"
        if marker_text:
            label = f"{cluster}: {marker_text}"
        ax.text(
            row["UMAP1"],
            row["UMAP2"],
            label,
            ha="center",
            va="center",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, lw=0),
        )

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    print(f"Saved UMAP to {output_path}")


if __name__ == "__main__":
    main()
