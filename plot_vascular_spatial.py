#!/usr/bin/env python3
"""Plot spatial coordinates of vascular subset colored by Leiden clusters."""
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

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Spatial scatter of vascular subset colored by clusters"
    )
    parser.add_argument(
        "--adata",
        default="Spatial3/combined_high_quality_harmony_with_merged.h5ad",
        help="Path to harmonized AnnData",
    )
    parser.add_argument(
        "--subset-column",
        default="cluster_merged",
        help="obs column defining vascular clusters to keep",
    )
    parser.add_argument(
        "--subset-values",
        default="2,4,6",
        help="Comma-separated list of values to retain",
    )
    parser.add_argument(
        "--neighbors-rep",
        default="X_harmony",
        help="Embedding to use in sc.pp.neighbors",
    )
    parser.add_argument(
        "--cluster-key",
        default="leiden_vascular",
        help="obs column storing/leiden clusters",
    )
    parser.add_argument(
        "--leiden-resolution",
        type=float,
        default=1.0,
        help="Resolution for Leiden clustering",
    )
    parser.add_argument(
        "--leiden-random-state",
        type=int,
        default=0,
        help="Random seed for Leiden clustering",
    )
    parser.add_argument(
        "--output",
        default="outputs/spatial_vascular_clusters.png",
        help="Path to save the spatial scatter plot",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adata_path = pathlib.Path(args.adata)
    if not adata_path.exists():
        raise FileNotFoundError(f"AnnData file not found: {adata_path}")

    adata = sc.read_h5ad(adata_path)
    subset_values = [v.strip() for v in args.subset_values.split(",") if v.strip()]
    if args.subset_column not in adata.obs:
        raise KeyError(
            f"Subset column '{args.subset_column}' missing. Available: {list(adata.obs.columns)}"
        )

    mask = adata.obs[args.subset_column].astype(str).isin(subset_values)
    if mask.sum() == 0:
        raise ValueError(
            f"No cells matched {subset_values} in column '{args.subset_column}'."
        )
    subset = adata[mask].copy()
    print(f"Subset contains {subset.n_obs} cells across {subset_values}.")

    if "spatial" not in subset.obsm:
        raise KeyError("AnnData subset lacks 'spatial' coordinates in .obsm")
    coords = subset.obsm["spatial"]
    if isinstance(coords, np.matrix):
        coords = np.asarray(coords)

    rep = args.neighbors_rep if args.neighbors_rep.lower() != "none" else None
    if rep and rep not in subset.obsm:
        raise KeyError(
            f"Representation '{rep}' missing from subset.obsm. Available: {list(subset.obsm.keys())}"
        )

    sc.pp.neighbors(subset, use_rep=rep)
    sc.tl.leiden(
        subset,
        key_added=args.cluster_key,
        resolution=args.leiden_resolution,
        random_state=args.leiden_random_state,
    )

    clusters = subset.obs[args.cluster_key].astype(str)
    cluster_order = sorted(clusters.unique(), key=lambda x: float(x))
    palette = sc.plotting.palettes.default_20
    colors = {cluster: palette[i % len(palette)] for i, cluster in enumerate(cluster_order)}

    fig, ax = plt.subplots(figsize=(8, 8))
    for cluster in cluster_order:
        idx = clusters == cluster
        ax.scatter(
            coords[idx, 0],
            coords[idx, 1],
            s=3,
            color=colors[cluster],
            label=f"{cluster}",
            rasterized=True,
        )
        centroid = coords[idx].mean(axis=0)
        ax.text(
            centroid[0],
            centroid[1],
            cluster,
            color="black",
            ha="center",
            va="center",
            fontsize=8,
            bbox=dict(boxstyle="circle,pad=0.2", fc="white", alpha=0.7, lw=0),
        )

    ax.set_xlabel("Spatial x")
    ax.set_ylabel("Spatial y")
    ax.set_title("Vascular subset spatial clusters")
    ax.invert_yaxis()
    ax.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=6)
    fig.tight_layout()

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved spatial scatter to {output_path}")


if __name__ == "__main__":
    main()
