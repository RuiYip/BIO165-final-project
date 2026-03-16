#!/usr/bin/env python3
"""Plot average z-score heatmap per cluster for selected genes."""
from __future__ import annotations

import argparse
import os
import pathlib
import site
import sys
from typing import Sequence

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
import seaborn as sns  # noqa: E402
from scipy import sparse  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot mean z-scored expression per cluster for selected genes."
    )
    parser.add_argument(
        "--adata",
        default="Spatial3/combined_high_quality_harmony_with_merged.h5ad",
        help="Path to AnnData file.",
    )
    parser.add_argument(
        "--cluster-key",
        default="cluster_merged",
        help="obs column containing cluster labels.",
    )
    parser.add_argument(
        "--genes",
        default="Flt1,Dach1,Notch1,Kdr,Egfl7",
        help="Comma-separated gene list to include in the heatmap.",
    )
    parser.add_argument(
        "--output",
        default="outputs/heatmaps/cluster_avg_zscore.png",
        help="Path to save the heatmap image.",
    )
    return parser.parse_args()


def compute_cluster_means(
    adata: sc.AnnData, cluster_key: str, genes: Sequence[str]
) -> pd.DataFrame:
    missing = [g for g in genes if g not in adata.var_names]
    if missing:
        raise ValueError(f"Genes not found in AnnData object: {', '.join(missing)}")

    subset = adata[:, genes]
    matrix = subset.X
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=float)

    df = pd.DataFrame(matrix, columns=genes, index=subset.obs_names)
    df[cluster_key] = adata.obs[cluster_key].values
    grouped = df.groupby(cluster_key).mean()
    # Sort clusters numerically when possible to keep spatial order consistent.
    try:
        ordering = grouped.index.astype(float).argsort()
        grouped = grouped.iloc[ordering]
    except ValueError:
        grouped = grouped.sort_index()
    grouped.index = grouped.index.astype(str)
    return grouped


def main() -> None:
    args = parse_args()
    genes = [g.strip() for g in args.genes.split(",") if g.strip()]
    if not genes:
        raise ValueError("At least one gene name must be provided.")

    adata_path = pathlib.Path(args.adata)
    if not adata_path.exists():
        raise FileNotFoundError(f"AnnData file not found: {adata_path}")

    adata = sc.read_h5ad(adata_path)
    if args.cluster_key not in adata.obs:
        raise KeyError(
            f"Cluster key '{args.cluster_key}' missing from observations. "
            f"Available columns: {list(adata.obs.columns)}"
        )

    mean_df = compute_cluster_means(adata, args.cluster_key, genes)

    fig, ax = plt.subplots(figsize=(1.1 * len(genes), 0.5 * len(mean_df) + 2))
    sns = __import__("seaborn")
    sns.heatmap(
        mean_df,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        cbar_kws={"label": "Average z-score"},
        ax=ax,
    )
    ax.set_xlabel("Gene")
    ax.set_ylabel("Cluster")
    ax.set_title("Average z-score per cluster")
    fig.tight_layout()

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved heatmap to {output_path}")


if __name__ == "__main__":
    main()
