#!/usr/bin/env python3
"""Plot heatmap of average z-scores for top markers per cluster."""
from __future__ import annotations

import argparse
import os
import pathlib
import site
import sys
from typing import List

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
        description="Generate mean z-score heatmap for top markers per cluster."
    )
    parser.add_argument(
        "--adata",
        default="Spatial3/combined_high_quality_harmony_with_merged.h5ad",
        help="Path to AnnData file.",
    )
    parser.add_argument(
        "--cluster-key",
        default="cluster_merged",
        help="Observation column containing cluster labels.",
    )
    parser.add_argument(
        "--marker-table",
        default="outputs/rank_gene_groups_cluster_merged.csv",
        help="CSV with rank_genes_groups results (must include columns 'group', 'names', 'scores').",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Number of top genes to include per cluster.",
    )
    parser.add_argument(
        "--clusters",
        default=None,
        help="Comma-separated list of cluster IDs to include (defaults to all clusters).",
    )
    parser.add_argument(
        "--subset-column",
        default=None,
        help="Observation column used to subset cells before computing averages.",
    )
    parser.add_argument(
        "--subset-values",
        default=None,
        help="Comma-separated values from subset-column to retain.",
    )
    parser.add_argument(
        "--recluster",
        action="store_true",
        help="Recompute neighbors/Leiden on the (sub)set before plotting.",
    )
    parser.add_argument(
        "--neighbors-rep",
        default="X_harmony",
        help="Representation for sc.pp.neighbors when --recluster is set.",
    )
    parser.add_argument(
        "--leiden-key",
        default="leiden_subset",
        help="obs column name for new Leiden labels when reclustering.",
    )
    parser.add_argument(
        "--leiden-resolution",
        type=float,
        default=0.8,
        help="Resolution for Leiden clustering when --recluster is set.",
    )
    parser.add_argument(
        "--leiden-random-state",
        type=int,
        default=0,
        help="Random seed for Leiden when --recluster is set.",
    )
    parser.add_argument(
        "--output",
        default="outputs/heatmaps/cluster_top_markers_zscores.png",
        help="Path to save the heatmap image.",
    )
    return parser.parse_args()


def compute_cluster_means(adata: sc.AnnData, cluster_key: str, genes: List[str]) -> pd.DataFrame:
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
    try:
        ordering = grouped.index.astype(float).argsort()
        grouped = grouped.iloc[ordering]
    except ValueError:
        grouped = grouped.sort_index()
    grouped.index = grouped.index.astype(str)
    return grouped


def get_top_genes(markers: pd.DataFrame, cluster_order: List[str], top_n: int) -> List[str]:
    genes: List[str] = []
    for cluster in cluster_order:
        subset = markers[markers["group"] == cluster].sort_values("scores", ascending=False)
        if subset.empty:
            continue
        selected = subset.head(top_n)["names"]
        for gene in selected:
            if gene not in genes:
                genes.append(gene)
    return genes


def main() -> None:
    args = parse_args()
    adata_path = pathlib.Path(args.adata)
    if not adata_path.exists():
        raise FileNotFoundError(f"AnnData file not found: {adata_path}")

    marker_path = pathlib.Path(args.marker_table)
    if not marker_path.exists():
        raise FileNotFoundError(f"Marker table not found: {marker_path}")

    adata = sc.read_h5ad(adata_path)

    if args.subset_values:
        if not args.subset_column:
            raise ValueError("--subset-column is required when --subset-values is set.")
        values = [v.strip() for v in args.subset_values.split(",") if v.strip()]
        if not values:
            raise ValueError("No valid subset values provided.")
        subset_series = adata.obs[args.subset_column].astype(str)
        mask = subset_series.isin(values)
        if mask.sum() == 0:
            raise ValueError(
                f"No cells matched values {values} in column '{args.subset_column}'."
            )
        adata = adata[mask].copy()
        print(
            f"Subsetted to {adata.n_obs} cells using {args.subset_column} in {values} "
            f"({adata.n_obs / len(mask):.2%} of total)."
        )

    if args.recluster:
        rep = args.neighbors_rep
        if rep and rep.lower() == "none":
            rep = None
        if rep and rep not in adata.obsm:
            raise KeyError(
                f"Representation '{rep}' not found in adata.obsm. "
                f"Available: {list(adata.obsm.keys())}"
            )
        sc.pp.neighbors(adata, use_rep=rep)
        sc.tl.leiden(
            adata,
            key_added=args.leiden_key,
            resolution=args.leiden_resolution,
            random_state=args.leiden_random_state,
        )
        print(
            f"Computed Leiden clustering (key='{args.leiden_key}', "
            f"resolution={args.leiden_resolution})."
        )
        if args.cluster_key == args.leiden_key:
            print("Using newly computed Leiden labels as cluster key.")

    if args.cluster_key not in adata.obs:
        raise KeyError(
            f"Cluster key '{args.cluster_key}' missing from observations. "
            f"Available columns: {list(adata.obs.columns)}"
        )

    cluster_labels = adata.obs[args.cluster_key].astype(str)
    if args.clusters:
        cluster_order = [c.strip() for c in args.clusters.split(",") if c.strip()]
    else:
        unique_clusters = sorted(set(cluster_labels))
        try:
            unique_clusters = sorted(unique_clusters, key=lambda x: float(x))
        except ValueError:
            unique_clusters = sorted(unique_clusters)
        cluster_order = unique_clusters

    missing_clusters = [c for c in cluster_order if c not in set(cluster_labels)]
    if missing_clusters:
        raise ValueError(
            f"Clusters {missing_clusters} not found in '{args.cluster_key}' observations."
        )

    markers = pd.read_csv(marker_path)
    markers["group"] = markers["group"].astype(str)
    if "scores" not in markers.columns or "names" not in markers.columns:
        raise ValueError("Marker table must include 'group', 'names', and 'scores' columns.")

    top_genes = get_top_genes(markers, cluster_order, args.top_n)
    if not top_genes:
        raise ValueError("No genes selected; check marker table contents or top-n value.")

    mean_df = compute_cluster_means(adata, args.cluster_key, top_genes)
    mean_df = mean_df.loc[cluster_order]
    mean_df = mean_df.loc[:, top_genes]  # preserve order

    fig, ax = plt.subplots(figsize=(0.6 * len(top_genes) + 4, 0.4 * len(mean_df) + 2))
    sns.heatmap(
        mean_df,
        cmap="vlag",
        center=0,
        cbar_kws={"label": "Average z-score"},
        ax=ax,
    )
    ax.set_xlabel("Top markers (union of clusters)")
    ax.set_ylabel("Cluster")
    ax.set_title(f"Average z-scores for top {args.top_n} genes per cluster")
    fig.tight_layout()

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved heatmap to {output_path}")


if __name__ == "__main__":
    main()
