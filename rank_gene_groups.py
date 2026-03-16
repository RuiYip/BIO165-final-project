#!/usr/bin/env python3
"""Run Scanpy rank_gene_groups with standard marker cut-offs."""
from __future__ import annotations

import argparse
import os
import pathlib
import site
import sys
from typing import Optional

# Ensure user-level site-packages (pip --user) are available on clusters that disable them.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Identify marker genes per cluster using Scanpy rank_gene_groups"
    )
    parser.add_argument(
        "--adata",
        default="Spatial3/combined_high_quality_harmony_with_merged.h5ad",
        help="Path to the harmonised AnnData object",
    )
    parser.add_argument(
        "--cluster-key",
        default="cluster_merged",
        help="Observation column defining clusters",
    )
    parser.add_argument(
        "--subset-column",
        default=None,
        help="Observation column used to subset cells before analysis",
    )
    parser.add_argument(
        "--subset-values",
        default=None,
        help="Comma-separated list of values within subset-column to retain",
    )
    parser.add_argument(
        "--recluster",
        action="store_true",
        help="Recompute neighbors/Leiden on the subset before ranking genes",
    )
    parser.add_argument(
        "--neighbors-rep",
        default="X_harmony",
        help="Representation to use for sc.pp.neighbors when --recluster is set",
    )
    parser.add_argument(
        "--leiden-key",
        default="leiden_subset",
        help="obs column to store new Leiden clusters when reclustering",
    )
    parser.add_argument(
        "--leiden-resolution",
        type=float,
        default=0.8,
        help="Resolution parameter for Leiden when --recluster is enabled",
    )
    parser.add_argument(
        "--method",
        default="wilcoxon",
        choices=["t-test", "t-test_overestim_var", "wilcoxon", "logreg"],
        help="Statistical test used in rank_gene_groups",
    )
    parser.add_argument(
        "--n-genes",
        type=int,
        default=200,
        help="Number of genes to rank per cluster before filtering",
    )
    parser.add_argument(
        "--logfc-cutoff",
        type=float,
        default=0.25,
        help="Minimum log2 fold-change required to keep a gene (standard marker cutoff)",
    )
    parser.add_argument(
        "--min-detect-pct",
        type=float,
        default=0.10,
        help="Minimum fraction of cells in the cluster expressing the gene",
    )
    parser.add_argument(
        "--padj-cutoff",
        type=float,
        default=0.05,
        help="Adjusted p-value threshold (Benjamini-Hochberg)",
    )
    parser.add_argument(
        "--output",
        default="outputs/rank_gene_groups_cluster_merged.csv",
        help="CSV path for filtered marker table",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sc.settings.verbosity = 2

    adata_path = pathlib.Path(args.adata)
    if not adata_path.exists():
        raise FileNotFoundError(f"Could not find AnnData file at {adata_path}")

    adata = sc.read_h5ad(adata_path)

    if args.subset_values:
        if not args.subset_column:
            raise ValueError("--subset-column must be provided with --subset-values")
        values = [v.strip() for v in args.subset_values.split(",") if v.strip()]
        if not values:
            raise ValueError("No valid --subset-values provided.")
        subset_col = adata.obs[args.subset_column].astype(str)
        mask = subset_col.isin(values)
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
            adata, key_added=args.leiden_key, resolution=args.leiden_resolution
        )
        print(
            f"Computed Leiden clustering for subset (key='{args.leiden_key}', "
            f"resolution={args.leiden_resolution})."
        )

    cluster_key = args.cluster_key
    if cluster_key not in adata.obs:
        raise KeyError(
            f"Cluster key '{cluster_key}' missing from adata.obs."
            f" Available columns: {list(adata.obs.columns)}"
        )

    sc.tl.rank_genes_groups(
        adata,
        groupby=cluster_key,
        method=args.method,
        n_genes=args.n_genes,
        corr_method="benjamini-hochberg",
        tie_correct=True,
        use_raw=adata.raw is not None,
        pts=True,
    )

    rank_df = sc.get.rank_genes_groups_df(adata, None)
    rank_results = adata.uns["rank_genes_groups"]
    pts: Optional[pd.DataFrame] = rank_results.get("pts")
    pts_rest: Optional[pd.DataFrame] = rank_results.get("pts_rest")

    if pts is not None:
        rank_df["fraction_in_group"] = rank_df.apply(
            lambda row: float(pts.loc[row["names"], row["group"]]), axis=1
        )
    else:
        rank_df["fraction_in_group"] = float("nan")

    if pts_rest is not None:
        rank_df["fraction_out_group"] = rank_df.apply(
            lambda row: float(pts_rest.loc[row["names"], row["group"]]), axis=1
        )
    else:
        rank_df["fraction_out_group"] = float("nan")

    logfc_values = rank_df["logfoldchanges"]
    logfc_is_finite = np.isfinite(logfc_values)
    finite_fraction = float(np.mean(logfc_is_finite))
    print(f"Detected finite log2 fold-change fraction: {finite_fraction:.3f}")
    if finite_fraction > 0.8:
        logfc_mask = logfc_values.fillna(-np.inf) >= args.logfc_cutoff
    else:
        print(
            "Warning: log2 fold-changes unavailable (scaled expression detected); "
            "skipping logFC cutoff."
        )
        logfc_mask = True

    filtered = rank_df[
        logfc_mask
        & (rank_df["fraction_in_group"].fillna(0) >= args.min_detect_pct)
        & (rank_df["pvals_adj"].fillna(1) <= args.padj_cutoff)
    ].copy()

    filtered.sort_values(["group", "scores"], ascending=[True, False], inplace=True)

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(output_path, index=False)

    top_hits = (
        filtered.groupby("group")
        .head(5)
        .loc[:, ["group", "names", "logfoldchanges", "pvals_adj", "fraction_in_group"]]
    )
    print("Top 5 markers per cluster (after filtering):")
    print(top_hits.to_string(index=False))
    print(f"\nSaved filtered marker table to {output_path}")


if __name__ == "__main__":
    main()
