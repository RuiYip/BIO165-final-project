#!/usr/bin/env python3
"""Plot selected marker expression on the vascular subset UMAP."""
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

import scanpy as sc  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot marker genes on vascular UMAP")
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
        "--genes",
        default="Flt1,Dach1,Notch1,Kdr,Egfl7",
        help="Comma-separated list of marker genes to plot",
    )
    parser.add_argument(
        "--output",
        default="outputs/umap_vascular_markers.png",
        help="Path to save the marker panel",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adata_path = pathlib.Path(args.adata)
    if not adata_path.exists():
        raise FileNotFoundError(f"AnnData file not found: {adata_path}")

    genes = [g.strip() for g in args.genes.split(",") if g.strip()]
    if not genes:
        raise ValueError("No genes provided for plotting")

    adata = sc.read_h5ad(adata_path)
    subset_values = [v.strip() for v in args.subset_values.split(",") if v.strip()]
    if args.subset_column not in adata.obs:
        raise KeyError(
            f"Subset column '{args.subset_column}' not found in observations."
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

    missing_genes = [g for g in genes if g not in subset.var_names]
    if missing_genes:
        raise ValueError(f"Genes not present in dataset: {', '.join(missing_genes)}")

    fig = sc.pl.umap(
        subset,
        color=genes,
        ncols=len(genes),
        size=8,
        vmin='p1',
        vmax='p99',
        return_fig=True,
        show=False,
        title=[f"{g}" for g in genes],
    )
    if isinstance(fig, list):
        # scanpy<=1.9 returns matplotlib Figure when single gene, list otherwise
        fig = fig[0]

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    print(f"Saved marker panel to {output_path}")


if __name__ == "__main__":
    main()
