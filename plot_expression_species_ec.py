#!/usr/bin/env python3
"""Compare gene expression across species and EC categories in the vascular subset."""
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

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from scipy import sparse  # noqa: E402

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
        description="Quantify gene expression across species and EC categories"
    )
    parser.add_argument(
        "--adata",
        default="Spatial3/combined_high_quality_harmony_with_merged.h5ad",
        help="Path to AnnData file",
    )
    parser.add_argument(
        "--subset-column",
        default="cluster_merged",
        help="Column defining vascular clusters",
    )
    parser.add_argument(
        "--subset-values",
        default="2,4,6",
        help="Comma-separated values (within subset-column) to retain",
    )
    parser.add_argument(
        "--species-column",
        default="species",
        help="Observation column for species labels",
    )
    parser.add_argument(
        "--neighbors-rep",
        default="X_harmony",
        help="Embedding used for Leiden clustering",
    )
    parser.add_argument(
        "--leiden-key",
        default="leiden_vascular",
        help="Observation key for new Leiden clusters",
    )
    parser.add_argument(
        "--leiden-resolution",
        type=float,
        default=1.0,
        help="Resolution parameter for Leiden",
    )
    parser.add_argument(
        "--leiden-random-state",
        type=int,
        default=0,
        help="Random state for Leiden",
    )
    parser.add_argument(
        "--genes",
        default="Cxcl12,Gja5,Notch1,Vegfa",
        help="Comma-separated list of genes to quantify",
    )
    parser.add_argument(
        "--output",
        default="outputs/expr_species_ec_panel.png",
        help="Path to save the panel figure",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    genes = [g.strip() for g in args.genes.split(",") if g.strip()]
    if not genes:
        raise ValueError("No genes provided for plotting.")

    adata_path = pathlib.Path(args.adata)
    if not adata_path.exists():
        raise FileNotFoundError(f"AnnData file not found: {adata_path}")

    adata = sc.read_h5ad(adata_path)
    subset_values = [v.strip() for v in args.subset_values.split(",") if v.strip()]
    if args.subset_column not in adata.obs:
        raise KeyError(
            f"Subset column '{args.subset_column}' missing. Available columns: {list(adata.obs.columns)}"
        )

    mask = adata.obs[args.subset_column].astype(str).isin(subset_values)
    if mask.sum() == 0:
        raise ValueError(
            f"No cells matched {subset_values} in column '{args.subset_column}'."
        )
    subset = adata[mask].copy()
    print(f"Subset contains {subset.n_obs} cells across {subset_values}.")

    rep = args.neighbors_rep if args.neighbors_rep.lower() != "none" else None
    if rep and rep not in subset.obsm:
        raise KeyError(
            f"Representation '{rep}' missing from subset.obsm. Available: {list(subset.obsm.keys())}"
        )

    sc.pp.neighbors(subset, use_rep=rep)
    sc.tl.leiden(
        subset,
        key_added=args.leiden_key,
        resolution=args.leiden_resolution,
        random_state=args.leiden_random_state,
    )

    clusters = subset.obs[args.leiden_key].astype(str)
    subset.obs["ec_category"] = clusters.map(CATEGORY_MAP).fillna("Other")

    for gene in genes:
        if gene not in subset.var_names:
            raise ValueError(f"Gene '{gene}' not found in AnnData.")

    expr = subset[:, genes].X
    if sparse.issparse(expr):
        expr = expr.toarray()
    expr = np.asarray(expr, dtype=float)

    df = pd.DataFrame(expr, columns=genes)
    df["species"] = subset.obs[args.species_column].astype(str).values
    df["ec_category"] = subset.obs["ec_category"].values

    categories = ["Endocardium", "EC1", "EC2"]
    species_order = sorted(df["species"].unique())

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    color_palette = ["#1f78b4", "#33a02c", "#e31a1c", "#ff7f00", "#6a3d9a"]
    colors = {
        species: color_palette[i % len(color_palette)]
        for i, species in enumerate(species_order)
    }

    for ax, gene in zip(axes, genes):
        summary = (
            df.groupby(["ec_category", "species"])[gene]
            .mean()
            .reindex(pd.MultiIndex.from_product([categories, species_order]), fill_value=np.nan)
            .unstack()
        )
        x = np.arange(len(categories))
        width = 0.35 if len(species_order) == 2 else 0.7 / len(species_order)
        for i, species in enumerate(species_order):
            values = summary[species].values
            ax.bar(
                x + i * width - (len(species_order) - 1) * width / 2,
                values,
                width,
                label=species if ax is axes[0] else None,
                color=colors[species],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.set_ylabel("Mean z-score")
        ax.set_title(gene)
        ax.axhline(0, color="k", linewidth=0.5)

    if species_order:
        handles = [plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=colors[sp], markersize=10) for sp in species_order]
        fig.legend(handles, species_order, loc="upper center", ncol=len(species_order))

    fig.suptitle("Mean expression per EC category and species (vascular subset)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved expression panel to {output_path}")


if __name__ == "__main__":
    main()
