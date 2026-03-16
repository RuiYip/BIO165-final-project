#!/usr/bin/env python3
"""Plot vascular subset spatial coordinates colored by region and species."""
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
import scanpy as sc  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Spatial scatter for vascular subset colored by region/species"
    )
    parser.add_argument(
        "--adata",
        default="Spatial3/combined_high_quality_harmony_with_merged.h5ad",
        help="Path to AnnData file",
    )
    parser.add_argument(
        "--subset-column",
        default="cluster_merged",
        help="Observation column for identifying vascular cells",
    )
    parser.add_argument(
        "--subset-values",
        default="2,4,6",
        help="Comma-separated values to retain from subset-column",
    )
    parser.add_argument(
        "--region-column",
        default="heart_region",
        help="Observation column defining anatomical regions",
    )
    parser.add_argument(
        "--species-column",
        default="species",
        help="Observation column defining species",
    )
    parser.add_argument(
        "--output",
        default="outputs/spatial_vascular_region_species.png",
        help="Path to save the spatial figure",
    )
    return parser.parse_args()


def _scatter_by_category(ax, coords: np.ndarray, values: np.ndarray) -> None:
    palette = sc.plotting.palettes.default_102
    unique = [c for c in sorted(set(values)) if c == c]
    for i, cat in enumerate(unique):
        mask = values == cat
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=3,
            color=palette[i % len(palette)],
            label=str(cat),
            rasterized=True,
        )
    ax.invert_yaxis()
    ax.legend(title=ax.get_title(), bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=6)
    ax.set_xlabel("Spatial x")
    ax.set_ylabel("Spatial y")


def main() -> None:
    args = parse_args()
    adata_path = pathlib.Path(args.adata)
    if not adata_path.exists():
        raise FileNotFoundError(f"AnnData file not found: {adata_path}")

    adata = sc.read_h5ad(adata_path)
    subset_values = [v.strip() for v in args.subset_values.split(",") if v.strip()]
    if args.subset_column not in adata.obs:
        raise KeyError(
            f"Subset column '{args.subset_column}' not present. Available: {list(adata.obs.columns)}"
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

    region_values = subset.obs.get(args.region_column)
    if region_values is None:
        raise KeyError(
            f"Region column '{args.region_column}' missing. Available: {list(subset.obs.columns)}"
        )

    species_values = subset.obs.get(args.species_column)
    if species_values is None:
        raise KeyError(
            f"Species column '{args.species_column}' missing. Available: {list(subset.obs.columns)}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].set_title("Heart region")
    _scatter_by_category(axes[0], coords, region_values.astype(str).values)
    axes[1].set_title("Species")
    _scatter_by_category(axes[1], coords, species_values.astype(str).values)
    fig.suptitle("Vascular subset spatial distribution")
    fig.tight_layout()

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved spatial annotation figure to {output_path}")


if __name__ == "__main__":
    main()
