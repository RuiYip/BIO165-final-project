#!/usr/bin/env python3
"""Aggregate vascular pseudobulk counts into EC labels."""
from __future__ import annotations

import argparse
import pathlib

import pandas as pd

LABEL_MAP = {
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
    parser = argparse.ArgumentParser(description="Merge vascular pseudobulk clusters into Endocardium/EC1/EC2 labels.")
    parser.add_argument(
        "--counts",
        default="outputs/quantifications/pseudobulk_counts_vascular.csv",
        help="CSV with counts per vascular cluster × species × region.",
    )
    parser.add_argument(
        "--samples",
        default="outputs/quantifications/pseudobulk_counts_vascular_samples.csv",
        help="CSV with metadata per vascular pseudobulk sample.",
    )
    parser.add_argument(
        "--output-prefix",
        default="outputs/quantifications/pseudobulk_counts_vascular_labels",
        help="Prefix for aggregated counts and metadata CSVs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts = pd.read_csv(args.counts)
    samples = pd.read_csv(args.samples)

    counts["cluster"] = counts["cluster"].astype(str)
    samples["cluster"] = samples["cluster"].astype(str)
    counts = counts[counts["cluster"].isin(LABEL_MAP)]
    samples = samples[samples["cluster"].isin(LABEL_MAP)]
    counts["label"] = counts["cluster"].map(LABEL_MAP)
    samples["label"] = samples["cluster"].map(LABEL_MAP)

    agg_counts = (
        counts.groupby(
            ["label", "species", "heart_region", "replicate_id", "gene"], as_index=False
        )["count"]
        .sum()
        .assign(sample_id=lambda df: df["label"] + "|" + df["species"] + "|" + df["heart_region"])
        .rename(columns={"label": "cluster"})
    )

    agg_samples = (
        samples.groupby(
            ["label", "species", "heart_region", "replicate_id"], as_index=False
        )
        .agg(
            n_cells=("n_cells", "sum"),
            library_size=("library_size", "sum"),
        )
        .assign(sample_id=lambda df: df["label"] + "|" + df["species"] + "|" + df["heart_region"])
        .rename(columns={"label": "cluster"})
    )

    prefix = pathlib.Path(args.output_prefix)
    counts_path = prefix.with_suffix(".csv")
    samples_path = prefix.with_name(prefix.name + "_samples.csv")
    agg_counts.to_csv(counts_path, index=False)
    agg_samples.to_csv(samples_path, index=False)
    print(f"Saved vascular label counts to {counts_path}")
    print(f"Saved vascular label metadata to {samples_path}")


if __name__ == "__main__":
    main()
