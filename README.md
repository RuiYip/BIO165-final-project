# BIO165 Final Project Scripts

This repository contains the core and supporting analysis scripts used for the BIO165 final project on cross-species comparison of mouse and guinea pig vascular single-cell and spatial transcriptomics data.

## Included analyses

- Harmony-integrated vascular UMAP and reclustering
- Marker-based endothelial and arterial annotation
- Raw-count attachment to the harmonized AnnData object
- Pseudobulk count aggregation by vascular cluster and broad EC labels
- DESeq2-based pseudobulk differential expression across species
- Figure generation for marker panels, cluster heatmaps, spatial annotation, and species-by-EC-category expression summaries

## Notes

- These scripts expect harmonized `.h5ad` inputs produced upstream.
- File paths in the scripts may need to be adjusted depending on the local directory structure.
- The repository is intended to document analysis code used in the class project submission.
