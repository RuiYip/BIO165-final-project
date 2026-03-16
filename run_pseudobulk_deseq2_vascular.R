#!/usr/bin/env Rscript

# """
# @description
# This script runs DESeq2 on vascular pseudobulk counts with replicate blocking.
# It is responsible for computing mouse vs guinea pig contrasts and exporting
# results plus CPM tables for downstream plotting.
#
# Key features:
# - Supports output for a gene panel or all genes.
# - Uses replicate_id in the design to control region_spatial_cluster replicates.
# - Emits logFC, FDR, and logCPM summaries plus CPM values.
#
# @dependencies
# - DESeq2: Differential expression modeling
# - dplyr/tidyr/readr: Data manipulation and I/O
#
# @examples
# # Panel genes only
# Rscript scripts/quantifications_scripts/run_pseudobulk_deseq2_vascular.R \
#   --counts outputs/quantifications/pseudobulk_counts_vascular.csv \
#   --samples outputs/quantifications/pseudobulk_counts_vascular_samples.csv \
#   --genes Cxcl12,Gja5,Notch1,VEGFa \
#   --output_prefix outputs/quantifications/pseudobulk_deseq2_vascular
#
# # All genes (set --genes=all or --all-genes)
# Rscript scripts/quantifications_scripts/run_pseudobulk_deseq2_vascular.R \
#   --counts outputs/quantifications/pseudobulk_counts_vascular.csv \
#   --samples outputs/quantifications/pseudobulk_counts_vascular_samples.csv \
#   --genes all \
#   --lfc-threshold=0.25 \
#   --alt-hypothesis=greaterAbs \
#   --shrinkage=apeglm \
#   --output_prefix outputs/quantifications/pseudobulk_deseq2_vascular
# """

suppressPackageStartupMessages({
  library(DESeq2)
  library(dplyr)
  library(tidyr)
  library(readr)
})

parse_args <- function() {
  defaults <- list(
    counts = "outputs/quantifications/pseudobulk_counts_vascular.csv",
    samples = "outputs/quantifications/pseudobulk_counts_vascular_samples.csv",
    genes = "Cxcl12,Gja5,Notch1,VEGFa",
    output_prefix = "outputs/quantifications/pseudobulk_deseq2_vascular",
    all_genes = FALSE,
    lfc_threshold = "0.25",
    alt_hypothesis = "greaterAbs",
    shrinkage = "apeglm"
  )
  args <- commandArgs(trailingOnly = TRUE)
  for (arg in args) {
    if (!grepl("^--", arg)) next
    parts <- strsplit(sub("^--", "", arg), "=", fixed = TRUE)[[1]]
    key <- gsub("-", "_", parts[1])
    value <- if (length(parts) > 1) parts[2] else TRUE
    if (key %in% names(defaults)) {
      defaults[[key]] <- value
    }
  }
  defaults
}

resolve_shrinkage <- function(shrinkage) {
  shrinkage <- tolower(shrinkage)
  allowed <- c("apeglm", "ashr", "normal")
  if (!shrinkage %in% allowed) {
    message("Unknown shrinkage '", shrinkage, "', using 'apeglm'.")
    shrinkage <- "apeglm"
  }
  if (shrinkage == "apeglm" && !requireNamespace("apeglm", quietly = TRUE)) {
    message("Package 'apeglm' not available; falling back to 'normal'.")
    shrinkage <- "normal"
  }
  if (shrinkage == "ashr" && !requireNamespace("ashr", quietly = TRUE)) {
    message("Package 'ashr' not available; falling back to 'normal'.")
    shrinkage <- "normal"
  }
  shrinkage
}

run_cluster_model <- function(cluster_id,
                              counts_df,
                              samples_df,
                              genes,
                              all_genes,
                              lfc_threshold,
                              alt_hypothesis,
                              shrinkage) {
  cluster_counts <- counts_df %>% filter(cluster == cluster_id)
  if (nrow(cluster_counts) == 0) {
    return(NULL)
  }

  count_wide <- cluster_counts %>%
    select(gene, sample_id, count) %>%
    pivot_wider(names_from = sample_id, values_from = count, values_fill = 0)
  gene_names <- count_wide$gene
  mat <- as.matrix(count_wide[, -1, drop = FALSE])
  rownames(mat) <- gene_names
  mat <- mat[rowSums(mat) > 0, , drop = FALSE]
  if (!nrow(mat)) {
    warning("Cluster ", cluster_id, " has all-zero genes after filtering.")
    return(NULL)
  }

  meta <- samples_df %>%
    filter(cluster == cluster_id, sample_id %in% colnames(mat)) %>%
    distinct(sample_id, .keep_all = TRUE)
  if (length(unique(meta$species)) < 2) {
    warning("Skipping cluster ", cluster_id, " (needs both species).")
    return(NULL)
  }
  if (nrow(meta) < 2) {
    warning("Cluster ", cluster_id, " has fewer than 2 samples; skipping.")
    return(NULL)
  }

  meta <- meta %>%
    mutate(
      species = factor(species),
      species = relevel(species, ref = "guinea_pig"),
      replicate_id = factor(replicate_id)
    ) %>%
    arrange(sample_id)
  mat <- mat[, meta$sample_id, drop = FALSE]

  dds <- suppressMessages(
    DESeqDataSetFromMatrix(
      countData = round(mat),
      colData = meta,
      design = ~ replicate_id + species
    )
  )
  dds <- DESeq(dds, quiet = TRUE)
  res <- results(
    dds,
    name = "species_mouse_vs_guinea_pig",
    lfcThreshold = lfc_threshold,
    altHypothesis = alt_hypothesis
  )
  shrinkage_used <- resolve_shrinkage(shrinkage)
  res_shrunk <- tryCatch(
    lfcShrink(
      dds,
      coef = "species_mouse_vs_guinea_pig",
      res = res,
      type = shrinkage_used
    ),
    error = function(err) {
      message("lfcShrink failed (", err$message, "); falling back to 'normal'.")
      shrinkage_used <<- "normal"
      lfcShrink(
        dds,
        coef = "species_mouse_vs_guinea_pig",
        res = res,
        type = shrinkage_used
      )
    }
  )
  res_df <- as.data.frame(res_shrunk)
  res_df$gene <- rownames(res_df)

  norm_counts <- counts(dds, normalized = TRUE)
  total_norm <- colSums(norm_counts)
  total_norm[total_norm == 0] <- 1
  norm_cpm <- sweep(norm_counts, 2, total_norm, "/") * 1e6

  if (isTRUE(all_genes)) {
    panel_stats <- res_df %>%
      transmute(
        cluster = cluster_id,
        gene = gene,
        logFC = log2FoldChange,
        FDR = padj,
        logCPM = log2(baseMean + 1),
        lfcThreshold = lfc_threshold,
        altHypothesis = alt_hypothesis,
        shrinkage = shrinkage_used
      )

    cpm_tbl <- tibble::as_tibble(norm_cpm, rownames = "gene") %>%
      pivot_longer(-gene, names_to = "sample_id", values_to = "cpm") %>%
      left_join(as_tibble(meta), by = "sample_id") %>%
      mutate(cluster = cluster_id, .before = 1) %>%
      select(cluster, gene, sample_id, species, heart_region, replicate_id, cpm)
  } else {
    gene_lookup <- setNames(rownames(dds), toupper(rownames(dds)))
    target_features <- unname(gene_lookup[toupper(genes)])
    panel_df <- tibble(
      gene = genes,
      feature = target_features
    )

    panel_stats <- panel_df %>%
      left_join(
        res_df %>%
          select(gene, logFC = log2FoldChange, FDR = padj, baseMean) %>%
          rename(feature = gene),
        by = "feature"
      ) %>%
      mutate(
        logCPM = ifelse(is.na(baseMean), NA_real_, log2(baseMean + 1)),
        cluster = cluster_id,
        lfcThreshold = lfc_threshold,
        altHypothesis = alt_hypothesis,
        shrinkage = shrinkage_used,
        .before = 1
      ) %>%
      select(cluster, gene, logFC, FDR, logCPM, lfcThreshold, altHypothesis, shrinkage)

    available_features <- panel_df %>%
      filter(!is.na(feature)) %>%
      distinct(feature, gene)

    if (!nrow(available_features)) {
      cpm_tbl <- tibble(
        cluster = character(0),
        gene = character(0),
        sample_id = character(0),
        species = character(0),
        heart_region = character(0),
        replicate_id = character(0),
        cpm = numeric(0)
      )
    } else {
      cpm_tbl <- norm_cpm[rownames(norm_cpm) %in% available_features$feature, , drop = FALSE]
      cpm_tbl <- tibble::as_tibble(cpm_tbl, rownames = "feature") %>%
        pivot_longer(-feature, names_to = "sample_id", values_to = "cpm") %>%
        left_join(available_features, by = "feature") %>%
        left_join(as_tibble(meta), by = "sample_id") %>%
        mutate(cluster = cluster_id, .before = 1) %>%
        select(cluster, gene, sample_id, species, heart_region, replicate_id, cpm)
    }
  }

  list(results = panel_stats, cpm = cpm_tbl)
}

main <- function() {
  args <- parse_args()
  counts_df <- read_csv(args$counts, show_col_types = FALSE)
  samples_df <- read_csv(args$samples, show_col_types = FALSE)
  gene_arg <- trimws(args$genes)
  all_genes <- isTRUE(as.logical(args$all_genes)) || tolower(gene_arg) == "all"
  genes <- if (all_genes) character(0) else trimws(strsplit(gene_arg, ",")[[1]])
  lfc_threshold <- as.numeric(args$lfc_threshold)
  if (!is.finite(lfc_threshold)) {
    stop("Invalid --lfc-threshold value: ", args$lfc_threshold)
  }
  alt_hypothesis <- as.character(args$alt_hypothesis)
  shrinkage <- as.character(args$shrinkage)

  clusters <- sort(unique(counts_df$cluster))
  result_list <- list()
  cpm_list <- list()
  for (cl in clusters) {
    fit <- run_cluster_model(
      cl,
      counts_df,
      samples_df,
      genes,
      all_genes,
      lfc_threshold,
      alt_hypothesis,
      shrinkage
    )
    if (is.null(fit)) {
      next
    }
    result_list[[length(result_list) + 1]] <- fit$results
    cpm_list[[length(cpm_list) + 1]] <- fit$cpm
  }
  if (!length(result_list)) {
    stop("No clusters produced DESeq2 results.")
  }

  results <- bind_rows(result_list)
  cpm_df <- bind_rows(cpm_list)

  prefix <- args$output_prefix
  results_path <- paste0(prefix, "_results.csv")
  cpm_path <- paste0(prefix, "_cpm.csv")

  write_csv(results, results_path)
  write_csv(cpm_df, cpm_path)
  message("Saved DESeq2 results to ", results_path)
  message("Saved normalized CPMs to ", cpm_path)
}

if (sys.nframe() == 0) {
  main()
}
