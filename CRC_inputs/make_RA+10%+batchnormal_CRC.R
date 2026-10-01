###############################################################
## Input #3 for CRC: MMUPHin batch correction, study only     ##
###############################################################
# Input  : "10% Relative abundance merged raw file.tsv" (input #1, this folder)
#          metadata_with_studyid.tsv (this folder)
# (guttic_ml.py builds this file itself with pipeline/make_batchnormal.R when it
#  is missing; this script is the stand-alone equivalent for this folder)
# Output : RA+10%+batchnormal_CRC.tsv
#          same features, same samples, same layout as input #1
# Method : MMUPHin adjust_batch(batch = "StudyID"), no covariates, default settings.
#          Nothing is filtered or re-scaled before or after the correction.

.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressPackageStartupMessages(library(MMUPHin))

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
src <- file.path(here, "10% Relative abundance merged raw file.tsv")
out_file <- file.path(here, "RA+10%+batchnormal_CRC.tsv")

# biom-converted TSV: a comment line, then the "#OTU ID" header row
genus <- as.matrix(read.delim(src, skip = 1, row.names = 1, check.names = FALSE,
                              comment.char = ""))
meta <- read.delim(file.path(here, "metadata_with_studyid.tsv"), check.names = FALSE,
                   stringsAsFactors = FALSE)
stopifnot(all(colnames(genus) %in% meta$SampleID))
meta <- meta[match(colnames(genus), meta$SampleID), ]   # samples in the table only
stopifnot(identical(colnames(genus), meta$SampleID))
rownames(meta) <- meta$SampleID
meta$StudyID <- factor(meta$StudyID)
print(table(meta$StudyID, meta$Disease))

set.seed(12345)
adj <- adjust_batch(feature_abd = genus, batch = "StudyID", data = meta,
                    control = list(diagnostic_plot = NULL))$feature_abd_adj

# same two-line header as input #1
writeLines("# MMUPHin adjust_batch (batch = StudyID, no covariates) of 10% Relative abundance merged raw file.tsv",
           out_file)
out <- data.frame(`#OTU ID` = rownames(adj), adj, check.names = FALSE)
suppressWarnings(write.table(out, out_file, sep = "\t", quote = FALSE,
                             row.names = FALSE, append = TRUE))
cat("written:", nrow(adj), "features x", ncol(adj), "samples | MMUPHin",
    as.character(packageVersion("MMUPHin")), "|", R.version.string, "\n")
