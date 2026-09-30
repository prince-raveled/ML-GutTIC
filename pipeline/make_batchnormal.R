###############################################################
## Inputs #3 and #4: MMUPHin batch correction of input #1     ##
###############################################################
# Called by guttic_ml.py when the #3 or #4 file of a condition does not exist yet.
# Usage: Rscript make_batchnormal.R <table.tsv> <metadata.tsv> <out.tsv> [covariate]
#   table     : features x samples, first column = feature names, tab-separated
#   metadata  : columns SampleID and StudyID (plus the covariate column, if given)
#   covariate : omitted for #3 (StudyID only); "Disease" for #4 (StudyID + Disease,
#               the same adjust_batch call as the project's MMUPHin script)
# Method: adjust_batch(batch = "StudyID"), default settings otherwise.
# MMUPHin keeps zeros as zeros and returns every sample at its input total.

.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressPackageStartupMessages(library(MMUPHin))

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) %in% c(3, 4))
covariate <- if (length(args) == 4) args[4] else NULL
tab <- as.matrix(read.delim(args[1], row.names = 1, check.names = FALSE))
meta <- read.delim(args[2], check.names = FALSE, stringsAsFactors = FALSE)
stopifnot(all(c("SampleID", "StudyID", covariate) %in% names(meta)),
          all(colnames(tab) %in% meta$SampleID))
meta <- meta[match(colnames(tab), meta$SampleID), ]
stopifnot(identical(colnames(tab), meta$SampleID), !anyNA(meta$StudyID))
rownames(meta) <- meta$SampleID
meta$StudyID <- factor(meta$StudyID)
if (!is.null(covariate)) {
  stopifnot(!anyNA(meta[[covariate]]))
  meta[[covariate]] <- factor(meta[[covariate]])
}

set.seed(12345)
adj <- adjust_batch(feature_abd = tab, batch = "StudyID", covariates = covariate, data = meta,
                    control = list(diagnostic_plot = NULL))$feature_abd_adj

write.table(data.frame(feature = rownames(adj), adj, check.names = FALSE), args[3],
            sep = "\t", quote = FALSE, row.names = FALSE)
cat("MMUPHin", as.character(packageVersion("MMUPHin")), "|", R.version.string, "\n")
