###############################################################
## Step 10A: PERMANOVA of study and disease (Bray-Curtis)     ##
###############################################################
# Usage: Rscript permanova.R <table.tsv> <metadata.tsv> <out.csv>
#   table    : features x samples, first column = feature names
#   metadata : columns SampleID, StudyID, Disease
# Reports R2, F and p for ~StudyID, ~Disease and the marginal effects of
# ~StudyID + Disease (999 permutations, seed 12345), as in Pekel 2026 and
# Lee 2024.

.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressPackageStartupMessages(library(vegan))

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3)
tab <- read.delim(args[1], row.names = 1, check.names = FALSE)
meta <- read.delim(args[2], check.names = FALSE, stringsAsFactors = FALSE)
meta <- meta[match(colnames(tab), meta$SampleID), ]
stopifnot(identical(colnames(tab), meta$SampleID))
keep <- colSums(tab) > 0
tab <- tab[, keep]
meta <- meta[keep, ]

d <- vegdist(t(tab), method = "bray")
res <- list()
for (f in c("StudyID", "Disease")) {
  set.seed(12345)
  r <- adonis2(as.formula(paste("d ~", f)), data = meta, permutations = 999)
  res[[f]] <- data.frame(model = paste("~", f), term = f,
                         R2 = r$R2[1], F = r$F[1], p = r$`Pr(>F)`[1])
}
set.seed(12345)
r <- adonis2(d ~ StudyID + Disease, data = meta, permutations = 999, by = "margin")
res[["margin"]] <- data.frame(model = "~ StudyID + Disease (marginal)",
                              term = rownames(r)[1:2], R2 = r$R2[1:2],
                              F = r$F[1:2], p = r$`Pr(>F)`[1:2])
out <- do.call(rbind, res)
out$samples <- ncol(tab)
write.csv(out, args[3], row.names = FALSE)
cat("vegan", as.character(packageVersion("vegan")), "|", R.version.string, "\n")
