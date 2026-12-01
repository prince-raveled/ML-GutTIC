# ML-GutTIC

**Cross-cohort machine learning for disease-associated gut microbes.**

Many microbiome classifiers look good when samples from every study are mixed together. ML-GutTIC asks the harder question: does the signal still hold in a cohort the model has never seen? It runs a leakage-safe ML benchmark and an independent statistics branch, then keeps a genus only if both agree.

## Main result (colorectal cancer case study)

Data: 2 cohorts, 149 genus-level stool samples (India, PRJEB53415: 46 CRC / 43 healthy; China, PRJNA824020: 27 CRC / 33 healthy).

| Validation | Best AUROC (uncorrected input) |
|---|---|
| Mixed cross-validation (both cohorts pooled) | **0.84** (random forest) |
| Leave-one-study-out, train India, test China | 0.72 (ridge) |
| Leave-one-study-out, train China, test India | 0.68 (ridge) |

Across all 10 classifiers, leave-one-study-out AUROC ranges from 0.37 to 0.72 on the uncorrected input. Mixed CV never falls below 0.75.

**The cohort matters more than the disease.** PERMANOVA on the 149 samples: study explains **23.2%** of variation (p = 0.001), disease explains **1.7%** (p = 0.015). That gap is why mixed CV overstates how well a model will work on a new cohort.

**Key genus.** Only genera that pass all 5 checks are called key genera. On the MMUPHin-corrected inputs, *Fusobacterium_C* passes (enriched in patients). On the uncorrected input no genus passes all 5 checks. See `results/CRC_RUN/check5/`.

## What it does

1. Takes a genus-level relative abundance table plus metadata (`SampleID`, `StudyID`, `Disease`).
2. Runs 4 input versions: uncorrected, and three MMUPHin batch-corrected versions (Disease covariate, study only, Disease covariate built from the raw table). A presence/absence version of the uncorrected table is also run.
3. Benchmarks **10 classifiers of 5 model types** (linear, tree, kernel, distance, neural) with nested cross-validation, 5 seeds and tuned settings.
4. Preprocessing that learns from data (dropping all-zero genera, CLR transform with a training pseudocount) is **fitted on the training fold only**, so no information leaks into the test fold.
5. Evaluates under three schemes: mixed CV, within-cohort CV, and leave-one-study-out (LOSO).
6. Explains models with SHAP and ranks genera.
7. Runs an independent statistics branch (Duvallet et al. 2017 style): Kruskal-Wallis per genus within each study, Benjamini-Hochberg FDR, direction from group means. Studies are never pooled.
8. Combines the two branches in `check5.py`.

## The 5-check key-genus rule

A genus is a key genus only if it passes all five:

1. **Check 1.** It ranks as important (SHAP) in the classifiers.
2. **Check 2.** The SHAP importance is stable across models.
3. **Check 3.** The result holds across several model types, not just one.
4. **Check 4.** The models agree on direction when tested across cohorts.
5. **Check 5.** The independent statistics branch finds the same genus consistently associated in the same direction (significant at q < 0.05 in at least two studies, matching the ML direction).

The 10 design steps are written up in `ML-GutTIC_Methodology_10_steps.docx`. (Checks 1 to 4 are summarised here from the pipeline outputs; see the methodology file for the exact definitions.)

## Install

Python packages used by the pipeline: `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `shap`.

R is needed for the batch-correction and PERMANOVA scripts (`pipeline/make_batchnormal.R`, `pipeline/permanova.R`). The batch-corrected inputs use MMUPHin.

```bash
git clone https://github.com/prince-raveled/ML-GutTIC.git
cd ML-GutTIC
pip install numpy pandas scipy scikit-learn xgboost shap
```

## One-command run

```bash
cd pipeline
python guttic_ml.py --condition CRC --inputs-dir ../CRC_inputs --out ../results \
    --study-names PRJEB53415=India,PRJNA824020=China
```

Quick smoke test (1 seed, small grids):

```bash
python guttic_ml.py --condition CRC --inputs-dir ../CRC_inputs --out ../results --quick
```

Then the statistics branch and check 5:

```bash
python guttic_stats.py --condition CRC --inputs-dir ../CRC_inputs --out ../results \
    --study-names PRJEB53415=India,PRJNA824020=China
python check5.py --condition CRC --out ../results
```

Runs resume from a cache if interrupted. Use `--fresh` to start over. Full options are in [`pipeline/README.md`](pipeline/README.md).

## Repository layout

```
CRC_inputs/   abundance tables and metadata for the CRC case study
pipeline/     guttic_ml.py, guttic_steps.py, guttic_stats.py, check5.py, R scripts
results/CRC_RUN/
  results/      ML metrics, figures, SHAP, PERMANOVA per input
  statistics/   per-study Kruskal-Wallis and consistency tables
  check5/       key genera with the check 5 verdict
```

Open `results/CRC_RUN/CRC_RUN_guide.html` for a guided tour of the figures.

## Limits

- One condition (CRC) and two cohorts, 149 samples. The cross-cohort numbers are noisy and should not be read as a general benchmark.
- Cohorts differ in country, so study and population effects are mixed together.
- The result is exploratory. It has not been externally validated or peer reviewed.

## Reference

Duvallet C, Gibbons SM, Gurry T, Irizarry RA, Alm EJ. Meta-analysis of gut microbiome studies identifies disease-specific and shared responses. *Nature Communications* 2017.

## Author

Prince Kumar, B.Tech Bioinformatics, SASTRA Deemed University. Supervisor: Dr. N.T. Devika.

## License

No license has been chosen yet. Add one (for example MIT) before others reuse the code.

