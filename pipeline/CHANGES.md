# Corrections and additions (2026-10-01)

These changes follow a full review of the first CRC run (`results/CRC_RUN`, 2026-09).
For each problem: what was wrong, how we know, why it matters, and what changed.
**All results must be regenerated**: run `guttic_ml.py`, then `guttic_stats.py`, then `check5.py`.
Old cached blocks are refitted automatically; the new cache signature no longer matches them.

Severity: 🔴 changed reported numbers or labels · 🟠 weakened a conclusion or check · 🟡 minor / housekeeping

---

## New outputs (requested)

### N1. Model-comparison figure for every test
- **Files:** `results/<input>/figures/model_auroc_<test>.png`. With two cohorts that's 5 figures: mixed CV, within India, within China, and the two LOSO directions. There is also `model_auroc_all_tests.png`, with all tests side by side.
- **Layout:** the 10 models on the y axis, best at the top. The x axis is AUROC.
  - The dot is the mean of the 5 seeds.
  - The line is the 95% bootstrap CI of that mean.
  - The dashed line is chance (0.5).
  - The value (mean ± SD) is printed on the right.
- **Best model:** the one with the highest mean, coloured and labelled "(best)". Overlapping CIs mean the models aren't clearly different.
- **Why:** the best model per test was in `metrics_summary.csv` but was never shown in a figure.

### N2. Heatmaps: everything goes to Excel, unclassified genera are left out of the plot
- **SHAP rank heatmap** (`shap_rank_heatmap.png`):
  - `shap_rank_heatmap.xlsx` lists every genus in the top 20 of at least one model, unclassified ones included. It has 3 sheets: SHAP rank, direction, and mean |SHAP| per model. Columns flag `unclassified`, give the full taxonomy and count `models_in_top20`.
  - The figure shows classified genera only.
- **Statistics heatmap** (`statistics/<input>/figures/signed_q_heatmap.png`):
  - `signed_q_heatmap.xlsx` lists every significant genus, unclassified included.
  - The figure shows classified genera only.
- Excel needs `openpyxl` (`pip install openpyxl`). Without it, a CSV with the same table is written instead.

---

## A. Calculation problems

### A1 🔴 SVM scores were pooled across folds without calibration
- **Was:** `SVC` gives no probabilities, so its raw decision value was used.
  - That value is on a different scale in every fold, yet all folds of a seed are ranked together (Step 7C).
  - The class cut-off was decision > 0, not probability > 0.5 as the methodology says.
- **Evidence:**
  - In fold 1 of seed 12345, tuning picked C=0.001 and all 30 people scored about −1.0.
  - That seed's mixed-CV AUROC was 0.743, versus 0.83–0.86 for the other seeds.
  - Within China: 0.659 pooled versus 0.816 averaged per round.
  - The CI (0.66–0.82) sat below the mean (0.825).
- **Now:** SVM is wrapped in `CalibratedClassifierCV(method="sigmoid", cv=inner stratified 5-fold, ensemble=False)` (Platt scaling).
  - Scores are calibrated probabilities on one scale, and the cut-off is 0.5, like every other model.
  - Grid names are now `model__estimator__C` / `model__estimator__gamma`. The values are unchanged.
  - SHAP for SVM now explains the probability of CRC, not the decision value.

### A2 🔴 MCC means silently skipped undefined seeds
- **Was:** when a model called everyone one class, MCC was 0/0 = NaN. `mean()` then skipped that seed, so MCC was inflated for exactly the worst models.
- **Evidence:** #2, train China → test India, SVM had sensitivity 0.065 but mean MCC 0.394.
- **Now:**
  - An undefined MCC is set to **0**, as scikit-learn's `matthews_corrcoef` does.
  - The number of such seeds is reported in `MCC_set_to_0` (per seed) and `MCC_set_to_0_seeds` (summary).
  - Metrics that can still be undefined (precision, NPV) are listed in `undefined_metrics`, with how many seeds were defined, e.g. `precision (3/5 seeds)`.

### A3 🔴 The supported-genera overlap dropped unclassified genera
- **Was:** `genus_key()` returned nothing for "unclassified …", so `supported_genera_overlap.csv` reported #4 as having 0 supported genera. It actually had 1 (unclassified Pasteurellaceae).
- **Now:** unclassified genera are counted and matched by name. #1, #3 and #4 share the same features, and #2 has no unclassified genera.

### A4 🟠 The 95% CI came from one seed while the mean came from five
- **Was:** the bootstrap CI used seed 12345's predictions only. In 2 rows the 5-seed mean fell outside its own CI, and check 1 rests on this CI.
- **Now:** people are resampled (each class separately). In each resample the AUROC/AUPRC of all 5 seeds is computed on the same people and averaged. The CI therefore belongs to the reported 5-seed mean.

### A5 🟠 LOSO "5 seeds" are not independent repeats (documented, not a code change)
- In LOSO the train/test split never changes, so seeds vary only tuning and model randomness. XGBoost and HGB have no randomness there, so their LOSO SD is exactly 0.
- The new CI (A4) resamples people, so LOSO uncertainty is now visible in the CI. Treat the LOSO SD as tuning noise only.

## B. Key-genus (SHAP) logic

### B1 🔴 Check 4 counted models that fail across cohorts
- **Was:** which models count was decided from mixed CV only. A model at AUROC 0.37 across cohorts (HGB, China → India) could still count toward "holds across cohorts".
- **Now** (`CHECK4_LOSO_MUST_WORK = True`):
  - A model counts in check 4 only if its AUROC CI is above 0.5 in **every** LOSO test.
  - The number needed is unchanged: half of the models passing check 1.
- **New columns** in `key_genera.csv`:
  - `check4_models_working_in_LOSO`
  - `check4_models_consistent_any` (the old count)
  - `check4_models_consistent_across_cohorts` (the new count, used for the label)
  - `check4_models_needed`
- **Be aware:** in the first CRC run on #1, only ridge and MLP had a CI above 0.5 in both LOSO directions. Expect check 4, and so the "supported" labels, to become much rarer. That is the honest result. Set the constant to `False` to reproduce the old rule.

### B2 🟠 Permutation SHAP used one permutation per person
- **Was:** `max_evals = 2p+1` gives exactly one forward+backward permutation (checked in the SHAP 0.52 source). SHAP's default is 10. Single values for SVM/KNN/MLP were noisy.
- **Now:** `max_evals = 10 × (2p+1)` (`PERM_PERMUTATIONS = 10`). All background people are used (`max_samples = len(bg)`). This is slower; the run time is longer for these 3 models.

### B3 🟠 SHAP direction and beeswarm colours mixed scales
- **Was:** each fold picks its own scaler (z-score or min–max). The values used for the direction test and the beeswarm colours were those transformed values, stacked across folds with different scales.
- **Now:** the stored values are the **raw relative abundances**, the same scale in every fold.
  - "Toward CRC" now means higher abundance pushes toward CRC.
  - Beeswarm colour = relative abundance, for every model.
  - The SHAP values themselves are unchanged (still on the scale the model sees).

### B4 🟡 Top-20 ties filled up with zero-importance genera
- **Was:** when a model used fewer than 20 genera, genera with importance 0 entered its top 20 in index order. It happened once (#2, China → India, elastic net, Vescimonas); no label changed.
- **Now:** only genera with importance > 0 can be in a top 20 (`top_k()`).

## C. Tuning grids

### C1 🟠 Many tuned values sat on the edge of the grid
- **Evidence:** across 375 rounds per model:
  - XGBoost picked 300 trees, the minimum, 365 times.
  - HGB picked depth 3 every time. Its default `min_samples_leaf=20` allows at most 2 leaves on 48 training people, so every depth built the same model.
  - KNN's most common pick was k = 21, the maximum.
  - Ridge picked C = 1e-4, the minimum, 29 times.
- **Now:** every original value is kept, and options are added beyond each edge:
  - XGBoost: `n_estimators` 100 added, `max_depth` 2 added.
  - HGB: `max_iter` 100 added, `min_samples_leaf` 5/10/20 now tuned.
  - KNN: k up to 31.
  - Ridge, LASSO and elastic net: C down to 1e-6.
- The grid comment in `guttic_ml.py` says which values extend Garach Vélez's grid and why. Update Step 5 of the methodology to match.

### C2 🟡 SVM gamma "scale" and "auto" are identical after z-scoring
- After z-scoring, the data's variance is exactly 1, so both options give the same gamma. The data confirms it: 75 z-score rounds picked "scale", 0 picked "auto".
- Kept as is: it only costs time and is a real choice under min–max. Documented here.

### C3 🟠 LASSO is barely penalised in most rounds
- **Evidence:** in 65% of rounds C was 78 or higher, and LASSO kept 250–275 of 275 genera. That contradicts "LASSO selects genera".
- **Now:** for ridge, LASSO and elastic net, every round records `n_genera_nonzero_coef`. `chosen_settings_summary.csv` reports the median and range per test. The grid is not capped (tuning still picks by AUROC), but the methodology text should be changed to match what the column shows.

## D. Data and design

### D1 🟠 Batch correction sees the held-out cohort (documented)
- #3 and #4 are corrected using all 149 people before any split. In LOSO the held-out cohort's data shaped the correction; for #4, its labels did too. This is why #1 is primary. Add the unlabelled part (#3) to the limitations.

### D2 🟠 #2 differs from #4 in several ways at once (documented)
- #2 keeps only named genera that are ≥10% prevalent in **both** cohorts (118), was corrected before filtering, and is not re-scaled (sample totals 0.31–0.97). Its gains can't be credited to batch correction alone.

### D3 🟠 Richness differs between groups (new output)
- In India, CRC samples carry more genera (median 145 vs 115). China shows the opposite trend.
- **New:** `statistics/<input>/alpha_diversity_per_study.csv` gives richness and Shannon per study, patients vs controls, with Mann–Whitney p. Report it next to the "% enriched in patients" result.

### D4 🟠 The q-value depends on all the other genera (new output)
- Fusobacterium_C's raw p in China hardly changed (0.00024 on #1 vs 0.00022 on #3), but q went from 0.052 to 0.024 because other genera's p-values moved.
- **New:** `consistency_across_studies.csv` has the raw `p_<study>` next to `q_<study>`.

## E. Statistics

### E1 🟠 The Holm p = 0.045 results were at the floor
- With 10 models and 23 comparisons, 0.045 is the smallest Holm p possible.
- **New columns** in `wilcoxon_across_models.csv`: `smallest_possible_p` and `smallest_possible_p_holm`. A p_holm equal to the floor means "every model moved the same way", not "a large effect".

### E3 🟠 Class weights were decided once, from the pooled data
- **Was:** the pooled ratio decided weights for every test. A strongly imbalanced single cohort (T2D's PRJNA823864 is 73:30) would never be weighted.
- **Now:** decided **per test**, from the people that test trains on. See `results/<input>/class_balance_per_test.csv`, and the `class_weights` column of `chosen_settings.csv`. CRC is unaffected (every ratio is below 2).

## G. Robustness and housekeeping

- **G1 🟠 The cache could reuse stale results.**
  - **Was:** the cache file name recorded input, model and test only. Changing a grid or rebuilding #3 without `--fresh` silently reused old results.
  - **Now:** each block stores a signature (data, test, grid, seeds, class weights, SHAP settings, `CODE_VERSION`). A block is reused only if the signature matches.
- **G2 🟡 Warnings were hidden.**
  - **Was:** convergence warnings and *all* `UserWarning`s were suppressed.
  - **Now:** nothing is suppressed. Whether the final refitted model converged is recorded per round in `refit_not_converged`.
- **G3 🟡 The two branches read inputs differently.** `guttic_stats.py` now reads exactly like `guttic_ml.py`: the same label-column list, `#` comment rows skipped in Excel files, and a UTF-8 BOM tolerated.
- **F6 🟡 R versions were not recorded.** The R scripts' version line (MMUPHin / vegan / R) is now saved in `run_info.json` under `"R"`. `permanova.R` prints it.
- **G4 🟡 Stale paths.**
  - `report_tools/build_guide.py` no longer hard-codes `D:\...`. It takes the run folder as an argument and describes the new figures. Its "What the whole analysis found" text is hand-written from the first run; update it.
  - `CRC_inputs/make_RA+10%+batchnormal_CRC.R` now points at the files that exist.
- **G5 🟡 Committed junk.** The Word lock file and `__pycache__` are removed; `.gitignore` added.

## Methodology text to update (not code)

- **Step 4:** don't claim LASSO and elastic net select genera; cite `n_genera_nonzero_coef`.
- **Step 5:** list the grid extensions (C1).
- **Step 6:** class weights are decided per test.
- **Step 7:**
  - SVM is Platt-calibrated, so every model gives a probability with a 0.5 cut-off.
  - Undefined MCC is set to 0.
  - The CI is for the 5-seed mean.
- **Step 9:**
  - 10 permutations.
  - Direction is measured on raw abundance.
  - Check 4 counts only models that work in LOSO.
  - [9] should cite the Python `shap` package, not kernelshap (R).
- **Duvallet [1]:** cite for stratified 5-fold, seed 12345, 1,000 trees, within-study models, the 0.5 cut-off and kappa. Don't cite for "5 seeds", "mixed CV" or "300/500/1,000 trees". Duvallet averaged per-fold ROC curves rather than pooling predictions.
- **Limitations:**
  - no age/sex/BMI covariates;
  - richness differs between CRC and controls (D3);
  - most cited studies are shotgun, not 16S;
  - #3 also sees the held-out cohort (D1).
