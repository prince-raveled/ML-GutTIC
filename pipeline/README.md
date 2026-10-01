# ML-GutTIC classification pipeline

This pipeline carries out the 10 design steps described in `../ML-GutTIC_Methodology_10_steps.docx`, one condition at a time.

**Corrections of 2026-10-01:** see `CHANGES.md` for every problem found in the first CRC run, why it mattered and what changed. Re-run all three scripts.

Requirements: Python with numpy, pandas, scipy, scikit-learn, xgboost, shap, matplotlib and **openpyxl** (Excel tables); R with MMUPHin and vegan.

## Files

| File | Role |
|---|---|
| `guttic_ml.py` | The whole pipeline (Steps 1–10) |
| `guttic_steps.py` | The two preprocessing steps that learn from training data: drop all-zero genera, and CLR with a training pseudocount |
| `make_batchnormal.R` | Builds inputs #3 (MMUPHin, StudyID only) and #4 (MMUPHin, StudyID + Disease) from #1 when they are missing |
| `permanova.R` | Step 10A: PERMANOVA of study and disease |
| `guttic_stats.py` | Statistics branch (Duvallet 2017); independent of the ML code (see below) |
| `check5.py` | Step 9D check 5: compares the finished ML and statistics results (see below) |

## Inputs: one folder per condition

```
<COND>_inputs/
  RA+10%_<COND>.tsv                 #1 uncorrected (primary result)
  RA+batchcovariate+10%_<COND>.tsv  #2 MMUPHin + Disease
  RA+10%+batchnormal_<COND>.tsv     #3 MMUPHin of #1, StudyID only (built automatically if missing)
  RA+10%+batchcovariate_<COND>.tsv  #4 MMUPHin of #1, StudyID + Disease (built automatically if missing)
  metadata_<COND>.tsv               SampleID, StudyID, Disease
```

- #3 and #4 are made the same way from #1 and differ only in the Disease covariate. #2 is the project's own file, made on the full table and then filtered, so it differs from the others in more than one way.
- Files with other names can be given with `--input1`, `--input2`, `--input3`, `--input4` and `--meta`.
- `.xlsx`, `.csv` and `.txt` files are also accepted.
- Tables can have features in rows or in samples in rows; the pipeline detects which.
- A missing input is skipped. #1 is the primary result whenever it is present.

## Run

```
python guttic_ml.py --condition CRC --inputs-dir ../CRC_inputs --out ../results --study-names PRJEB53415=India,PRJNA824020=China
```

Useful options:

- `--case` / `--control`: the Disease labels. The defaults are the condition name and `Healthy`.
- `--id-col`, `--study-col`, `--label-col`: use these if the metadata column names differ.
- `--quick`: smoke test with 1 seed, small grids and 200 bootstraps.
- `--models rf,ridge`: run only some of the models.
- `--inputs 1,3`: run only some of the inputs. The default is all four.
- SHAP runs on mixed CV, both LOSO tests and the within-cohort tests. The 9D checks use only mixed CV and LOSO; within-cohort SHAP adds importance rows and beeswarm plots. Use `--no-within-shap` to skip the within-cohort part.
- `--jobs N`: number of parallel workers. The default is all cores.
- An interrupted run resumes from `<out>/<COND>_RUN/results/_cache`. Use `--fresh` to start again.
- A cached block is reused only if it was made with the same data, test, grid, seeds, class weights, SHAP settings and code version (its stored signature); otherwise it is fitted again.

**Class imbalance (Step 6)** is checked automatically for every test, on the people that test trains on. If the larger group is more than 2× the smaller one, balanced class weights are used for every model except KNN, which cannot take weights. The decision is written to `<input>/class_balance_per_test.csv`.

## Folder layout

All three scripts take the same `--out` (e.g. `FreshStart/results`) and write into one folder per condition:

```
results/
  CRC_RUN/
    results/      guttic_ml.py    (ML, Steps 1-10)
    statistics/   guttic_stats.py (statistics branch)
    check5/       check5.py       (Step 9D check 5)
  T2D_RUN/  ...
  IBD_RUN/  ...
```

A `--quick` test run goes to `<COND>_RUN_quick/` instead.

## ML outputs: `<out>/<COND>_RUN/results/`

- **Whole run:**
  - `data_checks.csv`, `cohorts.csv`: input checks, and case/control counts and the imbalance ratio per cohort.
  - `all_metrics_summary.csv`: every input × test × model.
  - `run_log.txt`, `run_info.json`: the log, and the settings and package versions.
- **Per input folder** (`1_uncorrected/`, `2_MMUPHin_Disease/`, `3_MMUPHin_study_only/`, `4_MMUPHin_Disease_from_1/`, `1_presence_absence/`):
  - `metrics_summary.csv`: mean ± SD over seeds, 95% bootstrap CI of that mean and per-round AUROC. An undefined MCC (everyone called one class) counts as 0; `MCC_set_to_0_seeds` and `undefined_metrics` say how often.
  - `metrics_per_seed.csv`, `auroc_per_round.csv`.
  - `chosen_settings.csv`, `chosen_settings_summary.csv`: the tuned settings, including which scaler was picked and how often, class weights, convergence, and for linear models the number of genera with a non-zero coefficient.
  - `class_balance_per_test.csv`: imbalance ratio and class-weight decision per test.
  - `friedman.csv`, `finner_pairs.csv`, `model_ranks.csv`, `best_model_selected_and_confirmed.csv`.
  - `shap_importance.csv`, `key_genera.csv`: the Step 9 results and the 9D labels (check 4 counts only models whose LOSO AUROC CI is above 0.5).
  - `figures/shap_rank_heatmap.xlsx`: every genus in the heatmap table, unclassified ones included (the figure shows classified genera only).
  - `permanova.csv`.
  - `figures/`: ROC and precision–recall curves, critical-difference diagrams, **model-comparison plots** (`model_auroc_<test>.png`: AUROC of all models with 95% CI, best model highlighted; `model_auroc_all_tests.png`), SHAP beeswarms (colour = relative abundance) and the SHAP rank heatmap.
- **`input_comparison/`** (Step 10B): #2, #3 and #4 each against #1, plus #4 against #3 (the Disease covariate alone). Contains AUROC differences, the Wilcoxon test across models, overlap of supported genera, and figures.

## Statistics branch (`guttic_stats.py`) and check 5 (`check5.py`)

**Statistics.** Independent of the ML code: it reads only the input tables and metadata, and takes a few seconds.

```
python guttic_stats.py --condition CRC --inputs-dir ../CRC_inputs --out ../results --input1 ... --input2 ... --meta ... --study-names PRJEB53415=India,PRJNA824020=China
```

- **Method:** Duvallet et al. 2017, as in their paper and code (github.com/cduvallet/microbiomeHD).
  - Each study is analysed on its own; studies are never pooled. Within a study, only genera present in that study are tested.
  - Kruskal–Wallis per genus on relative abundance (`scipy.stats.mstats.kruskalwallis`; p = 1 if the test fails).
  - BH FDR within each study; significant if q < 0.05.
  - Direction from the group means: enriched or depleted in patients.
  - Consistently associated = significant in the same direction in at least two studies.
- **Checked:** identical to Duvallet's own functions on all four inputs and both studies.
- **Tables:** used as supplied (no re-closure). #3 and #4 must exist; the ML run builds them.
- **Output:** `<out>/<COND>_RUN/statistics/`, one folder per input:
  - `kruskal_wallis_per_study.csv`
  - `per_study_summary.csv` (including the percentage of significant genera enriched in patients)
  - `consistency_across_studies.csv`
  - `figures/signed_q_heatmap.png`: classified genera significant in at least one study; red = higher in patients, blue = higher in controls, faded = not significant, white = not present; a last column marks genera consistent across studies (Duvallet Fig. 3a). Every significant genus, unclassified included, is in `signed_q_heatmap.xlsx`.
  - `alpha_diversity_per_study.csv`: richness and Shannon diversity, patients vs controls, per study (Mann–Whitney).
  - plus, for all inputs together, `figures/per_study_summary.png`: significant genera per study and the percentage enriched in patients (Duvallet Fig. 2b)
- Rerunning overwrites the same files; the tables come out identical because the tests involve no randomness.

**Check 5.** The only place the two branches meet; run it after both. It reads `results/` and `statistics/` inside `<COND>_RUN/`, changes neither, and writes `check5/`.

```
python check5.py --condition CRC --out ../results
```

- **Rule:** passes when the genus is consistently associated in the statistics and the direction matches the ML direction ("toward case" = enriched in patients).
- **Key genera:** "supported (pending statistics)" genera that pass become key genera.
