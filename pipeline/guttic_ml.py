#!/usr/bin/env python3
"""
ML-GutTIC classification pipeline (FreshStart design, Steps 1-10).

One run analyses one condition (e.g. CRC). For every input table it applies:

  1  Learning table   X = samples x features (relative abundance),
                      y = case 1 / control 0, cohort = StudyID
  2  Validation       mixed 5-fold CV (India + China mixed) x 5 seeds;
                      leave-one-study-out (LOSO); within-cohort 5-fold CV;
                      study-to-study transfer when there are 3+ cohorts
  3  Model input      A: drop features that are zero in every training sample
                      B: tree models get relative abundance; the other six get
                         CLR followed by a scaler (z-score or min-max)
                      C: CLR pseudocount = half the smallest non-zero training value
                      Everything is learned on training samples only.
  4  Models           random forest, extra trees, XGBoost, HistGradientBoosting,
                      ridge, LASSO, elastic net, SVM (RBF), KNN, MLP
  5  Tuning           nested grid search (inner stratified 5-fold, AUROC);
                      the scaler is part of the grid for the six CLR models
  6  Class balance    automatic, per test: balanced class weights only if the
                      imbalance ratio (larger / smaller class) of the people
                      that test trains on is above 2
  7  Scoring          AUROC, AUPRC, TP/FP/TN/FN, sensitivity, specificity,
                      precision, NPV, F1, balanced accuracy, MCC (+unitMCC),
                      Cohen's kappa; cut-off 0.5 on the probability (SVM is
                      Platt-calibrated); all predictions of a seed scored at
                      once; mean +/- SD over the 5 seeds; 95% bootstrap CI of
                      that 5-seed mean; per-round AUROC as supplement;
                      model-comparison plot (all models, every test)
  8  Comparison       ranks, Friedman + Finner post hoc, critical-difference
                      diagram; best model chosen within one cohort and
                      confirmed on the other(s)
  9  Key genera       SHAP (Tree / Linear / Permutation explainer, 10
                      permutations) on test samples with training background;
                      top 20, direction (on raw abundance), stability,
                      agreement, cross-cohort check (only models that work in
                      LOSO count); 9D labels; rank heatmap (+ Excel table)
  10 Checks           PERMANOVA per input; input comparison (#2, #3 and #4 each
                      vs #1, and #4 vs #3); presence/absence input on #1

Inputs, one folder per condition (e.g. CRC_inputs/):
  RA+10%_<COND>.tsv                 #1 uncorrected (primary result)
  RA+batchcovariate+10%_<COND>.tsv  #2 MMUPHin with the Disease covariate (project file)
  RA+10%+batchnormal_<COND>.tsv     #3 MMUPHin of #1, StudyID only
  RA+10%+batchcovariate_<COND>.tsv  #4 MMUPHin of #1, StudyID + Disease
                                    (#3 and #4 are built from #1 with make_batchnormal.R
                                    if missing; they differ only in the Disease covariate)
  metadata_<COND>.tsv               SampleID, StudyID, Disease
  .xlsx / .csv / .txt versions are also accepted.

Usage:
  python guttic_ml.py --condition CRC --inputs-dir ../CRC_inputs --out ../results \
      --study-names PRJEB53415=India,PRJNA824020=China
  python guttic_ml.py ... --quick          # fast smoke test (1 seed, small grids)
  Output: <out>/<COND>_RUN/results/ (the statistics and check 5 go next to it, in
  <out>/<COND>_RUN/statistics/ and <out>/<COND>_RUN/check5/).
  Interrupted runs resume from the cache in <out>/<COND>_RUN/results/_cache (use --fresh to redo).
"""
import argparse
import glob
import hashlib
import json
import logging
import math
import pickle
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scipy.stats import friedmanchisquare, norm, spearmanr, wilcoxon  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,  # noqa: E402
                              RandomForestClassifier)
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, confusion_matrix,  # noqa: E402
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from guttic_steps import CLR, DropAllZero  # noqa: E402

HERE = Path(__file__).resolve().parent
LOG = logging.getLogger("guttic")
R_VERSIONS = {}                          # R / MMUPHin / vegan versions, filled when R scripts run

# ------------------------------------------------------------------ design ---
SEEDS = [12345, 1, 7, 2024, 99]          # Step 2 (12345 = Duvallet's default seed)
PRIMARY_SEED = 12345
N_OUTER = 5                              # Step 2: 5-fold
N_INNER = 5                              # Step 5D: inner 5-fold
MIN_PER_CLASS = 10                       # a cohort needs >= 10 per class for within-cohort CV
CUTOFF = 0.5                             # Step 7B (the models' own predicted class)
N_BOOT = 2000                            # Step 7D
IMBALANCE_LIMIT = 2.0                    # Step 6: weights on if larger/smaller > 2
TOP_K = 20                               # Step 9C
CHECK2_SEEDS = 4                         # Step 9D: top 20 in >= 4 of 5 seeds
CHECK34_FRACTION = 0.5                   # Step 9D: >= half of the passing models
CHECK3_TYPES = 2                         # Step 9D: >= 2 model types
PERM_BACKGROUND = 100                    # Step 9B: background samples for Permutation SHAP
PERM_PERMUTATIONS = 10                   # Step 9B: permutations per person (SHAP's own default)
CHECK4_LOSO_MUST_WORK = True             # Step 9D check 4: count a model only if its LOSO AUROC CI > 0.5
CODE_VERSION = "2026-10-01"              # part of the cache signature: bump to force refits

MODELS = ["rf", "et", "xgb", "hgb", "ridge", "lasso", "enet", "svm", "knn", "mlp"]
MODEL_NAMES = {"rf": "Random forest", "et": "Extra trees", "xgb": "XGBoost",
               "hgb": "HistGradientBoosting", "ridge": "Ridge", "lasso": "LASSO",
               "enet": "Elastic net", "svm": "SVM (RBF)", "knn": "KNN", "mlp": "MLP"}
MODEL_TYPE = {"rf": "tree", "et": "tree", "xgb": "tree", "hgb": "tree",
              "ridge": "linear", "lasso": "linear", "enet": "linear",
              "svm": "kernel", "knn": "distance", "mlp": "neural"}
TREE = {"rf", "et", "xgb", "hgb"}
LINEAR = {"ridge", "lasso", "enet"}

# Step 5B grids. Garach Velez 2025 (Table 2 / code); RF and extra-trees tree
# counts raised to 300/500/1000 (Duvallet, Lee: 1000; within Sun's 100-1000);
# HistGradientBoosting and extra trees borrow the nearest Garach Velez grid;
# elastic-net L1 mix and MLP grid points are ours (MLP ranges from Sun 2025).
# Extensions (first CRC run, 2026-09): options were added wherever the tuned
# value sat on the edge of the grid in most rounds, so the search could go
# further in that direction - C down to 1e-6 (ridge picked 1e-4 in 29/375
# rounds), 100 XGBoost trees and depth 2 (300 trees in 365/375), HGB
# min_samples_leaf 5/10 and 100 iterations (its default leaf minimum of 20 made
# every depth identical on small training sets), KNN k up to 31 (k=21 was the
# most common pick). Every original grid value is kept.
C_GRID = [1e-6, 1e-5] + [float(c) for c in np.logspace(-4, 4, 20)]
GRIDS = {
    "rf": {"model__n_estimators": [300, 500, 1000], "model__max_features": ["sqrt", "log2"],
           "model__max_depth": [None, 3, 5, 7, 8]},
    "et": {"model__n_estimators": [300, 500, 1000], "model__max_features": ["sqrt", "log2"],
           "model__max_depth": [None, 3, 5, 7, 8]},
    "xgb": {"model__max_depth": [2, 3, 5, 7, 8], "model__n_estimators": [100, 300, 500, 800]},
    "hgb": {"model__max_depth": [3, 5, 7, 8], "model__max_iter": [100, 300, 500, 800],
            "model__min_samples_leaf": [5, 10, 20]},
    "ridge": {"model__C": C_GRID},
    "lasso": {"model__C": C_GRID},
    "enet": {"model__C": C_GRID, "model__l1_ratio": [0.1, 0.5, 0.9]},
    # SVM is wrapped in CalibratedClassifierCV (see build_model), hence "estimator__"
    "svm": {"model__estimator__C": [0.001, 0.1, 1, 10, 100, 1000],
            "model__estimator__gamma": ["scale", "auto"]},
    "knn": {"model__n_neighbors": list(range(7, 32, 2)), "model__weights": ["uniform", "distance"]},
    "mlp": {"model__hidden_layer_sizes": [(32,), (64,), (32, 32), (64, 32)],
            "model__alpha": [1e-5, 1e-3, 1e-1], "model__learning_rate_init": [1e-4, 1e-3, 1e-2]},
}
QUICK_GRIDS = {
    "rf": {"model__n_estimators": [100], "model__max_depth": [None, 5]},
    "et": {"model__n_estimators": [100], "model__max_depth": [None, 5]},
    "xgb": {"model__max_depth": [3], "model__n_estimators": [100]},
    "hgb": {"model__max_depth": [3], "model__max_iter": [100], "model__min_samples_leaf": [5, 20]},
    "ridge": {"model__C": [0.1, 10]}, "lasso": {"model__C": [0.1, 10]},
    "enet": {"model__C": [0.1, 10], "model__l1_ratio": [0.5]},
    "svm": {"model__estimator__C": [1, 10]}, "knn": {"model__n_neighbors": [7, 11]},
    "mlp": {"model__hidden_layer_sizes": [(32,)], "model__alpha": [1e-3]},
}

METRICS = ["AUROC", "AUPRC", "TP", "FP", "TN", "FN", "sensitivity", "specificity",
           "precision", "NPV", "F1", "balanced_accuracy", "MCC", "unitMCC", "kappa"]


# ================================================================ helpers ===
def run_folder(out, condition, quick=False):
    """<out>/<COND>_RUN: one folder per condition holding results/, statistics/ and check5/."""
    return Path(out) / f"{condition}_RUN{'_quick' if quick else ''}"


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def sd(values):
    values = [v for v in values if v == v]
    return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")


def holm(pvalues):
    """Holm step-down adjustment (family-wise error)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    order = np.argsort(p[ok])
    m = ok.sum()
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][order]))
    out_ok = np.empty(m)
    out_ok[order] = adj
    out[ok] = out_ok
    return out


def find_rscript():
    exe = shutil.which("Rscript")
    if exe:
        return exe
    hits = sorted(glob.glob(r"C:\Program Files\R\R-*\bin\Rscript.exe"))
    return hits[-1] if hits else None


def setup_logging(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "run_log.txt", "a", "utf-8")):
        h.setFormatter(fmt)
        LOG.addHandler(h)


# =========================================================== Step 1: data ===
ID_COLS = ["SampleID", "sampleid", "sample_id", "#SampleID", "Sample", "sample", "Run", "run_accession"]
STUDY_COLS = ["StudyID", "studyid", "study_id", "Study", "study", "BioProject", "bioproject"]
LABEL_COLS = ["Disease", "disease", "Condition", "condition", "Group", "group", "Status", "status"]


def _skip_comment_lines(path):
    """BIOM-exported tables start with '# Constructed from biom file' before the
    '#OTU ID' header row; count the comment lines to skip."""
    n = 0
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            if line.startswith("#") and not line.upper().startswith("#OTU"):
                n += 1
                continue
            break
    return n


def read_table(path):
    """Read an abundance table (tsv/txt/csv/xlsx) with feature or sample names
    in the first column. Orientation is fixed later against the metadata."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        raw = pd.read_excel(path, header=None)
        start = 0
        while (isinstance(raw.iat[start, 0], str) and raw.iat[start, 0].startswith("#")
               and not raw.iat[start, 0].upper().startswith("#OTU")):
            start += 1
        df = pd.read_excel(path, header=start, index_col=0)
    else:
        sep = "," if path.suffix.lower() == ".csv" else "\t"
        df = pd.read_csv(path, sep=sep, skiprows=_skip_comment_lines(path), index_col=0)
    df.index = df.index.map(lambda v: str(v).strip())
    df.columns = df.columns.map(lambda v: str(v).strip())
    return df.apply(pd.to_numeric, errors="coerce")


def _pick(columns, wanted, override, what):
    if override:
        if override not in columns:
            raise SystemExit(f"metadata has no column '{override}' ({what})")
        return override
    for c in wanted:
        if c in columns:
            return c
    raise SystemExit(f"cannot find the {what} column in the metadata; use --{what}-col")


def read_metadata(path, args):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        meta = pd.read_excel(path)
    else:
        meta = pd.read_csv(path, sep="," if path.suffix.lower() == ".csv" else "\t")
    meta.columns = [str(c).strip() for c in meta.columns]
    cols = {
        _pick(meta.columns, ID_COLS, args.id_col, "id"): "SampleID",
        _pick(meta.columns, STUDY_COLS, args.study_col, "study"): "StudyID",
        _pick(meta.columns, LABEL_COLS, args.label_col, "label"): "Disease",
    }
    meta = meta.rename(columns=cols)
    for c in ("SampleID", "StudyID", "Disease"):
        meta[c] = meta[c].astype(str).str.strip()
    dup = meta["SampleID"].duplicated()
    if dup.any():
        LOG.info(f"  metadata: {int(dup.sum())} duplicated SampleID rows dropped (first kept)")
        meta = meta[~dup]
    return meta.set_index("SampleID")


def display_name(feature):
    """Readable feature name: the genus, or 'unclassified <lowest named rank>'."""
    text = str(feature).strip()
    parts = [p.strip() for p in text.split(";") if p.strip()]
    if len(parts) <= 1:
        return text
    named = [p.split("__", 1)[1] for p in parts if "__" in p and p.split("__", 1)[1]]
    last = parts[-1]
    if last.startswith("g__") and len(last) > 3:
        return last[3:]
    return f"unclassified {named[-1]}" if named else text


def genus_key(name):
    """Name used to match features between inputs. Unclassified genera are kept
    (they used to be dropped, which under-counted the supported genera of an
    input); #1, #3 and #4 share the same features and display names, and #2
    has no unclassified genera, so the readable name matches correctly."""
    return name


def is_unclassified(name):
    return str(name).startswith("unclassified")


@dataclass
class Dataset:
    key: str                      # input1 / input2 / input3 / input4 / presence
    label: str                    # e.g. "#1 uncorrected"
    X: np.ndarray                 # samples x features
    y: np.ndarray                 # 1 case, 0 control
    study: np.ndarray             # StudyID per sample
    samples: list
    features: list                # original feature identifiers
    names: list                   # readable names (unique)
    source: str = ""
    kind: str = "abundance"       # abundance | presence
    checks: dict = field(default_factory=dict)


def make_dataset(key, label, path, meta, args):
    tab = read_table(path)
    ids = set(meta.index)
    if len(set(tab.index) & ids) > len(set(tab.columns) & ids):
        tab = tab.T                                   # samples were rows
    in_meta = [s for s in tab.columns if s in ids]
    not_in_meta = [s for s in tab.columns if s not in ids]
    labels = meta.loc[in_meta, "Disease"]
    keep = [s for s in in_meta if labels[s] in (args.case, args.control)]
    other = sorted(set(labels) - {args.case, args.control})
    tab = tab[keep]
    names, seen = [], {}
    for f in tab.index:
        n = display_name(f)
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n} [{seen[n]}]")
    totals = tab.sum(axis=0)
    checks = {
        "input": label, "file": str(path), "features": tab.shape[0], "samples": tab.shape[1],
        "missing_values": int(tab.isna().sum().sum()), "negative_values": int((tab < 0).sum().sum()),
        "features_zero_everywhere": int((tab.fillna(0) == 0).all(axis=1).sum()),
        "samples_not_in_metadata": len(not_in_meta), "other_labels_excluded": ", ".join(other),
        "sample_total_min": round(float(totals.min()), 4), "sample_total_max": round(float(totals.max()), 4),
        "metadata_samples_missing_from_table": int(len(ids - set(tab.columns))),
    }
    if checks["missing_values"] or checks["negative_values"]:
        raise SystemExit(f"{label}: {checks['missing_values']} missing and "
                         f"{checks['negative_values']} negative values in {path}")
    y = (meta.loc[keep, "Disease"] == args.case).astype(int).to_numpy()
    study = meta.loc[keep, "StudyID"].to_numpy()
    return Dataset(key, label, tab.T.to_numpy(dtype=float), y, study, list(keep),
                   list(tab.index), names, source=str(path), checks=checks)


def locate_inputs(args):
    d, c = Path(args.inputs_dir), args.condition

    def find(prefix):
        for ext in (".tsv", ".txt", ".csv", ".xlsx"):
            p = d / f"{prefix}{ext}"
            if p.exists():
                return p
        return None

    return {"input1": Path(args.input1) if args.input1 else find(f"RA+10%_{c}"),
            "input2": Path(args.input2) if args.input2 else find(f"RA+batchcovariate+10%_{c}"),
            "input3": Path(args.input3) if args.input3 else find(f"RA+10%+batchnormal_{c}"),
            "input4": Path(args.input4) if args.input4 else find(f"RA+10%+batchcovariate_{c}"),
            "meta": Path(args.meta) if args.meta else find(f"metadata_{c}")}


def build_from_input1(path1, meta, target, covariate=None):
    """Create #3 (covariate None: StudyID only) or #4 (covariate "Disease") from #1
    with MMUPHin via make_batchnormal.R."""
    name = "#4" if covariate else "#3"
    rscript = find_rscript()
    if rscript is None:
        LOG.info(f"  {name} missing and Rscript not found: skipping input {name}")
        return None
    tab = read_table(path1)
    if len(set(tab.index) & set(meta.index)) > len(set(tab.columns) & set(meta.index)):
        tab = tab.T
    tab = tab[[s for s in tab.columns if s in meta.index]]
    with tempfile.TemporaryDirectory() as tmp:
        t_in, t_meta, t_out = (Path(tmp) / n for n in ("table.tsv", "meta.tsv", "out.tsv"))
        tab.rename_axis("feature").to_csv(t_in, sep="\t")
        cols = ["StudyID"] + ([covariate] if covariate else [])
        m = meta.loc[tab.columns, cols].reset_index(drop=True)
        m.insert(0, "SampleID", list(tab.columns))
        m.to_csv(t_meta, sep="\t", index=False)
        run = subprocess.run([rscript, str(HERE / "make_batchnormal.R"), str(t_in), str(t_meta), str(t_out)]
                             + ([covariate] if covariate else []), capture_output=True, text=True)
        if run.returncode != 0:
            LOG.info(f"  MMUPHin failed for {name}: {run.stderr[-800:]}")
            return None
        if run.stdout.strip():                         # "MMUPHin x.y.z | R version ..."
            R_VERSIONS["make_batchnormal.R"] = run.stdout.strip().splitlines()[-1]
        adj = pd.read_csv(t_out, sep="\t", index_col=0)
    what = f"covariates = {covariate}" if covariate else "no covariates"
    with open(target, "w", encoding="utf-8", newline="") as fh:
        fh.write(f"# MMUPHin adjust_batch (batch = StudyID, {what}) of {Path(path1).name}\n")
        adj.index.name = "#OTU ID"
        adj.to_csv(fh, sep="\t")
    LOG.info(f"  built input {name} with MMUPHin (StudyID{' + ' + covariate if covariate else ' only'}): "
             f"{target.name}")
    return target


# ====================================================== Step 2: the tests ===
@dataclass
class Test:
    name: str
    kind: str                  # mixed | loso | within | s2s
    cv: bool                   # 5-fold inside `subset`, otherwise one fixed split
    subset: np.ndarray = None
    train: np.ndarray = None
    test: np.ndarray = None
    train_cohorts: tuple = ()


def build_tests(study, y, names):
    cohorts = sorted(set(study))
    tests = [Test("mixed CV", "mixed", True, subset=np.ones(len(y), bool), train_cohorts=tuple(cohorts))]

    def ok(mask, need):
        return min((y[mask] == 1).sum(), (y[mask] == 0).sum()) >= need

    name = {c: names.get(c, c) for c in cohorts}
    if len(cohorts) >= 2:
        for h in cohorts:
            tr, te = study != h, study == h
            if ok(tr, N_INNER) and ok(te, 1):
                tests.append(Test(f"LOSO: {name[h]} held out", "loso", False, train=tr, test=te,
                                  train_cohorts=tuple(c for c in cohorts if c != h)))
    for s in cohorts:
        m = study == s
        if ok(m, MIN_PER_CLASS):
            tests.append(Test(f"within {name[s]}", "within", True, subset=m, train_cohorts=(s,)))
    if len(cohorts) >= 3:
        for a in cohorts:
            for b in cohorts:
                if a != b and ok(study == a, N_INNER) and ok(study == b, 1):
                    tests.append(Test(f"{name[a]} -> {name[b]}", "s2s", False, train=study == a,
                                      test=study == b, train_cohorts=(a,)))
    return tests


def splits(test, y, seed):
    if test.cv:
        idx = np.where(test.subset)[0]
        skf = StratifiedKFold(N_OUTER, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(idx, y[idx])):
            yield fold, idx[tr], idx[te]
    else:
        yield 0, np.where(test.train)[0], np.where(test.test)[0]


# ========================================= Steps 3-5: models and pipelines ===
def build_model(key, seed):
    if key == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=1)
    if key == "et":
        return ExtraTreesClassifier(random_state=seed, n_jobs=1)
    if key == "xgb":
        return XGBClassifier(learning_rate=0.3, tree_method="hist", eval_metric="logloss",
                             random_state=seed, n_jobs=1)
    if key == "hgb":
        return HistGradientBoostingClassifier(early_stopping=False, random_state=seed)
    if key == "ridge":                                   # l1_ratio 0 = L2 (scikit-learn >= 1.8)
        return LogisticRegression(l1_ratio=0.0, solver="lbfgs", max_iter=5000, random_state=seed)
    if key == "lasso":                                   # l1_ratio 1 = L1
        return LogisticRegression(l1_ratio=1.0, solver="saga", max_iter=5000, random_state=seed)
    if key == "enet":
        return LogisticRegression(l1_ratio=0.5, solver="saga", max_iter=5000, random_state=seed)
    if key == "svm":
        # SVC gives no probabilities, and its raw decision values are on a
        # different scale in every fold, so pooling them across folds (Step 7C)
        # distorted the AUROC (e.g. a C=0.001 fold scored every person ~-1.0).
        # Platt scaling inside the training data turns them into calibrated
        # probabilities, so SVM is scored like the other models: probability
        # of CRC, cut-off 0.5.
        return CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed), method="sigmoid",
                                      cv=StratifiedKFold(N_INNER, shuffle=True, random_state=seed),
                                      ensemble=False)
    if key == "knn":
        return KNeighborsClassifier()
    if key == "mlp":
        return MLPClassifier(max_iter=1000, random_state=seed)
    raise ValueError(key)


def build_pipeline(key, seed, kind, quick):
    """Step 3: drop all-zero training features; trees get relative abundance,
    the other six get CLR + scaler. Presence/absence data (Step 10C) get no
    transform. Returns the pipeline and its Step 5 grid."""
    steps = [("drop", DropAllZero())]
    grid = dict((QUICK_GRIDS if quick else GRIDS)[key])
    if kind == "abundance" and key not in TREE:
        steps += [("clr", CLR()), ("scale", StandardScaler())]
        grid["scale"] = [StandardScaler(), MinMaxScaler()]       # Step 5C: tuning picks x
    steps.append(("model", build_model(key, seed)))
    return Pipeline(steps), grid


def positive_score(pipe, X):
    """Probability of the case class for every model (Step 7B); SVM is
    calibrated, so it has one too."""
    return pipe.predict_proba(X)[:, 1]


def describe_params(params):
    """Readable chosen settings; everything as text so None (e.g. unlimited
    tree depth) and integers are counted and shown correctly."""
    out = {}
    for k, v in params.items():
        k = k.replace("model__estimator__", "").replace("model__", "")
        if k == "scale":
            v = type(v).__name__.replace("StandardScaler", "z-score").replace("MinMaxScaler", "min-max")
        out[k] = str(v)
    return out


# ================================================================ Step 9 ===
def compute_shap(pipe, key, X_train, X_test, seed):
    """SHAP for the test samples of one outer round (Step 9A/9B).
    Tree models: TreeExplainer (tree-path-dependent, i.e. the training data's
    own cover). Linear models: LinearExplainer with the training samples as
    background. SVM/KNN/MLP: Permutation explainer, background = up to 100
    training samples, PERM_PERMUTATIONS permutations per person (it used to
    be one, which made single values noisy).
    SHAP values are on the scale the model sees (relative abundance for trees,
    CLR + scaler for the others). The stored "values", used for the direction
    test and the beeswarm colours, are now the raw relative abundances, the
    same scale in every fold; they used to be the transformed values, which
    mixed z-score and min-max folds."""
    import shap
    kept = pipe.named_steps["drop"].keep_
    pre = pipe[:-1]
    Xtr, Xte = pre.transform(X_train), pre.transform(X_test)
    raw_te = np.asarray(X_test, dtype=float)[:, kept]
    model = pipe.named_steps["model"]
    if key in TREE:
        sv = shap.TreeExplainer(model).shap_values(Xte)
        if isinstance(sv, list):
            sv = sv[1]
        elif np.ndim(sv) == 3:
            sv = sv[:, :, 1]
    elif key in LINEAR:                                # background = all training samples
        explainer = shap.LinearExplainer(model, shap.maskers.Independent(Xtr, max_samples=len(Xtr)))
        sv = explainer.shap_values(Xte)
    else:
        rng = np.random.default_rng(seed)
        bg = Xtr[rng.choice(len(Xtr), min(PERM_BACKGROUND, len(Xtr)), replace=False)]
        def f(Z):
            return model.predict_proba(Z)[:, 1]
        explainer = shap.PermutationExplainer(f, shap.maskers.Independent(bg, max_samples=len(bg)), seed=seed)
        sv = explainer(Xte, max_evals=PERM_PERMUTATIONS * (2 * Xte.shape[1] + 1), silent=True).values
    return {"kept": kept, "shap": np.asarray(sv, dtype=np.float32), "values": np.asarray(raw_te, dtype=np.float32)}


# ============================================= outer loop (Steps 2, 5, 9) ===
def run_block(ds, key, test, seeds, args, balance, cache_dir, want_shap):
    """All outer rounds of one input x model x test. Cached, so an interrupted
    run resumes where it stopped. A cached block without SHAP is tuned and
    fitted again from scratch when SHAP is wanted."""
    cache = cache_dir / f"{ds.key}__{key}__{slug(test.name)}.pkl"
    signature = block_signature(ds, key, test, seeds, args, balance, want_shap)
    if cache.exists() and not args.fresh:
        with open(cache, "rb") as fh:
            result = pickle.load(fh)
        # reuse only a block made with exactly the same data, grid, seeds and
        # code version (the old cache key ignored all of these, so a changed
        # grid or a rebuilt input silently reused old results)
        if result.get("signature") == signature:
            result["from_cache"] = True
            return result
        LOG.info(f"  {ds.label} | {test.name} | {MODEL_NAMES[key]}: cached block made with other "
                 f"settings, fitting again")
    t0 = time.time()
    preds, settings, shap_parts = [], [], []
    for seed in seeds:
        for fold, tr, te in splits(test, ds.y, seed):
            pipe, grid = build_pipeline(key, seed, ds.kind, args.quick)
            fit_params = {}
            if balance and key != "knn":                   # Step 6 (KNN cannot be weighted)
                fit_params["model__sample_weight"] = compute_sample_weight("balanced", ds.y[tr])
            search = GridSearchCV(pipe, grid, scoring="roc_auc", refit=True, n_jobs=args.jobs,
                                  cv=StratifiedKFold(N_INNER, shuffle=True, random_state=seed))
            # convergence warnings of the final (refitted) model are recorded
            # per round instead of being hidden; other warnings are shown
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                search.fit(ds.X[tr], ds.y[tr], **fit_params)
            not_converged = any(issubclass(w.category, ConvergenceWarning) for w in caught)
            for w in caught:
                if not issubclass(w.category, ConvergenceWarning):
                    warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
            best = search.best_estimator_
            score = positive_score(best, ds.X[te])
            pred = best.predict(ds.X[te]).astype(int)
            for i, s, p in zip(te, score, pred):
                preds.append((seed, fold, ds.samples[i], ds.study[i], int(ds.y[i]), float(s), int(p)))
            row = {"seed": seed, "fold": fold, "inner_AUROC": search.best_score_,
                   "n_features_used": int(best.named_steps["drop"].keep_.sum()),
                   "class_weights": bool(balance and key != "knn"),
                   "refit_not_converged": not_converged}
            if key in LINEAR:                              # how many genera the model really uses
                row["n_genera_nonzero_coef"] = int((best.named_steps["model"].coef_ != 0).sum())
            settings.append({**row, **describe_params(search.best_params_)})
            if want_shap:
                part = compute_shap(best, key, ds.X[tr], ds.X[te], seed)
                part.update(seed=seed, fold=fold, test_index=te)
                shap_parts.append(part)
    result = {"predictions": pd.DataFrame(preds, columns=["seed", "fold", "sample", "study", "y",
                                                          "score", "pred"]),
              "settings": pd.DataFrame(settings), "shap": shap_parts, "seconds": time.time() - t0,
              "signature": signature}
    with open(cache, "wb") as fh:
        pickle.dump(result, fh)
    return result


def block_signature(ds, key, test, seeds, args, balance, want_shap):
    """Everything a cached block depends on: data, test, grid, seeds, class
    weights, SHAP settings and the code version."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(ds.X).tobytes())
    h.update(np.asarray(ds.y).tobytes())
    h.update("|".join(map(str, ds.study)).encode())
    grid = (QUICK_GRIDS if args.quick else GRIDS)[key]
    parts = [CODE_VERSION, ds.kind, key, test.name, repr(sorted((k, repr(v)) for k, v in grid.items())),
             repr(list(seeds)), str(N_OUTER), str(N_INNER), str(bool(balance)), str(bool(want_shap)),
             str(PERM_PERMUTATIONS), str(PERM_BACKGROUND)]
    h.update("||".join(parts).encode())
    return h.hexdigest()


def test_imbalance(test, y):
    """Step 6, per test: imbalance ratio (larger / smaller class) of the people
    this test trains on (the whole subset for CV tests, the training cohorts
    for LOSO / study-to-study). It used to be computed once on the pooled data,
    so a strongly imbalanced single cohort was never weighted."""
    pool = test.subset if test.cv else test.train
    n1, n0 = int((y[pool] == 1).sum()), int((y[pool] == 0).sum())
    return max(n1, n0) / max(1, min(n1, n0))


# ================================================================ Step 7 ===
def classification_metrics(y, score, pred):
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    two = len(np.unique(y)) == 2
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    def div(a, b):
        return a / b if b else float("nan")

    sens, spec = div(tp, tp + fn), div(tn, tn + fp)
    den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    # A model that calls everyone one class has an undefined MCC (0 / 0). It
    # used to be NaN, and the mean over seeds then silently skipped those
    # seeds, inflating MCC for the worst models. Following scikit-learn's
    # matthews_corrcoef, it is now 0 ("no better than chance"), and the seed is
    # counted in MCC_set_to_0.
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    n = tp + tn + fp + fn
    po, pe = (tp + tn) / n, ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2
    return {"AUROC": roc_auc_score(y, score) if two else float("nan"),
            "AUPRC": average_precision_score(y, score) if two else float("nan"),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
            "sensitivity": sens, "specificity": spec, "precision": div(tp, tp + fp),
            "NPV": div(tn, tn + fn), "F1": div(2 * tp, 2 * tp + fp + fn),
            "balanced_accuracy": (sens + spec) / 2, "MCC": mcc, "unitMCC": (mcc + 1) / 2,
            "MCC_set_to_0": int(not den),
            "kappa": (po - pe) / (1 - pe) if pe < 1 else float("nan")}


def bootstrap_ci(predictions, n_boot, seed):
    """95% CI for the 5-seed mean AUROC and AUPRC (Step 7D).
    People are resampled (each class separately); in each resample the AUROC
    of every seed is computed on the same people and the seeds are averaged,
    so the CI belongs to the same number as the reported mean. It used to be
    computed from seed 12345 alone, so the 5-seed mean could fall outside it
    (it did for SVM in two tests)."""
    wide = predictions.pivot_table(index="sample", columns="seed", values="score", aggfunc="first")
    y = predictions.groupby("sample")["y"].first().reindex(wide.index).to_numpy()
    S = wide.to_numpy()
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    au, ap = [], []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        yy = y[idx]
        au.append(np.mean([roc_auc_score(yy, S[idx, j]) for j in range(S.shape[1])]))
        ap.append(np.mean([average_precision_score(yy, S[idx, j]) for j in range(S.shape[1])]))
    return (np.percentile(au, 2.5), np.percentile(au, 97.5),
            np.percentile(ap, 2.5), np.percentile(ap, 97.5))


def score_blocks(ds, blocks, n_boot):
    """Per seed: all predictions of that seed scored at once (Step 7C main);
    per round: AUROC of each round (supplement). Summary: mean +/- SD over
    seeds plus a bootstrap CI of that 5-seed mean (Step 7D)."""
    per_seed, per_round, summary = [], [], []
    for (key, tname), res in blocks.items():
        p = res["predictions"]
        for seed, g in p.groupby("seed"):
            per_seed.append({"input": ds.label, "test": tname, "model": key, "seed": seed,
                             **classification_metrics(g["y"], g["score"], g["pred"])})
            for fold, gf in g.groupby("fold"):
                if gf["y"].nunique() == 2:
                    per_round.append({"input": ds.label, "test": tname, "model": key, "seed": seed,
                                      "fold": fold, "AUROC": roc_auc_score(gf["y"], gf["score"])})
    per_seed = pd.DataFrame(per_seed)
    per_round = pd.DataFrame(per_round)
    for (tname, key), g in per_seed.groupby(["test", "model"], sort=False):
        row = {"input": ds.label, "test": tname, "model": key, "model_name": MODEL_NAMES[key],
               "model_type": MODEL_TYPE[key], "seeds": len(g)}
        for m in METRICS:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_sd"] = sd(g[m])
        lo, hi, plo, phi = bootstrap_ci(blocks[(key, tname)]["predictions"], n_boot, PRIMARY_SEED)
        row.update(AUROC_CI_low=lo, AUROC_CI_high=hi, AUPRC_CI_low=plo, AUPRC_CI_high=phi)
        r = per_round[(per_round["test"] == tname) & (per_round["model"] == key)] if len(per_round) else []
        if len(r):
            by_seed = r.groupby("seed")["AUROC"].mean()
            row["per_round_AUROC_mean"], row["per_round_AUROC_sd"] = by_seed.mean(), sd(by_seed)
        row["MCC_set_to_0_seeds"] = int(g["MCC_set_to_0"].sum())
        # metrics still undefined in some seeds (e.g. precision when nobody is
        # called CRC): their mean uses only the defined seeds, so say how many
        undefined = [f"{m} ({int(g[m].notna().sum())}/{len(g)} seeds)" for m in METRICS if g[m].isna().any()]
        row["undefined_metrics"] = ", ".join(undefined)
        summary.append(row)
    return per_seed, per_round, pd.DataFrame(summary)


# ================================================================ Step 8 ===
def finner_posthoc(avg_ranks, n_blocks):
    """Pairwise comparison of average Friedman ranks with Finner's step-down
    adjustment (as used by Garach Velez 2025)."""
    models = list(avg_ranks.index)
    k = len(models)
    se = math.sqrt(k * (k + 1) / (6.0 * n_blocks))
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            z = abs(avg_ranks.iloc[i] - avg_ranks.iloc[j]) / se
            rows.append({"model_a": models[i], "model_b": models[j], "z": z, "p": 2 * (1 - norm.cdf(z))})
    df = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    m = len(df)
    adj = [1 - (1 - p) ** (m / (i + 1)) for i, p in enumerate(df["p"])]
    df["p_finner"] = np.minimum(1, np.maximum.accumulate(adj))
    return df


def compare_models(ds, per_seed, out_dir):
    fried, pairs, ranks = [], [], []
    for tname, g in per_seed.groupby("test", sort=False):
        wide = g.pivot(index="seed", columns="model", values="AUROC")
        rank = wide.rank(axis=1, ascending=False)
        avg = rank.mean().sort_values()
        for mdl, r in avg.items():
            ranks.append({"input": ds.label, "test": tname, "model": mdl, "average_rank": r,
                          "mean_AUROC": wide[mdl].mean()})
        if wide.shape[0] >= 2 and wide.shape[1] >= 3:
            stat, p = friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
            fried.append({"input": ds.label, "test": tname, "models": wide.shape[1],
                          "blocks_seeds": wide.shape[0], "chi2": stat, "p": p})
            ph = finner_posthoc(avg, wide.shape[0])
            ph.insert(0, "test", tname)
            ph.insert(0, "input", ds.label)
            pairs.append(ph)
            plot_cd(avg, ph, wide.shape[0], f"{ds.label} - {tname}",
                    out_dir / f"cd_{slug(tname)}.png")
    return (pd.DataFrame(fried), pd.concat(pairs) if pairs else pd.DataFrame(), pd.DataFrame(ranks))


def plot_cd(avg, ph, n_blocks, title, path):
    """Critical-difference style diagram: average ranks, with a bar joining
    models whose Finner-adjusted p > 0.05."""
    models = list(avg.index)
    sig = {(a, b): p for a, b, p in zip(ph["model_a"], ph["model_b"], ph["p_finner"])}

    def ns(a, b):
        return sig.get((a, b), sig.get((b, a), 1.0)) > 0.05

    n = len(models)
    half = (n + 1) // 2
    fig, ax = plt.subplots(figsize=(8, 2.2 + 0.3 * half))
    left_end, right_end = n + 0.5, 0.5                     # worst rank on the left, best on the right
    ax.set_xlim(left_end, right_end)
    ax.set_ylim(-0.45 - 0.35 * half, 1.5)
    ax.axhline(0, color="k", lw=1)
    for r in range(1, n + 1):
        ax.plot([r, r], [0, 0.1], color="k", lw=1)
        ax.text(r, 0.25, str(r), ha="center", fontsize=8)
    # Demsar-style labels: the better half ends on the right, the worse half on
    # the left; each model's elbow sits lower the further it is from its edge,
    # so no line crosses another model's label
    sides = [(models[:half], right_end, "left"), (models[half:][::-1], left_end, "right")]
    for group, edge, align in sides:
        for i, mdl in enumerate(group):
            y = -0.4 - i * 0.35
            ax.plot([avg[mdl], avg[mdl], edge], [0, y, y], color="0.4", lw=0.8)
            ax.text(edge + (-0.1 if align == "left" else 0.1), y, f"{MODEL_NAMES[mdl]} ({avg[mdl]:.1f})",
                    fontsize=8, ha=align, va="center", clip_on=False)
    level, last_end = 0, -1
    for i in range(len(models)):
        j = i
        while j + 1 < len(models) and all(ns(models[a], models[j + 1]) for a in range(i, j + 1)):
            j += 1
        if j > i and j > last_end:
            ax.plot([avg[models[i]], avg[models[j]]], [0.6 + 0.15 * level] * 2, color="tab:red", lw=3)
            level, last_end = level + 1, j
    ax.set_title(f"{title}\nAverage AUROC rank over {n_blocks} seeds (1 = best, right). Red bar = models NOT "
                 f"significantly different (Finner p > 0.05);\nmodels that share no bar differ significantly "
                 f"(Finner p < 0.05)", fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def best_model_claim(ds, summary, tests):
    """Step 8 add-on: choose the model with the highest within-cohort AUROC in
    one cohort, then report that model on the test trained on that cohort
    only (LOSO with two cohorts, study-to-study with more)."""
    rows = []
    within = [t for t in tests if t.kind == "within"]
    for w in within:
        cohort = w.train_cohorts[0]
        cand = summary[summary["test"] == w.name]
        if cand.empty:
            continue
        best = cand.sort_values("AUROC_mean", ascending=False).iloc[0]
        for t in tests:
            if t.kind in ("loso", "s2s") and t.train_cohorts == (cohort,):
                res = summary[(summary["test"] == t.name) & (summary["model"] == best["model"])]
                if res.empty:
                    continue
                r = res.iloc[0]
                rows.append({"input": ds.label, "selected_in": w.name, "selected_model": best["model_name"],
                             "selection_AUROC": best["AUROC_mean"], "confirmed_on": t.name,
                             "confirmed_AUROC_mean": r["AUROC_mean"], "confirmed_AUROC_sd": r["AUROC_sd"],
                             "confirmed_AUROC_CI": f"{r['AUROC_CI_low']:.3f}-{r['AUROC_CI_high']:.3f}",
                             "confirmed_AUPRC_mean": r["AUPRC_mean"], "confirmed_MCC_mean": r["MCC_mean"]})
    return pd.DataFrame(rows)


# ============================================================ Step 9C/9D ===
def shap_tables(ds, blocks, summary, out_dir):
    """Importance (mean |SHAP|), direction, per-seed top 20, and the 9D checks."""
    imp_rows, top_rows = [], []
    for (key, tname), res in blocks.items():
        if not res["shap"]:
            continue
        nfeat = len(ds.features)
        per_seed_imp = {}
        vals_all, shap_all = [], []
        for part in res["shap"]:
            full_s = np.zeros((len(part["test_index"]), nfeat), dtype=np.float32)
            full_v = np.full((len(part["test_index"]), nfeat), np.nan, dtype=np.float32)
            full_s[:, part["kept"]] = part["shap"]
            full_v[:, part["kept"]] = part["values"]
            per_seed_imp.setdefault(part["seed"], []).append(full_s)
            shap_all.append(full_s)
            vals_all.append(full_v)
        S, V = np.vstack(shap_all), np.vstack(vals_all)
        seed_imp = {s: np.abs(np.vstack(v)).mean(axis=0) for s, v in per_seed_imp.items()}
        overall = np.mean(list(seed_imp.values()), axis=0)
        top_by_seed = {s: top_k(imp) for s, imp in seed_imp.items()}
        top_all = top_k(overall)
        for f in range(nfeat):
            ok = ~np.isnan(V[:, f])
            rho = spearmanr(V[ok, f], S[ok, f]).statistic if ok.sum() > 2 and np.ptp(V[ok, f]) > 0 \
                and np.ptp(S[ok, f]) > 0 else float("nan")
            imp_rows.append({"input": ds.label, "test": tname, "model": key, "feature": ds.features[f],
                             "name": ds.names[f], "importance": overall[f],
                             "rank": int((overall > overall[f]).sum() + 1),
                             "direction_rho": rho,
                             "direction": "toward case" if rho > 0 else ("toward control" if rho < 0 else ""),
                             "in_top20": f in top_all,
                             "seeds_in_top20": sum(f in t for t in top_by_seed.values()),
                             "seeds": len(top_by_seed)})
        if tname == "mixed CV":
            plot_beeswarm(ds, key, tname, res, out_dir / f"shap_beeswarm_{key}.png")
        elif tname.startswith("within"):
            plot_beeswarm(ds, key, tname, res, out_dir / f"shap_beeswarm_{key}_{slug(tname)}.png")
    imp = pd.DataFrame(imp_rows)
    if imp.empty:
        return imp, pd.DataFrame()
    plot_heatmap(ds, imp, out_dir / "shap_rank_heatmap.png")
    return imp, key_genera(ds, imp, summary)


def top_k(importance, k=TOP_K):
    """The k most important genera, counting only genera the model actually
    used (importance > 0). Before, a sparse model (e.g. LASSO keeping < 20
    genera) had its top 20 filled up with zero-importance genera in index
    order."""
    order = np.argsort(-importance, kind="stable")
    return {int(i) for i in order[:k] if importance[i] > 0}


def key_genera(ds, imp, summary):
    """Step 9D. Check 1: model's mixed-CV AUROC CI lower bound > 0.5; only
    passing models count for checks 2-4. Check 2: top 20 in >= 4 of 5 seeds
    for at least one passing model. Check 3: that stable top-20 status in >=
    half of the passing models, spanning >= 2 model types. Check 4: in the top
    20 of every LOSO model with one consistent direction, for >= half of the
    passing models; with CHECK4_LOSO_MUST_WORK a model counts only if its
    AUROC CI is above 0.5 in every LOSO test (check 1, "the model predicts
    better than chance", applied to the cross-cohort tests too - before, a
    model at AUROC 0.37 across cohorts could still count). Check 5 (statistics
    branch) is pending."""
    mixed = summary[summary["test"] == "mixed CV"]
    passing = sorted(mixed.loc[mixed["AUROC_CI_low"] > 0.5, "model"])
    m_imp = imp[imp["test"] == "mixed CV"]
    n_seeds = int(m_imp["seeds"].max()) if len(m_imp) else 1
    need_seeds = min(CHECK2_SEEDS, n_seeds)
    loso_tests = sorted(t for t in imp["test"].unique() if t.startswith("LOSO"))
    loso_sum = summary[summary["test"].isin(loso_tests)]
    loso_ok = {m for m in passing
               if len(loso_sum[loso_sum["model"] == m]) == len(loso_tests)
               and (loso_sum.loc[loso_sum["model"] == m, "AUROC_CI_low"] > 0.5).all()}
    need = max(1, math.ceil(CHECK34_FRACTION * len(passing))) if passing else 1
    rows = []
    for f, g in m_imp.groupby("feature", sort=False):
        stable = sorted(g.loc[(g["model"].isin(passing)) & (g["seeds_in_top20"] >= need_seeds), "model"])
        types = sorted({MODEL_TYPE[m] for m in stable})
        cross_any = []
        for mdl in passing:
            lg = imp[(imp["feature"] == f) & (imp["model"] == mdl) & (imp["test"].isin(loso_tests))]
            if loso_tests and len(lg) == len(loso_tests) and lg["in_top20"].all() \
                    and lg["direction"].nunique() == 1 and lg["direction"].iloc[0]:
                cross_any.append(mdl)
        cross = [m for m in cross_any if m in loso_ok] if CHECK4_LOSO_MUST_WORK else cross_any
        c1 = len(passing) > 0
        c2 = len(stable) >= 1
        c3 = len(stable) >= need and len(types) >= CHECK3_TYPES
        c4 = len(cross) >= need and bool(loso_tests)
        dirs = g.loc[g["model"].isin(stable), "direction"]
        direction = dirs.mode().iloc[0] if len(dirs) else ""
        if c1 and c2 and c3 and c4:
            label = "supported (pending statistics)"
        elif c1 and c2 and c3:
            label = "cohort-specific"
        elif c1 and c2:
            label = "model-specific"
        else:
            label = "not supported"
        if not c2:
            continue
        rows.append({"input": ds.label, "feature": f, "name": g["name"].iloc[0], "direction": direction,
                     "check1_passing_models": len(passing), "check2_stable_models": len(stable),
                     "stable_models": ", ".join(stable), "model_types": ", ".join(types),
                     "check3": c3, "check4_models_needed": need,
                     "check4_models_working_in_LOSO": ", ".join(sorted(loso_ok)),
                     "check4_models_consistent_any": len(cross_any),
                     "check4_models_consistent_across_cohorts": len(cross),
                     "check4": c4, "check5_statistics": "pending", "label": label})
    order = {"supported (pending statistics)": 0, "cohort-specific": 1, "model-specific": 2, "not supported": 3}
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["label", "check2_stable_models"], key=lambda s: s.map(order) if s.name == "label"
                              else -s).reset_index(drop=True)
    return out


def plot_beeswarm(ds, key, tname, res, path):
    import shap
    parts = [p for p in res["shap"] if p["seed"] == PRIMARY_SEED] or res["shap"]
    nfeat = len(ds.features)
    S = np.zeros((sum(len(p["test_index"]) for p in parts), nfeat), dtype=np.float32)
    V = np.full_like(S, np.nan)
    r = 0
    for p in parts:
        n = len(p["test_index"])
        S[r:r + n, p["kept"]] = p["shap"]
        V[r:r + n, p["kept"]] = p["values"]
        r += n
    plt.figure()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        shap.summary_plot(S, V, feature_names=ds.names, max_display=TOP_K, show=False,
                          rng=np.random.default_rng(PRIMARY_SEED))
    plt.title(f"{ds.label} - {MODEL_NAMES[key]} - {tname} (seed {PRIMARY_SEED})", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close("all")


def plot_heatmap(ds, imp, path):
    """SHAP rank heatmap, mixed CV. Every genus in the top 20 of at least one
    model - unclassified ones included - goes to shap_rank_heatmap.xlsx (ranks,
    directions, importance); the figure shows only classified genera in the
    top 20 of >= 2 models (unclassified genera are left out of the plot only)."""
    m = imp[imp["test"] == "mixed CV"]
    if m.empty:
        return
    counts = m[m["in_top20"]].groupby("name")["model"].nunique().sort_values(ascending=False)
    cols = [k for k in MODELS if k in set(m["model"])]
    table = pd.DataFrame(index=pd.Index(counts.index, name="genus"))
    table["unclassified"] = [is_unclassified(n) for n in table.index]
    table["models_in_top20"] = counts
    table["feature"] = m.drop_duplicates("name").set_index("name")["feature"].reindex(table.index)
    sheets = {}
    for value, sheet in (("rank", "SHAP rank"), ("direction", "direction"), ("importance", "mean abs SHAP")):
        w = m[m["name"].isin(table.index)].pivot_table(index="name", columns="model", values=value,
                                                       aggfunc="first").reindex(index=table.index, columns=cols)
        w.columns = [MODEL_NAMES[k] for k in w.columns]
        sheets[sheet] = table.join(w)
    try:
        with pd.ExcelWriter(path.with_suffix(".xlsx")) as xl:
            for sheet, df in sheets.items():
                df.to_excel(xl, sheet_name=sheet)
    except ImportError:                                    # openpyxl missing: still keep the table
        sheets["SHAP rank"].to_csv(path.with_suffix(".csv"))
        LOG.info("  openpyxl not installed: heatmap table written as CSV instead of Excel")
    plot_counts = counts[[not is_unclassified(n) for n in counts.index]]
    names = list(plot_counts[plot_counts >= 2].index[:40]) or list(plot_counts.index[:40])
    if not names:
        return
    wide = m[m["name"].isin(names)].pivot_table(index="name", columns="model", values="rank")
    wide = wide.reindex(index=names, columns=[k for k in MODELS if k in wide.columns])
    fig, ax = plt.subplots(figsize=(1.0 + 0.7 * wide.shape[1], 1.5 + 0.28 * len(names)))
    im = ax.imshow(np.minimum(wide.to_numpy(), 50), cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(wide.shape[1]), [MODEL_NAMES[k] for k in wide.columns], rotation=45, ha="right",
                  fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    for i in range(wide.shape[0]):
        for j in range(wide.shape[1]):
            v = wide.iat[i, j]
            if v == v and v <= TOP_K:
                ax.text(j, i, int(v), ha="center", va="center", fontsize=6, color="w")
    fig.colorbar(im, ax=ax, label="SHAP rank (1 = most important; capped at 50)")
    ax.set_title(f"{ds.label} - mixed CV: classified genera in the top 20 of >= 2 models\n"
                 f"(all genera incl. unclassified: shap_rank_heatmap.xlsx)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


TEST_AXIS = {"mixed CV": "mixed CV (India + China together)",
             "within": "within-cohort CV", "loso": "leave-one-study-out"}


def plot_model_auroc(ds, summary, tests, out_dir):
    """One figure per test: the AUROC of all models, models on the y axis (best
    at the top), x = AUROC. Dot = mean of the 5 seeds, line = 95% bootstrap CI
    of that mean, value printed on the right; the best model (highest mean) is
    highlighted. Also a combined figure with every test side by side.
    Files: figures/model_auroc_<test>.png and model_auroc_all_tests.png."""
    best_c, other_c, ink = "#c2410c", "#4b5563", "#1f2937"
    names = [t.name for t in tests if t.name in set(summary["test"])]
    if not names:
        return

    def draw(ax, tname, labels=True):
        s = summary[summary["test"] == tname].sort_values("AUROC_mean").reset_index(drop=True)
        y = np.arange(len(s))
        best = len(s) - 1
        for i, r in s.iterrows():
            c = best_c if i == best else other_c
            ax.plot([r["AUROC_CI_low"], r["AUROC_CI_high"]], [i, i], color=c, lw=2, solid_capstyle="round",
                    alpha=0.55 if i != best else 0.9)
            ax.plot(r["AUROC_mean"], i, "o", ms=8, color=c, mec="white", mew=1.5, zorder=3)
            ax.text(1.005, i, f"{r['AUROC_mean']:.3f} ± {r['AUROC_sd']:.3f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=7.5, color=ink, fontweight="bold" if i == best else "normal")
        ax.axvline(0.5, color="#9ca3af", ls="--", lw=1)
        ax.set_yticks(y, [MODEL_NAMES[k] + ("  (best)" if i == best else "") for i, k in enumerate(s["model"])]
                      if labels else [""] * len(s), fontsize=8)
        for lab, i in zip(ax.get_yticklabels(), y):
            if i == best:
                lab.set_color(best_c)
                lab.set_fontweight("bold")
        kind = next((t.kind for t in tests if t.name == tname), "")
        ax.set_xlabel(f"AUROC - {tname}\n(dot = mean of {int(s['seeds'].max())} seeds, line = 95% CI)", fontsize=8)
        lo = min(0.3, float(s["AUROC_CI_low"].min()) - 0.02)
        ax.set_xlim(lo, 1.0)
        ax.grid(axis="x", color="#e5e7eb", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(TEST_AXIS.get(tname, TEST_AXIS.get(kind, tname)) if kind != "loso" else tname, fontsize=9)

    for tname in names:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        draw(ax, tname)
        fig.suptitle(f"{ds.label} - model comparison, {tname}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"model_auroc_{slug(tname)}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, len(names), figsize=(4.4 * len(names), 4.4))
    for ax, tname in zip(np.atleast_1d(axes), names):
        draw(ax, tname)
    fig.suptitle(f"{ds.label} - AUROC of every model in every test (best model highlighted)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "model_auroc_all_tests.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_curves(ds, blocks, out_dir):
    tests = sorted({t for _, t in blocks})
    for tname in tests:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8))
        for key in MODELS:
            if (key, tname) not in blocks:
                continue
            p = blocks[(key, tname)]["predictions"]
            p = p[p["seed"] == PRIMARY_SEED] if PRIMARY_SEED in p["seed"].values else p[p["seed"] == p["seed"].iloc[0]]
            if p["y"].nunique() < 2:
                continue
            fpr, tpr, _ = roc_curve(p["y"], p["score"])
            prec, rec, _ = precision_recall_curve(p["y"], p["score"])
            a1.plot(fpr, tpr, lw=1.2, label=f"{MODEL_NAMES[key]} ({roc_auc_score(p['y'], p['score']):.2f})")
            a2.plot(rec, prec, lw=1.2,
                    label=f"{MODEL_NAMES[key]} ({average_precision_score(p['y'], p['score']):.2f})")
        base = p["y"].mean()
        a1.plot([0, 1], [0, 1], "k--", lw=0.8)
        a2.axhline(base, color="k", ls="--", lw=0.8)
        a1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (AUROC in brackets)")
        a2.set(xlabel="Recall (sensitivity)", ylabel="Precision",
               title="Precision-recall (average precision in brackets)")
        for a in (a1, a2):                                 # legends below the panels, off the curves
            a.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
        fig.suptitle(f"{ds.label} - {tname} (seed {PRIMARY_SEED}, all predictions at once)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"roc_pr_{slug(tname)}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


# =============================================================== Step 10 ===
def permanova(ds, out_csv):
    rscript = find_rscript()
    if rscript is None:
        LOG.info("  Rscript not found: PERMANOVA skipped")
        return pd.DataFrame()
    with tempfile.TemporaryDirectory() as tmp:
        t_tab, t_meta, t_out = (Path(tmp) / n for n in ("table.tsv", "meta.tsv", "out.csv"))
        pd.DataFrame(ds.X.T, index=ds.features, columns=ds.samples).to_csv(t_tab, sep="\t")
        pd.DataFrame({"SampleID": ds.samples, "StudyID": ds.study,
                      "Disease": np.where(ds.y == 1, "case", "control")}).to_csv(t_meta, sep="\t", index=False)
        run = subprocess.run([rscript, str(HERE / "permanova.R"), str(t_tab), str(t_meta), str(t_out)],
                             capture_output=True, text=True)
        if run.returncode != 0:
            LOG.info(f"  PERMANOVA failed: {run.stderr[-500:]}")
            return pd.DataFrame()
        if run.stdout.strip():                         # "vegan x.y.z | R version ..."
            R_VERSIONS["permanova.R"] = run.stdout.strip().splitlines()[-1]
        res = pd.read_csv(t_out)
    res.insert(0, "input", ds.label)
    res.to_csv(out_csv, index=False)
    return res


def compare_inputs(summaries, key_tables, base_label, out_dir, extra_pairs=()):
    """Step 10B: every other input against the primary (#1), plus any extra pairs
    (#3 vs #4: the Disease covariate alone), per test, with a Wilcoxon
    signed-rank test across the models (models are the pairs)."""
    rows, tests_out = [], []
    if base_label not in summaries:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    pairs = [(base_label, lb) for lb in summaries if lb != base_label]
    pairs += [(a, b) for a, b in extra_pairs if a in summaries and b in summaries]
    for label_a, label_b in pairs:
        sa, sb = summaries[label_a], summaries[label_b]
        for tname in sa["test"].unique():
            a = sa[sa["test"] == tname].set_index("model")["AUROC_mean"]
            b = sb[sb["test"] == tname].set_index("model")["AUROC_mean"]
            common = [m for m in MODELS if m in a.index and m in b.index]
            if not common:                              # e.g. no within-cohort tests for presence/absence
                continue
            for m in common:
                rows.append({"test": tname, "model": m, "input_a": label_a, "input_b": label_b,
                             "AUROC_a": a[m], "AUROC_b": b[m], "difference_b_minus_a": b[m] - a[m]})
            diffs = np.array([b[m] - a[m] for m in common])
            p = float("nan")
            if len(common) >= 5 and np.any(diffs != 0):
                p = wilcoxon(diffs).pvalue
            tests_out.append({"test": tname, "comparison": f"{label_b} vs {label_a}", "models": len(common),
                              "median_difference": float(np.median(diffs)) if len(diffs) else float("nan"),
                              "models_higher": int((diffs > 0).sum()), "models_lower": int((diffs < 0).sum()),
                              "wilcoxon_p": p,
                              # smallest p the exact two-sided test can give with this many
                              # non-zero differences (all of them in one direction)
                              "smallest_possible_p": 2 / 2 ** int(np.sum(diffs != 0)) if np.any(diffs != 0)
                              else float("nan")})
    diff_df, test_df = pd.DataFrame(rows), pd.DataFrame(tests_out)
    if len(test_df):
        test_df["p_holm"] = holm(test_df["wilcoxon_p"])
        # with m comparisons the Holm-adjusted p can never go below m x the
        # smallest possible p: p_holm at this floor means "every model moved
        # the same way", not a large effect
        test_df["smallest_possible_p_holm"] = np.minimum(1, len(test_df) * test_df["smallest_possible_p"])
    overlap = []
    sets = {}
    for label, kt in key_tables.items():
        if kt is None or kt.empty:
            continue
        sup = kt[kt["label"] == "supported (pending statistics)"]
        sets[label] = {genus_key(n) for n in sup["name"] if genus_key(n)}
    for label_a, label_b in pairs:
        if label_a in sets and label_b in sets:
            a, b = sets[label_a], sets[label_b]
            overlap.append({"input_a": label_a, "input_b": label_b, "supported_a": len(a), "supported_b": len(b),
                            "shared": len(a & b), "only_a": ", ".join(sorted(a - b)),
                            "only_b": ", ".join(sorted(b - a)),
                            "jaccard": len(a & b) / len(a | b) if (a | b) else float("nan")})
    plot_input_comparison(diff_df, base_label, out_dir)
    return diff_df, test_df, pd.DataFrame(overlap)


def plot_input_comparison(diff_df, base_label, out_dir):
    """One figure per test: each model's AUROC across the inputs. Inputs in
    number order; the presence/absence check (10C) last, set apart by a dotted
    line; legend outside the plot."""
    import textwrap
    if diff_df.empty:                                     # only one input: nothing to compare
        return
    base_rows = diff_df[diff_df["input_a"] == base_label]
    for tname, g in base_rows.groupby("test"):
        labels = [base_label] + sorted(g["input_b"].unique(), key=lambda lb: ("presence" in lb, lb))
        fig, ax = plt.subplots(figsize=(9, 5))
        for m in [k for k in MODELS if k in set(g["model"])]:
            gm = g[g["model"] == m]
            ys = [gm["AUROC_a"].iloc[0]] + [gm.loc[gm["input_b"] == lb, "AUROC_b"].iloc[0]
                                            if (gm["input_b"] == lb).any() else np.nan for lb in labels[1:]]
            ax.plot(range(len(labels)), ys, marker="o", lw=1, label=MODEL_NAMES[m])
        ticks = [lb.split(" ", 1)[0] + "\n" + textwrap.fill(lb.split(" ", 1)[1], 18) for lb in labels]
        ax.set_xticks(range(len(labels)), ticks, fontsize=8)
        pa = [i for i, lb in enumerate(labels) if "presence" in lb]
        if pa:
            ax.axvline(pa[0] - 0.5, color="grey", ls=":", lw=1)
        ax.set_ylabel("AUROC (mean over seeds)")
        ax.set_title(f"Input comparison - {tname}", fontsize=10)
        ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"input_comparison_{slug(tname)}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


# ============================================================ run 1 input ===
def analyse_input(ds, tests, seeds, args, root):
    out = root / slug(ds.label)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    cache = root / "_cache"
    cache.mkdir(exist_ok=True)
    models = [m for m in MODELS if m in args.models]
    shap_kinds = {"mixed", "loso", "s2s"} | ({"within"} if args.within_shap else set())
    blocks, balance_rows = {}, []
    for test in tests:
        ratio = test_imbalance(test, ds.y)                 # Step 6, decided per test
        balance = ratio > IMBALANCE_LIMIT
        balance_rows.append({"input": ds.label, "test": test.name, "imbalance_ratio": round(ratio, 3),
                             "class_weights": "ON (not KNN)" if balance else "OFF"})
        for key in models:
            want_shap = ds.kind == "abundance" and not args.no_shap and test.kind in shap_kinds
            blocks[(key, test.name)] = run_block(ds, key, test, seeds, args, balance, cache, want_shap)
            res = blocks[(key, test.name)]
            source = "loaded from cache" if res.get("from_cache") else "fitted"
            LOG.info(f"  {ds.label} | {test.name:<24} | {MODEL_NAMES[key]:<21} "
                     f"done ({source}, {res['seconds']:.0f} s)")
    pd.DataFrame(balance_rows).to_csv(out / "class_balance_per_test.csv", index=False)
    per_seed, per_round, summary = score_blocks(ds, blocks, args.n_boot)
    per_seed.to_csv(out / "metrics_per_seed.csv", index=False)
    per_round.to_csv(out / "auroc_per_round.csv", index=False)
    summary.to_csv(out / "metrics_summary.csv", index=False)
    settings = []
    for (key, tname), res in blocks.items():
        s = res["settings"].copy()
        s.insert(0, "model", key)
        s.insert(0, "test", tname)
        settings.append(s)
    settings = pd.concat(settings, ignore_index=True)
    settings.to_csv(out / "chosen_settings.csv", index=False)
    freq = []
    for (tname, key), g in settings.groupby(["test", "model"], sort=False):
        if "n_genera_nonzero_coef" in g and g["n_genera_nonzero_coef"].notna().any():
            nz = g["n_genera_nonzero_coef"].dropna()
            freq.append({"test": tname, "model": key, "setting": "genera with non-zero coefficient",
                         "chosen": f"median {nz.median():.0f} (range {nz.min():.0f}-{nz.max():.0f}) "
                                   f"of {int(g['n_features_used'].median())}"})
        for col in [c for c in g.columns if c not in ("test", "model", "seed", "fold", "inner_AUROC",
                                                         "n_features_used", "n_genera_nonzero_coef")]:
            vc = g[col].dropna().astype(str).value_counts()
            if len(vc):
                freq.append({"test": tname, "model": key, "setting": col, "chosen": "; ".join(
                    f"{v} ({n}/{len(g)})" for v, n in vc.items())})
    pd.DataFrame(freq).to_csv(out / "chosen_settings_summary.csv", index=False)
    fried, pairs, ranks = compare_models(ds, per_seed, figs)
    fried.to_csv(out / "friedman.csv", index=False)
    pairs.to_csv(out / "finner_pairs.csv", index=False)
    ranks.to_csv(out / "model_ranks.csv", index=False)
    best = best_model_claim(ds, summary, tests)
    best.to_csv(out / "best_model_selected_and_confirmed.csv", index=False)
    plot_curves(ds, blocks, figs)
    plot_model_auroc(ds, summary, tests, figs)
    imp, keys = pd.DataFrame(), pd.DataFrame()
    if ds.kind == "abundance" and not args.no_shap:
        imp, keys = shap_tables(ds, blocks, summary, figs)
        imp.to_csv(out / "shap_importance.csv", index=False)
        keys.to_csv(out / "key_genera.csv", index=False)
    return summary, keys


# ================================================================== main ===
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, help="e.g. CRC; also the default case label")
    ap.add_argument("--inputs-dir", required=True)
    ap.add_argument("--out", required=True, help="results root; this run goes to <out>/<COND>_RUN/results/")
    ap.add_argument("--case", help="case label in the Disease column (default: the condition)")
    ap.add_argument("--control", default="Healthy")
    ap.add_argument("--input1"), ap.add_argument("--input2"), ap.add_argument("--input3"), ap.add_argument("--input4")
    ap.add_argument("--meta")
    ap.add_argument("--id-col"), ap.add_argument("--study-col"), ap.add_argument("--label-col")
    ap.add_argument("--study-names", default="", help="e.g. PRJEB53415=India,PRJNA824020=China")
    ap.add_argument("--inputs", default="1,2,3,4", help="which inputs to run, e.g. 1,3")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--jobs", type=int, default=-1, help="parallel workers for tuning (-1 = all cores)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--within-shap", action=argparse.BooleanOptionalAction, default=True,
                    help="SHAP on the within-cohort tests too (default on; --no-within-shap skips it)")
    ap.add_argument("--no-shap", action="store_true")
    ap.add_argument("--skip-presence", action="store_true", help="skip Step 10C")
    ap.add_argument("--skip-permanova", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 seed, small grids, 200 bootstraps")
    ap.add_argument("--fresh", action="store_true", help="ignore cached results")
    args = ap.parse_args()
    args.case = args.case or args.condition
    args.models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = set(args.models) - set(MODELS)
    if unknown:
        raise SystemExit(f"unknown model(s): {', '.join(sorted(unknown))}")
    seeds = [PRIMARY_SEED] if args.quick else SEEDS
    if args.quick:
        args.n_boot = min(args.n_boot, 200)

    root = run_folder(args.out, args.condition, args.quick) / "results"
    setup_logging(root)
    t_start = time.time()
    LOG.info(f"=== ML-GutTIC | {args.condition} | case '{args.case}' vs control '{args.control}' ===")
    files = locate_inputs(args)
    if files["meta"] is None:
        raise SystemExit("metadata file not found")
    meta = read_metadata(files["meta"], args)

    names = dict(pair.split("=", 1) for pair in args.study_names.split(",") if "=" in pair)
    wanted = {f"input{i.strip()}" for i in args.inputs.split(",")}
    for key, stem, covariate in (("input3", "RA+10%+batchnormal", None),
                                 ("input4", "RA+10%+batchcovariate", "Disease")):
        if key in wanted and files[key] is None and files["input1"] is not None:
            files[key] = build_from_input1(files["input1"], meta,
                                           Path(args.inputs_dir) / f"{stem}_{args.condition}.tsv", covariate)
    labels = {"input1": "#1 uncorrected", "input2": "#2 MMUPHin + Disease", "input3": "#3 MMUPHin study only",
              "input4": "#4 MMUPHin + Disease (from #1)"}
    datasets = []
    for key in ("input1", "input2", "input3", "input4"):
        if key in wanted and files[key] is not None:
            datasets.append(make_dataset(key, labels[key], files[key], meta, args))
        elif key in wanted:
            LOG.info(f"  {labels[key]}: file not found, skipped")
    if not datasets:
        raise SystemExit("no input table found")

    # Step 1 checks and the cohort table
    pd.DataFrame([d.checks for d in datasets]).to_csv(root / "data_checks.csv", index=False)
    primary = datasets[0]
    for d in datasets[1:]:
        if set(d.samples) != set(primary.samples):
            LOG.info(f"  note: {d.label} has {len(set(d.samples) ^ set(primary.samples))} samples not shared "
                     f"with {primary.label}")
    study_names = {s: names.get(s, s) for s in sorted(set(primary.study))}
    cohort_rows = []
    for s in sorted(set(primary.study)) + ["pooled"]:
        m = np.ones(len(primary.y), bool) if s == "pooled" else primary.study == s
        n1, n0 = int(primary.y[m].sum()), int((1 - primary.y[m]).sum())
        cohort_rows.append({"cohort": study_names.get(s, s), "StudyID": s, args.case: n1, args.control: n0,
                            "case_share": n1 / (n1 + n0), "imbalance_ratio": max(n1, n0) / max(1, min(n1, n0))})
    cohorts = pd.DataFrame(cohort_rows)
    cohorts.to_csv(root / "cohorts.csv", index=False)
    ratio = float(cohorts.loc[cohorts["cohort"] == "pooled", "imbalance_ratio"].iloc[0])
    LOG.info(f"  cohorts:\n{cohorts.to_string(index=False)}")
    LOG.info(f"  Step 6: class weights are decided per test from the people that test trains on "
             f"(ON above a ratio of {IMBALANCE_LIMIT}; KNN cannot be weighted); pooled ratio {ratio:.2f}. "
             f"See <input>/class_balance_per_test.csv")

    tests = build_tests(primary.study, primary.y, study_names)
    LOG.info("  Step 2 tests: " + "; ".join(t.name for t in tests))

    summaries, key_tables = {}, {}
    for ds in datasets:
        LOG.info(f"--- {ds.label}: {len(ds.samples)} samples x {len(ds.features)} features ---")
        ds_tests = build_tests(ds.study, ds.y, study_names)
        summary, keys = analyse_input(ds, ds_tests, seeds, args, root)
        summaries[ds.label], key_tables[ds.label] = summary, keys
        if not args.skip_permanova:
            permanova(ds, root / slug(ds.label) / "permanova.csv")

    # Step 10C: presence/absence on #1
    if not args.skip_presence and primary.key == "input1":
        pa = Dataset("presence", "#1 presence-absence", (primary.X > 0).astype(float), primary.y, primary.study,
                     primary.samples, primary.features, primary.names, source=primary.source, kind="presence")
        pa_tests = [t for t in build_tests(pa.study, pa.y, study_names) if t.kind in ("mixed", "loso", "s2s")]
        LOG.info(f"--- {pa.label} (Step 10C) ---")
        summaries[pa.label], _ = analyse_input(pa, pa_tests, seeds, args, root)

    # Step 10B: input comparison
    comp = root / "input_comparison"
    comp.mkdir(exist_ok=True)
    diff_df, test_df, overlap = compare_inputs(summaries, key_tables, primary.label, comp,
                                               extra_pairs=[(labels["input3"], labels["input4"])])
    diff_df.to_csv(comp / "auroc_differences.csv", index=False)
    test_df.to_csv(comp / "wilcoxon_across_models.csv", index=False)
    overlap.to_csv(comp / "supported_genera_overlap.csv", index=False)
    pd.concat(summaries.values(), ignore_index=True).to_csv(root / "all_metrics_summary.csv", index=False)

    info = {"condition": args.condition, "case": args.case, "control": args.control,
            "files": {k: str(v) for k, v in files.items()}, "seeds": seeds, "quick": args.quick,
            "class_weights": "per test (see <input>/class_balance_per_test.csv)",
            "imbalance_ratio_pooled": ratio, "models": args.models,
            "shap_permutations": PERM_PERMUTATIONS, "check4_loso_must_work": CHECK4_LOSO_MUST_WORK,
            "code_version": CODE_VERSION, "R": R_VERSIONS,
            "n_boot": args.n_boot, "minutes": round((time.time() - t_start) / 60, 1),
            "python": platform.python_version()}
    import importlib.metadata as md
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "shap", "matplotlib"):
        try:
            info[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    (root / "run_info.json").write_text(json.dumps(info, indent=2))
    LOG.info(f"=== finished in {info['minutes']} min; results in {root} ===")


if __name__ == "__main__":
    main()
