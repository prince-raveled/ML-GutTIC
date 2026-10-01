#!/usr/bin/env python3
"""
ML-GutTIC statistics branch: which genera differ between patients and controls.
Independent of the ML pipeline: it reads only the input tables and metadata.

Method: Duvallet et al. 2017 (Nat Commun 8:1784), as described in the paper and
implemented in their code (github.com/cduvallet/microbiomeHD,
src/analysis/get_qvalues.py and src/util/util.py):
  - each study (cohort) is analysed on its own; studies are never pooled
  - within a study, only genera present in that study are tested
    (Duvallet's per-study tables held only that study's genera)
  - Kruskal-Wallis test per genus on relative abundance, controls vs cases
    (scipy.stats.mstats.kruskalwallis); if the test fails, p = 1
  - Benjamini-Hochberg FDR within each study; significant if q < 0.05
  - direction from the group means: case mean - control mean > 0 is
    "enriched in patients", < 0 is "depleted in patients"
  - a genus is consistently associated with the disease when it is
    significant in the same direction in at least two studies
  - per study, the direction of the shift is the percentage of significant
    genera that are enriched in patients
The tables are used as supplied (no re-closure).

Figures (as in Duvallet Fig. 2b and Fig. 3a / Supplementary Fig. 14):
  - figures/per_study_summary.png: per study and input, the number of
    significant genera and the percentage of them enriched in patients
  - <input>/figures/signed_q_heatmap.png: genera significant in at least one
    study; red = higher in patients, blue = higher in controls; full colour
    q < 0.05, fading to grey as q approaches 1; white = not present in that study

Inputs, as for the ML pipeline (one folder per condition):
  RA+10%_<COND>.tsv, RA+batchcovariate+10%_<COND>.tsv, RA+10%+batchnormal_<COND>.tsv,
  RA+10%+batchcovariate_<COND>.tsv, metadata_<COND>.tsv, or give each with --input1..4 / --meta.
  #3 and #4 are made from #1 by the ML run (make_batchnormal.R); missing inputs are skipped.

Usage:
  python guttic_stats.py --condition CRC --inputs-dir ../CRC_inputs --out ../results \
      --input1 "...merged raw file.tsv" --input2 "...covariate=disesase.tsv" \
      --meta ../CRC_inputs/metadata_with_studyid.tsv --study-names PRJEB53415=India,PRJNA824020=China
"""
import argparse
import json
import platform
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import false_discovery_control, mannwhitneyu
from scipy.stats.mstats import kruskalwallis

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

Q_THRESHOLD = 0.05
RED, BLUE, GREY, WHITE = (0.84, 0.15, 0.16), (0.12, 0.47, 0.71), (0.85, 0.85, 0.85), (1.0, 1.0, 1.0)
CONSISTENT = {"enriched in patients": RED, "depleted in patients": BLUE,
              "mixed": (0.45, 0.45, 0.45), "no": (0.95, 0.95, 0.95)}
MIN_STUDIES = 2                      # "consistently associated": same direction in >= 2 studies
INPUTS = {"input1": ("#1 uncorrected", "RA+10%"),
          "input2": ("#2 MMUPHin + Disease", "RA+batchcovariate+10%"),
          "input3": ("#3 MMUPHin study only", "RA+10%+batchnormal"),
          "input4": ("#4 MMUPHin + Disease (from #1)", "RA+10%+batchcovariate")}
ID_COLS = ["SampleID", "sampleid", "sample_id", "#SampleID", "Sample", "sample", "Run", "run_accession"]
STUDY_COLS = ["StudyID", "studyid", "study_id", "Study", "study", "BioProject", "bioproject"]
# the same column lists as guttic_ml.py, so both branches read the same metadata columns
LABEL_COLS = ["Disease", "disease", "Condition", "condition", "Diagnosis", "diagnosis", "Group", "group",
              "Status", "status"]


# ---------------------------------------------------------------- reading --
def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def find(folder, stem):
    for ext in (".tsv", ".txt", ".csv", ".xlsx"):
        p = Path(folder) / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def read_table(path):
    """Abundance table ('#' comment lines skipped, except a '#OTU ID' header).
    Reads exactly like guttic_ml.read_table: comment rows are skipped in Excel
    files too, and a UTF-8 byte-order mark is tolerated."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        raw = pd.read_excel(path, header=None)
        start = 0
        while (isinstance(raw.iat[start, 0], str) and raw.iat[start, 0].startswith("#")
               and not raw.iat[start, 0].upper().startswith("#OTU")):
            start += 1
        return pd.read_excel(path, header=start, index_col=0)
    sep = "," if path.suffix.lower() == ".csv" else "\t"
    with open(path, encoding="utf-8-sig") as fh:
        skip = 0
        for line in fh:
            if line.startswith("#") and not line.upper().startswith("#OTU"):
                skip += 1
            else:
                break
    return pd.read_csv(path, sep=sep, skiprows=skip, index_col=0, encoding="utf-8-sig")


def pick(columns, candidates, override, what):
    if override:
        if override not in columns:
            raise SystemExit(f"metadata has no column '{override}' ({what})")
        return override
    for c in candidates:
        if c in columns:
            return c
    raise SystemExit(f"metadata: no {what} column found among {list(columns)}; use --{what}-col")


def read_metadata(path, args):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        meta = pd.read_excel(path)
    else:
        meta = pd.read_csv(path, sep="," if path.suffix.lower() == ".csv" else "\t")
    meta.columns = [str(c).strip() for c in meta.columns]
    meta = meta.rename(columns={pick(meta.columns, ID_COLS, args.id_col, "id"): "SampleID",
                                pick(meta.columns, STUDY_COLS, args.study_col, "study"): "StudyID",
                                pick(meta.columns, LABEL_COLS, args.label_col, "label"): "Disease"})
    for c in ("SampleID", "StudyID", "Disease"):
        meta[c] = meta[c].astype(str).str.strip()
    return meta[~meta["SampleID"].duplicated()].set_index("SampleID")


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


def load_input(path, meta, case, control):
    """Samples x genera, labelled samples only."""
    tab = read_table(path)
    tab.index = tab.index.astype(str)
    tab.columns = tab.columns.astype(str)
    if len(set(tab.index) & set(meta.index)) > len(set(tab.columns) & set(meta.index)):
        tab = tab.T                                        # samples were rows
    X = tab.T.apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise SystemExit(f"{path}: missing or non-numeric values")
    if X.columns.duplicated().any():
        raise SystemExit(f"{path}: duplicated feature names")
    lab = meta.loc[meta.index.isin(X.index) & meta["Disease"].isin([case, control])]
    return X.loc[lab.index].astype(float), lab


# ------------------------------------------------------- Duvallet 2017 --
def test_study(X, controls, cases):
    """One study: Kruskal-Wallis per genus present in the study, BH FDR,
    direction from the group means (Duvallet's compare_otus_teststat + sign_results)."""
    present = X.columns[(X.loc[controls + cases] > 0).any(axis=0)]
    rows = []
    for g in present:
        try:
            h, p = kruskalwallis(X.loc[controls, g], X.loc[cases, g])
            h, p = float(h), float(p)
        except Exception:
            h, p = 0.0, 1.0
        rows.append({"feature": g, "mean_control": X.loc[controls, g].mean(),
                     "mean_case": X.loc[cases, g].mean(), "H": h, "p": p})
    res = pd.DataFrame(rows)
    res["q"] = false_discovery_control(res["p"].to_numpy(), method="bh")
    res["effect_case_minus_control"] = res["mean_case"] - res["mean_control"]
    res["significant"] = res["q"] < Q_THRESHOLD
    res["direction"] = np.select(
        [~res["significant"], res["effect_case_minus_control"] > 0, res["effect_case_minus_control"] < 0],
        ["not significant", "enriched in patients", "depleted in patients"], default="no difference")
    return res, len(X.columns) - len(present)


def analyse(X, lab, case, control, names):
    """Every study separately, then consistency across studies."""
    per_study, summary = [], []
    for s in sorted(set(lab["StudyID"])):
        sub = lab[lab["StudyID"] == s]
        controls = list(sub.index[sub["Disease"] == control])
        cases = list(sub.index[sub["Disease"] == case])
        name = names.get(s, s)
        if not controls or not cases:
            summary.append({"study": name, "StudyID": s, "controls": len(controls), "cases": len(cases),
                            "tested": False, "note": "needs both cases and controls"})
            continue
        res, absent = test_study(X, controls, cases)
        res.insert(0, "study", name)
        per_study.append(res)
        sig = res[res["significant"]]
        up = int((sig["direction"] == "enriched in patients").sum())
        down = int((sig["direction"] == "depleted in patients").sum())
        summary.append({"study": name, "StudyID": s, "controls": len(controls), "cases": len(cases),
                        "tested": True, "genera_tested": len(res), "genera_absent_not_tested": absent,
                        "significant_q<0.05": len(sig), "enriched_in_patients": up,
                        "depleted_in_patients": down,
                        "percent_enriched_in_patients": 100 * up / len(sig) if len(sig) else np.nan})
    long = pd.concat(per_study, ignore_index=True) if per_study else pd.DataFrame()
    return long, pd.DataFrame(summary)


def consistency(long, features):
    """Duvallet: consistently associated = significant in the same direction
    in at least two studies."""
    studies = list(dict.fromkeys(long["study"]))
    wide = pd.DataFrame(index=pd.Index(features, name="feature"))
    wide["name"] = [display_name(f) for f in wide.index]
    for s in studies:
        d = long[long["study"] == s].set_index("feature")
        wide[f"p_{s}"] = d["p"]          # raw p: q also depends on every other genus's p
        wide[f"q_{s}"] = d["q"]
        wide[f"direction_{s}"] = d["direction"].reindex(wide.index).fillna("not present")
    dirs = wide[[f"direction_{s}" for s in studies]]
    wide["studies_enriched"] = (dirs == "enriched in patients").sum(axis=1)
    wide["studies_depleted"] = (dirs == "depleted in patients").sum(axis=1)
    up, down = wide["studies_enriched"] >= MIN_STUDIES, wide["studies_depleted"] >= MIN_STUDIES
    wide["consistently_associated"] = np.select(
        [up & down, up, down], ["mixed", "enriched in patients", "depleted in patients"], default="no")
    return wide.reset_index().sort_values(["consistently_associated", "studies_enriched", "studies_depleted"],
                                          ascending=[True, False, False])


def alpha_diversity(X, lab, case, control, names):
    """Richness (genera present) and Shannon diversity per study, patients vs
    controls (Mann-Whitney). In the first CRC run, Indian CRC samples carried
    many more genera than Indian controls (median 145 vs 115) while China
    showed the opposite trend; a shift like that makes most significant genera
    look "enriched in patients" and should be reported with the results."""
    rows = []
    P = X.div(X.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    shannon = -(P.where(P > 0, 1) * np.log(P.where(P > 0, 1))).sum(axis=1)
    richness = (X > 0).sum(axis=1)
    for s in sorted(set(lab["StudyID"])):
        sub = lab[lab["StudyID"] == s]
        ca, co = sub.index[sub["Disease"] == case], sub.index[sub["Disease"] == control]
        if not len(ca) or not len(co):
            continue
        for metric, v in (("richness", richness), ("shannon", shannon)):
            rows.append({"study": names.get(s, s), "StudyID": s, "metric": metric,
                         "median_patients": float(v[ca].median()), "median_controls": float(v[co].median()),
                         "mannwhitney_p": float(mannwhitneyu(v[ca], v[co]).pvalue)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- figures --
def cell_colour(q, effect):
    """Duvallet's heatmap colouring: red = higher in patients, blue = higher in
    controls; full colour when q < 0.05, fading to grey as q approaches 1."""
    if q != q:                                             # not present in this study
        return WHITE
    base = RED if effect > 0 else BLUE if effect < 0 else GREY
    w = 1.0 if q < Q_THRESHOLD else 0.45 * (1 - (q - Q_THRESHOLD) / (1 - Q_THRESHOLD))
    return tuple(w * b + (1 - w) * g for b, g in zip(base, GREY))


def plot_heatmap(long, cons, label, path):
    """Genera significant in at least one study x studies, plus a column for
    the consistency across studies (Duvallet Fig. 3a / Supplementary Fig. 14).
    Every significant genus, unclassified ones included, is written to
    signed_q_heatmap.xlsx; the figure leaves out the unclassified genera."""
    studies = list(dict.fromkeys(long["study"]))
    hits = long.loc[long["significant"], "feature"].unique()
    if not len(hits):
        return
    c_all = cons.set_index("feature").loc[hits]
    table = c_all.reset_index()
    table.insert(2, "unclassified", table["name"].str.startswith("unclassified"))
    try:
        table.to_excel(Path(path).with_suffix(".xlsx"), index=False)
    except ImportError:                                    # openpyxl missing
        table.to_csv(Path(path).with_suffix(".csv"), index=False)
    hits = [f for f in hits if not str(c_all.loc[f, "name"]).startswith("unclassified")]
    if not hits:
        return
    q = long.pivot(index="feature", columns="study", values="q").reindex(index=hits, columns=studies)
    eff = long.pivot(index="feature", columns="study",
                     values="effect_case_minus_control").reindex(index=hits, columns=studies)
    c = cons.set_index("feature").loc[hits]
    order = {"enriched in patients": 0, "depleted in patients": 1, "mixed": 2, "no": 3}
    rows = sorted(hits, key=lambda f: (order[c.loc[f, "consistently_associated"]], np.nanmin(q.loc[f].to_numpy())))
    rgb = np.array([[cell_colour(q.loc[f, s], eff.loc[f, s]) for s in studies]
                    + [CONSISTENT[c.loc[f, "consistently_associated"]]] for f in rows])
    names = list(c.loc[rows, "name"])
    seen = {}
    for i, n in enumerate(names):                          # keep duplicate names apart
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[i] = f"{n} ({seen[n]})"
    cols = studies + [f"consistent\n(>= {MIN_STUDIES} studies)"]
    fig, ax = plt.subplots(figsize=(3.2 + 0.9 * len(cols), 1.6 + 0.2 * len(rows)))
    ax.imshow(rgb, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(cols)), cols, fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), names, fontsize=7)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="minor", length=0)
    ax.axvline(len(studies) - 0.5, color="black", lw=1)
    ax.set_title(f"{label}\nKruskal-Wallis per study, BH FDR (classified genera; all genera in "
                 f"signed_q_heatmap.xlsx)", fontsize=9, pad=28)
    legend = [Patch(color=RED, label="higher in patients, q < 0.05"),
              Patch(color=BLUE, label="higher in controls, q < 0.05"),
              Patch(color=cell_colour(0.5, 1), label="not significant (fades to grey as q -> 1)"),
              Patch(facecolor=WHITE, edgecolor="grey", label="not present in the study"),
              Patch(facecolor=CONSISTENT["no"], edgecolor="0.7", label="consistent column: not significant in the\n"
                                                  f"same direction in >= {MIN_STUDIES} studies")]
    if (c.loc[rows, "consistently_associated"] == "mixed").any():
        legend.append(Patch(color=CONSISTENT["mixed"], label="consistent column: mixed directions"))
    ax.legend(handles=legend, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_summary(summary, path):
    """Per study and input: number of significant genera and the percentage of
    them enriched in patients (Duvallet Fig. 2b; no point if none significant)."""
    s = summary[summary["tested"]].reset_index(drop=True)
    if s.empty:
        return
    y = np.arange(len(s))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 1.2 + 0.4 * len(s)), sharey=True,
                                 gridspec_kw={"width_ratios": [1, 1.3]})
    sig = s["significant_q<0.05"].to_numpy()
    a1.scatter(np.where(sig > 0, sig, np.nan), y, color="black", zorder=3)
    a1.set_xlabel("genera with q < 0.05")
    a1.set_xlim(left=0)
    pct = s["percent_enriched_in_patients"].to_numpy(dtype=float)
    a2.axvline(0, color=BLUE, lw=2)
    a2.axvline(100, color=RED, lw=2)
    a2.scatter(pct, y, c=[tuple(w * r + (1 - w) * b for r, b in zip(RED, BLUE)) if w == w else WHITE
                          for w in pct / 100], edgecolor="black", zorder=3)
    a2.set_xlim(-5, 105)
    a2.set_xlabel("% of significant genera enriched in patients\n(0 = all health-associated, 100 = all disease-associated)")
    a1.set_yticks(y, [f"{i}  |  {st}" for i, st in zip(s["input"], s["study"])], fontsize=8)
    for a in (a1, a2):
        a.grid(axis="x", color="0.9")
        for k in range(1, len(s)):
            if s.loc[k, "input"] != s.loc[k - 1, "input"]:
                a.axhline(y[k] + 0.5, color="0.6", lw=0.8)
    fig.suptitle("Differential abundance per study (Kruskal-Wallis, BH FDR)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--inputs-dir", required=True)
    ap.add_argument("--out", required=True, help="results root; statistics go to <out>/<COND>_RUN/statistics/")
    ap.add_argument("--case", help="case label in the Disease column (default: the condition)")
    ap.add_argument("--control", default="Healthy")
    for k in INPUTS:
        ap.add_argument(f"--{k}")
    ap.add_argument("--meta")
    ap.add_argument("--id-col"), ap.add_argument("--study-col"), ap.add_argument("--label-col")
    ap.add_argument("--study-names", default="", help="e.g. PRJEB53415=India,PRJNA824020=China")
    args = ap.parse_args()
    t0 = time.time()
    case, cond = args.case or args.condition, args.condition
    meta_path = Path(args.meta) if args.meta else find(args.inputs_dir, f"metadata_{cond}")
    if meta_path is None:
        raise SystemExit("metadata file not found")
    meta = read_metadata(meta_path, args)
    names = dict(p.split("=", 1) for p in args.study_names.split(",") if "=" in p)
    root = Path(args.out) / f"{cond}_RUN" / "statistics"
    root.mkdir(parents=True, exist_ok=True)
    print(f"=== ML-GutTIC statistics (Duvallet 2017) | {cond} | '{case}' vs '{args.control}' ===")

    overall, used, all_summaries = [], {}, []
    for key, (label, stem) in INPUTS.items():
        path = Path(getattr(args, key)) if getattr(args, key) else find(args.inputs_dir, f"{stem}_{cond}")
        if path is None or not path.exists():
            print(f"  {label}: file not found, skipped")
            continue
        X, lab = load_input(path, meta, case, args.control)
        long, summary = analyse(X, lab, case, args.control, names)
        out = root / slug(label)
        out.mkdir(exist_ok=True)
        long.insert(2, "name", [display_name(f) for f in long["feature"]])
        long.to_csv(out / "kruskal_wallis_per_study.csv", index=False)
        summary.to_csv(out / "per_study_summary.csv", index=False)
        cons = consistency(long, list(X.columns))
        cons.to_csv(out / "consistency_across_studies.csv", index=False)
        (out / "figures").mkdir(exist_ok=True)
        plot_heatmap(long, cons, label, out / "figures" / "signed_q_heatmap.png")
        alpha_diversity(X, lab, case, args.control, names).to_csv(out / "alpha_diversity_per_study.csv",
                                                                  index=False)
        all_summaries.append(summary.assign(input=label))
        overall.append({"input": label, "samples": len(lab), "genera": X.shape[1],
                        "studies_tested": int(summary["tested"].sum()),
                        "consistently_enriched_in_patients": int((cons["consistently_associated"] == "enriched in patients").sum()),
                        "consistently_depleted_in_patients": int((cons["consistently_associated"] == "depleted in patients").sum()),
                        "mixed": int((cons["consistently_associated"] == "mixed").sum())})
        used[key] = str(path)
        print(f"  {label}: {len(lab)} samples, {X.shape[1]} genera, "
              f"{int(summary['tested'].sum())} studies tested -> {out}")

    pd.DataFrame(overall).to_csv(root / "statistics_summary.csv", index=False)
    if all_summaries:
        (root / "figures").mkdir(exist_ok=True)
        plot_summary(pd.concat(all_summaries, ignore_index=True), root / "figures" / "per_study_summary.png")
    (root / "run_info_statistics.json").write_text(json.dumps({
        "condition": cond, "case": case, "control": args.control, "files": used, "metadata": str(meta_path),
        "method": "Duvallet 2017: per-study Kruskal-Wallis (scipy.stats.mstats.kruskalwallis), "
                  "BH FDR within study, direction by means, consistent = same direction in >= 2 studies",
        "q_threshold": Q_THRESHOLD, "min_studies": MIN_STUDIES, "re_closure": False,
        "python": platform.python_version(), "scipy": scipy.__version__, "pandas": pd.__version__,
        "seconds": round(time.time() - t0, 1)}, indent=2))
    print(f"=== finished in {time.time() - t0:.1f} s; results in {root} ===")


if __name__ == "__main__":
    main()
