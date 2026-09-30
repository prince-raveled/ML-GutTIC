#!/usr/bin/env python3
"""
Step 9D check 5: do the ML key genera agree with the statistics branch?

This is the only place where the two branches meet. Run it after both have
finished; it reads their outputs and changes neither. Everything is inside
<out>/<COND>_RUN/:
  results/<input>/key_genera.csv                     (guttic_ml.py, read)
  statistics/<input>/consistency_across_studies.csv  (guttic_stats.py, read)
  check5/                                            (written here)

Check 5 passes when the genus is consistently associated with the disease in
the statistics (Duvallet: significant, q < 0.05, in the same direction in at
least two studies) and that direction matches the ML direction:
  ML "toward case"    = statistics "enriched in patients"
  ML "toward control" = statistics "depleted in patients"
A genus the ML run labelled "supported (pending statistics)" (checks 1-4)
becomes a "key genus" when check 5 passes.

Usage:
  python check5.py --condition CRC --out ../results
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FOLDERS = ["1_uncorrected", "2_MMUPHin_Disease", "3_MMUPHin_study_only", "4_MMUPHin_Disease_from_1"]
EXPECTED = {"toward case": "enriched in patients", "toward control": "depleted in patients"}


def check5(key, cons):
    stats = cons.set_index("feature")
    missing = sorted(set(key["feature"]) - set(stats.index))
    if missing:
        raise SystemExit(f"ML genera not found in the statistics table: {missing[:3]}")
    out = key.drop(columns=["check5_statistics"], errors="ignore").copy()
    studies = [c[len("direction_"):] for c in stats.columns if c.startswith("direction_")]
    for s in studies:
        out[f"stat_q_{s}"] = out["feature"].map(stats[f"q_{s}"])
        out[f"stat_direction_{s}"] = out["feature"].map(stats[f"direction_{s}"])
    out["stat_consistently_associated"] = out["feature"].map(stats["consistently_associated"])
    expected = out["direction"].map(EXPECTED)
    passed = out["stat_consistently_associated"] == expected
    out["check5"] = np.where(passed, "pass", "fail")
    out["check5_detail"] = np.select(
        [passed, expected.isna(), out["stat_consistently_associated"] == "no",
         out["stat_consistently_associated"] == "mixed"],
        ["pass", "no ML direction", "not significant in >= 2 studies", "mixed directions"],
        default="opposite direction")
    supported = out["label"] == "supported (pending statistics)"
    out["final_label"] = np.where(supported & passed, "key genus",
                                  np.where(supported, "supported, not confirmed by statistics", out["label"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--out", required=True, help="results root, the same --out as guttic_ml.py and guttic_stats.py")
    args = ap.parse_args()
    run = Path(args.out) / f"{args.condition}_RUN"
    ml, stats, out_root = run / "results", run / "statistics", run / "check5"
    for d, what in ((ml, "guttic_ml.py"), (stats, "guttic_stats.py")):
        if not d.exists():
            raise SystemExit(f"{d} not found: run {what} first")
    out_root.mkdir(exist_ok=True)
    rows = []
    for folder in FOLDERS:
        kfile = ml / folder / "key_genera.csv"
        sfile = stats / folder / "consistency_across_studies.csv"
        if not kfile.exists() or not sfile.exists():
            print(f"  {folder}: ML or statistics result missing, skipped")
            continue
        key = pd.read_csv(kfile) if kfile.stat().st_size > 1 else pd.DataFrame()
        if key.empty:
            print(f"  {folder}: no ML key-genera candidates")
            continue
        res = check5(key, pd.read_csv(sfile))
        res.to_csv(out_root / f"{folder}_key_genera_with_check5.csv", index=False)
        rows.append({"input": folder, "ml_candidates": len(res),
                     "supported_checks_1_to_4": int((res["label"] == "supported (pending statistics)").sum()),
                     "key_genera_all_5_checks": int((res["final_label"] == "key genus").sum())})
        print(f"  {folder}: done")
    pd.DataFrame(rows).to_csv(out_root / "check5_summary.csv", index=False)
    print(f"=== results in {out_root} ===")


if __name__ == "__main__":
    main()
