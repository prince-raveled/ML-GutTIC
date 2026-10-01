"""Build CRC_RUN_guide.html: the methodology explained plainly, a folder map, and every image in
results/CRC_RUN with 2-5 lines (what it is, which step, what it shows). Image-specific numbers are read
from the result CSVs. The page sits in results/CRC_RUN and links the images by relative path.

Usage: python build_guide.py [path/to/results/CRC_RUN]
       (default: ../../results/CRC_RUN next to this script's repository)
Note: the "What the whole analysis found" section is written by hand from the
first CRC run; update it after a re-run. Every per-image text is read from the
result CSVs.
"""
import html
import re
import sys
from pathlib import Path

import pandas as pd

RUN = (Path(sys.argv[1]) if len(sys.argv) > 1
       else Path(__file__).resolve().parents[2] / "results" / "CRC_RUN").resolve()
WIN = str(RUN)                       # shown as each figure's location
ML, ST = RUN / "results", RUN / "statistics"
INPUTS = {"1_uncorrected": "#1 uncorrected", "2_MMUPHin_Disease": "#2 MMUPHin + Disease",
          "3_MMUPHin_study_only": "#3 MMUPHin study only", "4_MMUPHin_Disease_from_1": "#4 MMUPHin + Disease (from #1)",
          "1_presence_absence": "#1 presence-absence"}
MODELS = ["rf", "et", "xgb", "hgb", "ridge", "lasso", "enet", "svm", "knn", "mlp"]
NAMES = {"rf": "Random forest", "et": "Extra trees", "xgb": "XGBoost", "hgb": "HistGradientBoosting", "ridge": "Ridge",
         "lasso": "LASSO", "enet": "Elastic net", "svm": "SVM (RBF)", "knn": "KNN", "mlp": "MLP"}
SLUG_TEST = {"mixed_CV": "mixed CV", "within_India": "within India", "within_China": "within China",
             "LOSO_India_held_out": "LOSO: India held out", "LOSO_China_held_out": "LOSO: China held out"}
TEST_DESC = {"mixed CV": "mixed cross-validation (India + China together, 5-fold × 5 seeds)",
             "within India": "5-fold cross-validation inside India only",
             "within China": "5-fold cross-validation inside China only",
             "LOSO: India held out": "cross-cohort test: trained on China, tested on India (LOSO)",
             "LOSO: China held out": "cross-cohort test: trained on India, tested on China (LOSO)"}
e = html.escape

allm = pd.read_csv(ML / "all_metrics_summary.csv")
per_seed = {k: pd.read_csv(ML / k / "metrics_per_seed.csv") for k in INPUTS}
ranks = {k: pd.read_csv(ML / k / "model_ranks.csv") for k in INPUTS}
fried = {k: pd.read_csv(ML / k / "friedman.csv") for k in INPUTS}
shap = {k: pd.read_csv(ML / k / "shap_importance.csv") for k in INPUTS if (ML / k / "shap_importance.csv").exists()}
wil = pd.read_csv(ML / "input_comparison" / "wilcoxon_across_models.csv")
best = {k: pd.read_csv(ML / k / "best_model_selected_and_confirmed.csv") for k in list(INPUTS)[:4]}
stsum = {k: pd.read_csv(ST / k / "per_study_summary.csv") for k in list(INPUTS)[:4]}
cons = {k: pd.read_csv(ST / k / "consistency_across_studies.csv") for k in list(INPUTS)[:4]}


def fp(p):
    return "&lt; 0.001" if p < 0.001 else f"= {p:.3f}"


def dir_word(d):
    return {"toward case": "→ CRC", "toward control": "→ healthy"}.get(d, "no clear direction")


# --------------------------------------------------------- per-image text ---
def roc_text(k, test):
    s = per_seed[k]; s = s[(s["test"] == test) & (s["seed"] == 12345)].set_index("model")["AUROC"]
    m = allm[(allm["input"] == INPUTS[k]) & (allm["test"] == test)].set_index("model")["AUROC_mean"]
    lines = [f"ROC curves (left) and precision–recall curves (right) of all 10 models — {INPUTS[k]}, "
             f"{TEST_DESC[test]}.",
             f"<b>Step 7</b> (scoring) on the <b>Step 2</b> test “{test}”. Only seed 12345 is drawn; all test people's "
             f"predictions of that seed are scored together.",
             "Read it: the further a curve bows above the dashed chance line, the better that model separates CRC from "
             "healthy. The number in brackets is AUROC (left) or average precision (right).",
             f"Here (seed 12345): best {NAMES[s.idxmax()]} {s.max():.2f}, lowest {NAMES[s.idxmin()]} {s.min():.2f}. "
             f"Over all 5 seeds the mean AUROC ranges {m.min():.2f}–{m.max():.2f} (metrics_summary.csv)."]
    if k == "1_presence_absence":
        lines[1] = (f"<b>Step 10C</b> (presence/absence check): #1 with every genus coded 1 = present, 0 = absent; "
                    f"test “{test}”, seed 12345 drawn.")
    return lines


def cd_text(k, test):
    r = ranks[k][ranks[k]["test"] == test].reset_index(drop=True)
    f = fried[k].set_index("test").loc[test]
    lines = [f"Critical-difference diagram — average rank of the 10 models over the 5 seeds, {INPUTS[k]}, "
             f"{TEST_DESC[test]}.",
             f"<b>Step 8</b> (model comparison): Friedman p {fp(f['p'])}; red bars join models that are NOT "
             f"significantly different (Finner-adjusted p &gt; 0.05). Rank 1 (best) is on the right.",
             f"Here: highest average rank {NAMES[r.loc[0,'model']]} ({r.loc[0,'average_rank']:.1f}), then "
             f"{NAMES[r.loc[1,'model']]} ({r.loc[1,'average_rank']:.1f}); lowest {NAMES[r.iloc[-1]['model']]} "
             f"({r.iloc[-1]['average_rank']:.1f}). Models joined by a red bar are statistically tied.",
             "This ranking is <b>not</b> the “best model” claim (descriptive only: the 5 seeds reuse the same people)."]
    if k in best:
        claims = "; ".join(f"chosen within {b['selected_in'].split()[1]}: {b['selected_model']} ({b['selection_AUROC']:.3f}) "
                           f"→ on {'China' if 'China held out' in b['confirmed_on'] else 'India'} "
                           f"{b['confirmed_AUROC_mean']:.3f}" for _, b in best[k].iterrows())
        lines.append(f"The best-model claim is made only by choosing within one cohort and confirming on the other "
                     f"(best_model_selected_and_confirmed.csv, a table): {claims}.")
    if k == "1_presence_absence":
        lines[1] = lines[1].replace("<b>Step 8</b> (model comparison)", "<b>Step 8</b> on the <b>Step 10C</b> presence/absence data")
    return lines


def auroc_text(k, test):
    if test is None:
        return [f"AUROC of every model in every test, side by side — {INPUTS[k]}.",
                "<b>Step 7/8</b>. One panel per test; dot = mean of the 5 seeds, line = 95% CI of that mean; "
                "the best model of each test is highlighted."]
    m = allm[(allm["input"] == INPUTS[k]) & (allm["test"] == test)].sort_values("AUROC_mean", ascending=False)
    b = m.iloc[0]
    return [f"Model comparison — AUROC of all models, {INPUTS[k]}, {TEST_DESC[test]}.",
            "<b>Step 7/8</b>. Models on the y axis (best at the top), AUROC on the x axis; dot = mean of the 5 "
            "seeds, line = 95% bootstrap CI of that mean, dashed line = chance (0.5).",
            f"Best: {NAMES[b['model']]} {b['AUROC_mean']:.3f} ± {b['AUROC_sd']:.3f} "
            f"(95% CI {b['AUROC_CI_low']:.2f}–{b['AUROC_CI_high']:.2f}); lowest: "
            f"{NAMES[m.iloc[-1]['model']]} {m.iloc[-1]['AUROC_mean']:.3f}. Overlapping CIs mean the "
            "models are not clearly different."]


def heat_text(k):
    s = shap[k]; s = s[s["test"] == "mixed CV"]
    g = s.groupby("name").agg(top20=("in_top20", "sum"), rank1=("rank", lambda r: int((r == 1).sum())),
                              mean_rank=("rank", "mean"))
    g = g.sort_values(["top20", "rank1", "mean_rank"], ascending=[False, False, True])

    def say(n):
        r = g.loc[n]
        return f"{n} (top 20 in {int(r['top20'])} models" + (f", rank 1 in {int(r['rank1'])}" if r["rank1"] else "") + ")"
    names = list(g.index[:3])
    return [f"SHAP rank heatmap — which genera each of the 10 models relied on most, {INPUTS[k]}, mixed CV.",
            "<b>Step 9C</b> (agreement across models). Rows = genera in the top 20 of at least 2 models; the number "
            "in a cell is that genus's rank in that model (1 = most important); yellow = important, dark = not.",
            f"Here the most agreed genera are {say(names[0])}, {say(names[1])} and {say(names[2])}.",
            "A row that is yellow across many columns = different model types agree on that genus (check 3)."]


def bee_text(k, model, test):
    s = shap[k]; s = s[(s["test"] == test) & (s["model"] == model)].sort_values("rank").head(3)
    tops = ", ".join(f"{r['name']} ({dir_word(r['direction'])})" for _, r in s.iterrows())
    lines = [f"SHAP beeswarm for {NAMES[model]} — {INPUTS[k]}, {TEST_DESC[test]}. Each dot is one test person "
             f"(seed 12345 drawn).",
             "<b>Step 9</b> (SHAP). Colour = amount of the genus in that person (red high, blue low); dots right of the "
             "centre line push the prediction toward CRC, left toward healthy. Genera are sorted by importance.",
             f"Over all 5 seeds this model's top 3 genera are: {tops} (shap_importance.csv; the drawn seed may order "
             f"them slightly differently)."]
    if test.startswith("within"):
        lines.append(f"Within-cohort SHAP: what matters inside {test.split()[1]} alone. Not used by the key-genus "
                     f"checks (those use mixed CV and LOSO).")
    return lines


def ic_text(test):
    w = wil[(wil["test"] == test) & (wil["comparison"].str.endswith("vs #1 uncorrected"))]
    parts = []
    for _, r in w.iterrows():
        lab = r["comparison"].split(" vs ")[0].split(" ")[0] + (" presence/absence" if "presence" in r["comparison"] else "")
        parts.append(f"{lab}: {int(r['models_higher'])} higher / {int(r['models_lower'])} lower "
                     f"(median {r['median_difference']:+.3f}, Holm p {fp(r['p_holm'])})")
    lines = [f"Input comparison — each model's AUROC (5-seed mean) on #1, #2, #3, #4"
             + (" and #1 presence/absence" if "presence" in " ".join(w["comparison"]) else "")
             + f", {TEST_DESC[test]}. One line per model.",
             "<b>Step 10B</b> (does batch correction change results?)"
             + (" and <b>Step 10C</b> (presence/absence, after the dotted line)." if "presence" in " ".join(w["comparison"]) else "."),
             "Read it: follow one line left to right; a rise from #1 means that model did better on that input.",
             "Against #1 — " + "; ".join(parts) + "."]
    return lines


def stat_summary_text():
    rows = []
    for k, d in stsum.items():
        d = d.set_index("study")
        rows.append(f"{INPUTS[k].split()[0]}: India {int(d.loc['India','significant_q<0.05'])}, China "
                    f"{int(d.loc['China','significant_q<0.05'])}")
    return ["Differential-abundance summary for every input and both cohorts (Duvallet et al. style).",
            "<b>Statistics branch</b> (Kruskal–Wallis in each cohort separately, Benjamini–Hochberg FDR). Left = number "
            "of genera with q &lt; 0.05; right = % of those genera that are higher in CRC (red line 100 = all "
            "disease-associated, blue line 0 = all health-associated).",
            "Significant genera — " + "; ".join(rows) + ". A row with no point = no significant genus in that cohort."]


def stat_heat_text(k):
    d = stsum[k].set_index("study")
    c = cons[k]; c = c[c["consistently_associated"] != "no"]
    both = ", ".join(f"{r['name']} ({'higher' if r['consistently_associated'].startswith('enriched') else 'lower'} in CRC)"
                     for _, r in c.iterrows()) or "none"
    return [f"Which genera differ between CRC and healthy people in each cohort — {INPUTS[k]}.",
            "<b>Statistics branch</b>, and the input to <b>check 5</b>. Red = higher in CRC, blue = higher in healthy; "
            "full colour = q &lt; 0.05, faded = not significant (greyer as q → 1); white = genus not present in that "
            "cohort. Last column = significant in the same direction in BOTH cohorts.",
            f"Here: India {int(d.loc['India','significant_q<0.05'])} significant genera, China "
            f"{int(d.loc['China','significant_q<0.05'])}. Consistent in both cohorts: {both}."]


def describe(rel):
    parts = Path(rel).parts
    name = Path(rel).stem
    if parts[0] == "statistics":
        return ("Statistics", stat_summary_text() if parts[1] == "figures" else stat_heat_text(parts[1]))
    if parts[1] == "input_comparison":
        return ("Step 10B/10C", ic_text(SLUG_TEST[name.replace("input_comparison_", "")]))
    k = parts[1]
    if name.startswith("roc_pr_"):
        return ("Step 7" if k != "1_presence_absence" else "Step 10C", roc_text(k, SLUG_TEST[name[7:]]))
    if name.startswith("cd_"):
        return ("Step 8", cd_text(k, SLUG_TEST[name[3:]]))
    if name.startswith("model_auroc_"):
        test = SLUG_TEST.get(name[len("model_auroc_"):])
        return ("Step 7/8", auroc_text(k, test))
    if name == "shap_rank_heatmap":
        return ("Step 9", heat_text(k))
    m = re.match(r"shap_beeswarm_([a-z]+)(?:_(within_India|within_China))?$", name)
    if m:
        return ("Step 9", bee_text(k, m.group(1), SLUG_TEST[m.group(2)] if m.group(2) else "mixed CV"))
    return ("", ["(no description)"])


# ------------------------------------------------------------ explanation ---
EXPLAIN = """
<section id="story"><h2>The analysis in one minute</h2>
<p>We asked a simple question: <b>can the bacteria in a stool sample tell a person with colorectal cancer (CRC) from a
healthy person — and does that still work in a different country?</b> We had 149 people from two cohorts, India
(46 CRC, 43 healthy) and China (27 CRC, 33 healthy). For each person we know the share of about 275 bacterial genera in
their gut (16S sequencing, genus level, rare genera removed by a 10% prevalence filter).</p>
<p>We trained <b>ten different machine-learning models</b>, tested them in three honest ways (both countries mixed,
inside one country, and learn-in-one-country-test-in-the-other), and used <b>SHAP</b> to see which bacteria each model
relied on. Separately, a classic <b>statistical test</b> (Duvallet et al.) asked which bacteria really differ between
CRC and healthy people. A bacterium is called a <b>key genus</b> only if the models AND the statistics agree, through five
checks we fixed before seeing any result.</p>
</section>

<section id="steps"><h2>The methodology, step by step</h2>
<p class="hint">For each step: what we did, why, and the papers that did the same (numbers match the docx references).</p>

<h3>Step 1 — The input tables (the “learning table”)</h3>
<p><b>What:</b> one row per person, one column per genus (its relative abundance = share of the sample), plus the answer
(CRC = 1, healthy = 0) and the cohort. We kept four versions of the same data:</p>
<ul><li><b>#1 uncorrected</b> (275 genera) — the <b>primary</b> result, chosen before we saw anything.</li>
<li><b>#2 MMUPHin + Disease</b> (118 genera) — the project's batch-corrected file: MMUPHin removed the India/China
“lab fingerprint” using the disease label as a covariate, then kept genera present in ≥10% of each cohort.</li>
<li><b>#3 MMUPHin study only</b> — #1 corrected for cohort only, <i>without</i> disease labels.</li>
<li><b>#4 MMUPHin + Disease (from #1)</b> — #1 corrected with cohort AND disease. #3 vs #4 isolates the effect of the label.</li></ul>
<p><b>Why #1 is primary:</b> #2 and #4 used everybody's CRC/healthy label <i>before</i> we split people into training and
test groups — the test people's answers leaked into their data, which can make results look better than they are
(Nygaard 2016 [14]; Sun 2025 [6]). <b>Backed by:</b> Duvallet [1], Pekel [7], Lee [3], MMUPHin [10].</p>

<h3>Step 2 — How we test (validation)</h3>
<ul><li><b>Mixed cross-validation:</b> put India + China together, cut into 5 groups with the same CRC:healthy mix. Each
group is the “exam” once while the other 4 are used for learning. Then reshuffle and repeat with 5 fixed seeds
(12345, 1, 7, 2024, 99) so the result doesn't depend on one lucky split → 25 train/test rounds. [1, 2, 5]</li>
<li><b>Leave-one-study-out (LOSO):</b> learn in one country, test in the other — both directions. This is the real
“does it work in a new hospital?” test. [3, 6, 7]</li>
<li><b>Within-cohort:</b> 5-fold inside India only and inside China only — how strong is the signal in each country? [1, 4]</li></ul>
<p>Every model and every input gets exactly the same splits, so comparisons are fair.</p>

<h3>Step 3 — Preparing the numbers (inside each training round)</h3>
<ul><li>Genera that are zero in every training person are dropped (nothing to learn from). [3, 8]</li>
<li><b>Tree models</b> (random forest, extra trees, XGBoost, HistGradientBoosting) use the relative abundance as it is. [4, 5]</li>
<li><b>The other six</b> use the <b>CLR transform</b> (log of each genus relative to that person's average genus — it frees
the numbers from the “must add up to 1” limit), after adding a tiny pseudocount (half of the smallest non-zero training
value) so log(0) never happens; then z-score or min–max scaling, whichever tuning prefers. [2, 3, 5, 6, 8, 10]</li>
<li><b>Golden rule:</b> everything learned from data (which genera, the pseudocount, the scaling) comes from the training
people only and is then applied to the test people. [2, 7]</li></ul>

<h3>Step 4 — The ten models (five types)</h3>
<ul><li><b>Tree-based:</b> random forest, extra trees [11], XGBoost [15], HistGradientBoosting [12] — many decision trees voting.</li>
<li><b>Linear:</b> ridge, LASSO, elastic net (logistic regression) — a weighted sum of genera; LASSO/elastic net can set weights to zero (they pick genera themselves).</li>
<li><b>Kernel:</b> SVM (RBF) — draws a curved boundary between CRC and healthy.</li>
<li><b>Distance:</b> KNN — “you look like your nearest neighbours”.</li>
<li><b>Neural:</b> MLP — a small neural network.</li></ul>
<p>Where they come from: six are Sun et al.'s panel [6] (random forest, XGBoost, LASSO, SVM, KNN, MLP); ridge and elastic net come from Li et al. [4]; extra trees [11] and HistGradientBoosting (the LightGBM-style booster used by Li [4]) complete the tree family. No separate feature selection. [3, 4, 7]</p>

<h3>Step 5 — Tuning (choosing each model's settings)</h3>
<p><b>Nested cross-validation:</b> inside each training group we run a <i>second</i>, smaller 5-fold “practice exam” to
try every setting in a grid (e.g. random forest: 300/500/1,000 trees × sqrt/log2 features × depth None/3/5/7/8),
scored by AUROC. The winning setting is refitted on the whole training group and only then sees the test group. The
test people are never used to choose settings. [2, 5] Grids follow Garach Vélez [5]; tree counts follow Duvallet/Lee [1, 3].</p>

<h3>Step 6 — Class balance</h3>
<p>If one group were much bigger, a model could “win” by always guessing the big group. Our ratio is 76:73 = 1.04, so
nearly balanced: folds are stratified [2] and no class weights were used (the code would switch balanced weights on
automatically above a ratio of 2 [3] — that cut-off is our own choice).</p>

<h3>Step 7 — Scoring</h3>
<ul><li>Each test person gets a probability of CRC; ≥ 0.5 counts as “CRC”. [1, 3, 8]</li>
<li><b>AUROC</b> (main): the chance that a random CRC person gets a higher score than a random healthy person (0.5 = coin
flip, 1 = perfect). Also <b>AUPRC</b>, sensitivity, specificity, precision, NPV, F1, balanced accuracy, MCC and Cohen's
kappa, plus the confusion-matrix counts (TP, FP, TN, FN). [1, 2, 3, 4, 8]</li>
<li>All test predictions of a seed are scored together [7]; we report <b>mean ± SD over the 5 seeds</b>, and a
<b>95% confidence interval</b> from 2,000 bootstrap resamples of seed 12345 [2].</li></ul>

<h3>Step 8 — Comparing models</h3>
<p>In every seed the 10 models are ranked by AUROC; the <b>Friedman test</b> asks “do the ranks differ?”, and
<b>Finner's post-hoc test</b> asks “which pairs differ?”. The <b>critical-difference diagram</b> draws this. [5] It is
descriptive (the seeds reuse the same people) [2]. We never declare one “best model” from the same data; instead the best
model inside one country is tested on the other (discovery → validation) — that result is a table, not an image: <code>results/&lt;input&gt;/best_model_selected_and_confirmed.csv</code>. [3, 6]</p>

<h3>Step 9 — Which bacteria the models rely on (SHAP)</h3>
<ul><li><b>SHAP</b> splits each person's prediction fairly into “credit” for each genus: how much genus X pushed this
person toward CRC or toward healthy. [3, 7, 9]</li>
<li>Explainer matched to the model: TreeExplainer (trees), LinearExplainer (linear), permutation SHAP (SVM, KNN, MLP);
the reference group is always the training people. [9]</li>
<li>Run on mixed CV, both LOSO directions and within each country. Summaries: importance (average size of SHAP), top 20
per model [3], direction (toward CRC/healthy), stability over seeds, agreement across models.</li>
<li><b>Five pre-set checks for a “key genus”:</b> (1) the model works (AUROC CI above 0.5); (2) stable — top 20 in ≥4 of
5 seeds; (3) models agree — ≥ half of models, ≥2 model types; (4) holds across cohorts — top 20 in both the
India-trained and China-trained models, same direction; (5) the statistics agree (below). Labels: <i>key genus</i> (all 5),
<i>supported</i> (1–4), <i>cohort-specific</i> (fails 4), <i>model-specific</i> (fails 3).</li></ul>

<h3>Step 10 — Checks</h3>
<ul><li><b>10A PERMANOVA:</b> how much of the difference between people is due to country vs disease (Bray–Curtis
distance). [3, 4, 7, 16]</li>
<li><b>10B Input comparison:</b> the same model on #1 vs #2/#3/#4, and #4 vs #3 — does batch correction change the
results, and does adding the disease label inflate them? Wilcoxon test across the 10 models, Holm-adjusted. [3–6]</li>
<li><b>10C Presence/absence:</b> rerun everything on #1 with only “genus present or absent” — does the signal survive
without amounts? [5, 8]</li></ul>

<h3>Statistics branch (separate code) and check 5</h3>
<p>Following <b>Duvallet et al. 2017 [1]</b>: each country is tested on its own; for every genus present in that country,
the <b>Kruskal–Wallis test</b> ranks everybody by the amount of that genus and asks whether CRC people sit higher or lower
than healthy people. Because ~275 genera are tested, some would pass by luck, so p-values are corrected with
<b>Benjamini–Hochberg FDR</b> (significant if q &lt; 0.05). A genus is <b>consistently associated</b> if it is significant in
the same direction in both countries. <b>Check 5</b> passes when that direction matches the SHAP direction — the only
place where the ML and the statistics meet.</p>
</section>

<section id="found"><h2>What the whole analysis found (short)</h2>
<ul><li>Within a country the signal is strong (mixed CV AUROC 0.75–0.84; inside India up to 0.88), but across countries
it drops (train India → test China 0.63–0.72; train China → test India 0.37–0.68). Ridge travelled best.</li>
<li>Country explains 23% of the microbiome differences, disease only 1.7% — that is why transfer is hard.</li>
<li>Label-free correction (#3) and presence/absence coding improved cross-country transfer; adding the disease label (#4)
did not help over #3.</li>
<li><b>Fusobacterium_C</b> is the most robust CRC genus: rank 1 in 8/10 models, higher in CRC in both countries, the only
genus passing all five checks (on #3 and #2). On the primary input #1 no genus passes all five, because nothing reached
q &lt; 0.05 in China (Fusobacterium_C q = 0.052).</li></ul>
</section>
"""

FOLDER_INTRO = {
    "results/1_uncorrected/figures": "Input #1 (uncorrected) — the primary result. 5 ROC/PR + 5 CD diagrams (one per test), the SHAP rank heatmap, and SHAP beeswarms for every model (mixed CV and within each cohort).",
    "results/2_MMUPHin_Disease/figures": "Input #2 — the project's MMUPHin file (disease as covariate, 118 genera). Same figure set as #1.",
    "results/3_MMUPHin_study_only/figures": "Input #3 — #1 corrected for cohort only (no labels). Same figure set as #1.",
    "results/4_MMUPHin_Disease_from_1/figures": "Input #4 — #1 corrected for cohort + disease. Same figure set as #1; compare with #3 to see the effect of the label.",
    "results/1_presence_absence/figures": "Step 10C — #1 coded as present/absent. Only mixed CV and the two LOSO tests; no SHAP (this is a performance check).",
    "results/input_comparison": "Step 10B/10C — one figure per test comparing the inputs model by model.",
    "statistics/figures": "Statistics branch — summary over all inputs.",
    "statistics/1_uncorrected/figures": "Statistics branch — input #1.",
    "statistics/2_MMUPHin_Disease/figures": "Statistics branch — input #2.",
    "statistics/3_MMUPHin_study_only/figures": "Statistics branch — input #3.",
    "statistics/4_MMUPHin_Disease_from_1/figures": "Statistics branch — input #4.",
}


def sort_key(rel):
    name = Path(rel).stem
    order = ["model_auroc_all", "model_auroc_mixed", "model_auroc_within_India", "model_auroc_within_China",
             "model_auroc_LOSO_India", "model_auroc_LOSO_China", "roc_pr_mixed", "roc_pr_within_India", "roc_pr_within_China", "roc_pr_LOSO_India", "roc_pr_LOSO_China",
             "cd_mixed", "cd_within_India", "cd_within_China", "cd_LOSO_India", "cd_LOSO_China", "shap_rank"]
    for i, o in enumerate(order):
        if name.startswith(o):
            return (i, name)
    m = re.match(r"shap_beeswarm_([a-z]+)(_within_(India|China))?", name)
    if m:
        return (20 + ["", "India", "China"].index(m.group(3) or "") * 10 + MODELS.index(m.group(1)), name)
    return (99, name)


cards, nav, total = [], [], 0
for folder in FOLDER_INTRO:
    imgs = sorted((p.relative_to(RUN).as_posix() for p in (RUN / folder).glob("*.png")), key=sort_key)
    if not imgs:
        continue
    fid = re.sub(r"[^a-z0-9]+", "-", folder.lower())
    nav.append(f'<a href="#{fid}"><b>{e(folder)}</b><span>{len(imgs)}</span></a>')
    cards.append(f'<section id="{fid}"><h2 class="folder">{e(folder)}</h2>'
                 f'<p class="path">{e(WIN + chr(92) + folder.replace("/", chr(92)))}</p><p>{e(FOLDER_INTRO[folder])}</p>')
    for rel in imgs:
        step, lines = describe(rel)
        total += 1
        cards.append(
            f'<article class="card"><a href="{e(rel)}" target="_blank"><img loading="lazy" src="{e(rel)}" alt="{e(Path(rel).name)}"></a>'
            f'<div class="txt"><div class="head"><span class="badge">{e(step)}</span><b>{e(Path(rel).name)}</b></div>'
            f'<p class="path">{e(WIN + chr(92) + rel.replace("/", chr(92)))}</p>'
            + "".join(f"<p>{ln}</p>" for ln in lines) + "</div></article>")
    cards.append("</section>")

page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CRC run guide</title>
<style>
:root {{ --bg:#fafaf8; --panel:#ffffff; --ink:#1d1d1f; --muted:#5f6368; --line:#e3e3e0; --accent:#1f4e8c; --badge:#e8eef8; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#16181b; --panel:#1f2226; --ink:#e8e8e6; --muted:#a0a4aa; --line:#33373c; --accent:#8db4ef; --badge:#263246; }} }}
:root[data-theme="dark"] {{ --bg:#16181b; --panel:#1f2226; --ink:#e8e8e6; --muted:#a0a4aa; --line:#33373c; --accent:#8db4ef; --badge:#263246; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif; }}
nav {{ position:fixed; top:0; left:0; bottom:0; width:280px; overflow-y:auto; padding:20px 16px; border-right:1px solid var(--line); background:var(--panel); font-size:13px; }}
nav a {{ display:flex; justify-content:space-between; gap:8px; color:var(--ink); text-decoration:none; padding:4px 6px; border-radius:6px; }}
nav a b {{ font-weight:400; overflow-wrap:anywhere; min-width:0; }}
nav a:hover {{ background:var(--badge); }} nav a span {{ color:var(--muted); flex:none; }}
nav .grp {{ margin:14px 0 4px; font-weight:600; color:var(--muted); text-transform:uppercase; font-size:11px; letter-spacing:.05em; }}
main {{ margin-left:280px; padding:28px 40px 80px; max-width:1180px; }}
h1 {{ font-size:26px; margin:0 0 4px; color:var(--accent); }}
h2 {{ font-size:21px; margin:34px 0 8px; color:var(--accent); border-bottom:1px solid var(--line); padding-bottom:4px; }}
h3 {{ font-size:16px; margin:22px 0 4px; }}
.hint, .path {{ color:var(--muted); font-size:12.5px; }} .path {{ font-family:ui-monospace,Consolas,monospace; word-break:break-all; margin:2px 0 6px; }}
.card {{ display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1.1fr); gap:20px; background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px; margin:14px 0; }}
.card img {{ width:100%; max-height:420px; object-fit:contain; background:#fff; border-radius:6px; }}
.card p {{ margin:4px 0; }} .head {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
.badge {{ background:var(--badge); color:var(--accent); font-size:12px; font-weight:600; padding:2px 8px; border-radius:999px; }}
@media (max-width:900px) {{ nav {{ display:none; }} main {{ margin-left:0; padding:16px; }} .card {{ grid-template-columns:1fr; }} }}
</style></head><body>
<nav><div class="grp">Explanation</div><a href="#story">The analysis in one minute</a><a href="#steps">Methodology step by step</a><a href="#found">What it found</a>
<div class="grp">Images ({total})</div>{''.join(nav)}</nav>
<main><h1>CRC run — methodology and every figure explained</h1>
<p class="hint">Folder: {e(WIN)} · click any image to open it full size · numbers are read from the result files.</p>
{EXPLAIN}
<h2>Every image, folder by folder</h2>
<p class="hint">Each card: the file name, its full location, the step it belongs to, how to read it, and what it shows for that input and test.</p>
{''.join(cards)}
</main></body></html>"""
out = RUN / "CRC_RUN_guide.html"
out.write_text(page, encoding="utf-8")
print("images described:", total, "->", out)
