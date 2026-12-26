#!/usr/bin/env python3
"""Step 2: the new construction head to head with the classical methods.
Builds the Doc content (prose + native table specs) from the step-1 results plus the
unpenalised Cox runs, all on identical folds."""
import json, os
import numpy as np
import pandas as pd

BASE = "/downloads/hybrid_v2"
OUT = f"{BASE}/v3_doc"
os.makedirs(OUT, exist_ok=True)

sim = pd.read_csv(f"{BASE}/results/v3_sim.csv")
extra = pd.read_csv(f"{BASE}/results/v3_extra.csv")
real = pd.read_csv(f"{BASE}/results/v3_real.csv")
user = pd.read_csv(f"{BASE}/results/v3_userdata.csv")
if "structure" not in user.columns:
    user["structure"] = "real"
sim = pd.concat([sim, extra[extra.dataset == "sim"]], ignore_index=True)
real = pd.concat([real, extra[extra.dataset.isin(["metabric", "gbsg2"])]], ignore_index=True)
user = pd.concat([user, extra[extra.dataset == "userdata"]], ignore_index=True)

ROWS = [
    ("ref_cox_unpenalised", "Cox PH, linear, unpenalised"),
    ("ref_cox_linear", "Ridge Cox (alpha = 0.1)"),
    ("ref_cox_spline4", "Cox PH with natural cubic splines (4 knots)"),
    ("plain_coxnet", "Elastic-net Cox (penalty by inner CV)"),
    ("plain_rsf", "Random survival forest"),
    ("m2_rsf", "Random survival forest + structure-into-Cox"),
    ("plain_gbm", "Gradient boosting"),
    ("m2_gbm", "Gradient boosting + structure-into-Cox"),
]
BLOCKS, TABLES = [], {}


def h1(t): BLOCKS.append(("h1", t))
def h2(t): BLOCKS.append(("h2", t))
def h3(t): BLOCKS.append(("h3", t))
def p(t): BLOCKS.append(("p", t))
def li(t): BLOCKS.append(("li", t))
def cap(t): BLOCKS.append(("cap", t))


def ms(x):
    x = pd.Series(x).dropna()
    return f"{x.mean():.3f} ({x.std(ddof=1):.3f})" if len(x) > 1 else f"{x.mean():.3f}"


def get(df, model, metric):
    s = df[df.model == model][metric].dropna()
    return s


def add_metric_table(key, title, df):
    rows = [["Model", "Harrell C", "Uno IPCW C", "Integrated Brier"]]
    for m, nm in ROWS:
        if not (df.model == m).any():
            continue
        rows.append([nm, ms(get(df, m, "c_harrell")), ms(get(df, m, "c_uno")),
                     ms(get(df, m, "ibs"))])
    TABLES[key] = rows
    cap(title)
    BLOCKS.append(("table", key))


def paired(df, a, b, metric="c_harrell"):
    keys = ["structure", "n", "cens_target", "rho", "repeat", "fold"]
    if "structure" not in df.columns or df.structure.iloc[0] == "real":
        keys = ["dataset", "repeat", "fold"]
    w = df.pivot_table(index=keys, columns="model", values=metric)
    d = (w[a] - w[b]).dropna()
    return d.mean(), d.std(ddof=1), int((d > 0).sum()), len(d)


def add_paired_table(key, title, parts):
    rows = [["Scenario", "GBM+M2 minus spline Cox", "Folds won",
             "GBM+M2 minus plain GBM", "Folds won"]]
    for label, df in parts:
        if not len(df) or not (df.model == "m2_gbm").any():
            continue
        a1, s1, w1, n1 = paired(df, "m2_gbm", "ref_cox_spline4")
        a2, s2, w2, n2 = paired(df, "m2_gbm", "plain_gbm")
        rows.append([label, f"{a1:+.3f} ({s1:.3f})", f"{w1}/{n1}",
                     f"{a2:+.3f} ({s2:.3f})", f"{w2}/{n2}"])
    TABLES[key] = rows
    cap(title)
    BLOCKS.append(("table", key))


def simcat(model, metric="c_harrell", structure=None, extra_df=None):
    df = sim if structure else sim
    s = df[(df.model == model) & (df.structure == structure)] if structure else df[df.model == model]
    return s[metric].dropna().mean()


inter = sim[sim.structure == "interactions"]
smooth = sim[sim.structure == "smooth"]
mixed = sim[sim.structure == "mixed"]
linear = sim[sim.structure == "linear"]
met = real[real.dataset == "metabric"]
gb = real[real.dataset == "gbsg2"]

h1("Structure-into-Cox against the classical survival models")
p("Step 2 report. Analysis date 14 December 2026. Every number is from held-out folds only, on the identical folds used in step 1. Prepared for Dr. Samer Sahl.")

h2("1. What is being compared and why")
p("Step 1 established that the merge architecture decides the outcome and the base learner decides whether there is anything to merge. The winning combination was structure-into-Cox on a gradient-boosting base. This report puts that construction head to head with the classical survival models a reviewer will expect to see, on identical folds, so the question is no longer whether it beats its own base but whether it is worth using at all next to Cox regression.")
p("Rows: Cox PH linear (unpenalised), ridge Cox, Cox PH with 4-knot natural cubic splines on every continuous covariate, elastic-net Cox with the penalty chosen by inner cross-validation, random survival forest, random survival forest with structure-into-Cox, gradient boosting, and gradient boosting with structure-into-Cox. The forest row pair and the boosting row pair are there so the base learner's contribution is visible next to the construction's contribution.")
p("Everything is fitted inside the training fold: the trees, the extracted interaction pairs, the spline basis knots, the standardisation, the median imputation and the elastic-net penalty. Held-out folds are only ever predicted. Metrics: Harrell C-index, Uno IPCW C-index, integrated Brier score. Differences are reported against the fold-to-fold standard deviation; no p-values.")

h2("2. Simulation results")
add_metric_table("T_int", "Interaction truth (12 cells, 60 held-out folds, n = 1200). Mean (sd) over folds.", inter)
add_metric_table("T_smo", "Smooth additive truth (12 cells, 60 held-out folds).", smooth)
add_metric_table("T_mix", "Mixed truth: one linear effect, one smooth effect, one product (12 cells).", mixed)
add_metric_table("T_lin", "Linear truth (12 cells, 60 held-out folds).", linear)

h2("3. Real data")
add_metric_table("T_met", "METABRIC overall survival: 1980 patients, 1144 deaths, clinical covariates only.", met)
add_metric_table("T_gbs", "GBSG2: 686 patients, 299 events.", gb)
add_metric_table("T_usr", "His own cohort file: 548 patients, 456 deaths, 20 covariates, 3x5 stratified folds.", user)

h2("4. The paired comparison that decides the claim")
add_paired_table("T_pair", "GBM + structure-into-Cox against spline Cox and against its own plain base. "
                 "Difference in Harrell C, fold-level sd of the difference, and folds won.",
                 [("Interaction truth", inter), ("Smooth truth", smooth),
                  ("Mixed truth", mixed), ("Linear truth", linear),
                  ("METABRIC", met), ("GBSG2", gb), ("His own file", user)])

# ---------------------------------------------------------------- numbers for the prose
a_int, s_int, w_int, n_int = paired(inter, "m2_gbm", "ref_cox_spline4")
b_int, sb_int, wb_int, nb_int = paired(inter, "m2_gbm", "plain_gbm")
a_smo, s_smo, w_smo, n_smo = paired(smooth, "m2_gbm", "ref_cox_spline4")
a_lin, s_lin, w_lin, n_lin = paired(linear, "m2_gbm", "ref_cox_spline4")
a_mix, s_mix, w_mix, n_mix = paired(mixed, "m2_gbm", "ref_cox_spline4")
a_met, s_met, w_met, n_met = paired(met, "m2_gbm", "ref_cox_spline4")
a_gbs, s_gbs, w_gbs, n_gbs = paired(gb, "m2_gbm", "ref_cox_spline4")
a_usr, s_usr, w_usr, n_usr = paired(user, "m2_gbm", "ref_cox_spline4")
rsf_int = simcat("m2_rsf", structure="interactions")
rsf_plain_int = simcat("plain_rsf", structure="interactions")

h2("5. What the table means for a paper")
p(f"The row a reviewer will look at first is spline Cox, because it is the strongest classical additive model and it is the one that already captures most nonlinearity. Against that row the construction wins only in the interaction scenario: {a_int:+.3f} in Harrell C with a fold sd of {s_int:.3f}, winning {w_int} of {n_int} folds. In the smooth scenario it loses {abs(a_smo):.3f}, in the mixed scenario {a_mix:+.3f}, in the linear scenario {a_lin:+.3f}. On METABRIC it is {a_met:+.3f}, on GBSG2 {a_gbs:+.3f}, on his own file {a_usr:+.3f}.")
p(f"The row a reviewer will look at second is the plain gradient boosting model, because a hybrid that does not beat its own base is not a contribution. Against that row the construction gains {b_int:+.3f} in the interaction scenario (fold sd {sb_int:.3f}, {wb_int} of {nb_int} folds). That is the paper's actual claim: the gain comes from writing the ensemble's interaction structure into the Cox model rather than from the ensemble itself, and it is measurable only where the truth contains products.")
p(f"The third thing a reviewer will check is whether the result survives on real data. It does not: no dataset in this study separates the models, and the construction sits within one fold sd of spline Cox everywhere. A paper that presents this honestly has a mechanism result with a boundary, not an accuracy claim, and the boundary is visible in the same table.")

h2("6. Figures")
li("Figure 1: discrimination by model across the four simulation scenarios, with spline Cox as the reference line.")
li("Figure 2: plain base versus M1 score-into-Cox versus M2 structure-into-Cox for each base learner on the interaction scenario.")
li("Figure 3: the cost of the construction, M2 versus the plain base in the interaction and smooth scenarios.")
li("Figure 4: Kaplan-Meier by predicted-risk group for gradient boosting on METABRIC, split at the median out-of-fold risk, with numbers at risk.")
li("Figure 5: integrated Brier score by model across the four simulation scenarios and the three real datasets.")
p("All figures are supplied as separate 300 dpi PNG files with their captions in the accompanying message.")

h2("7. Reproducibility")
p("Scripts: step2_extra.py (unpenalised Cox and out-of-fold risks on identical folds), step2_report.py (this document), step2_figures.py (the five figures), plus hybrid_v3.py and its helpers for the models themselves. Per-fold results: v3_sim_per_fold.csv, v3_real_per_fold.csv, v3_userdata_per_fold.csv and v3_extra_per_fold.csv. Seeds are deterministic, derived from a hash of the cell description, so the folds are reproducible exactly.")

h2("Change log")
p("14 December 2026. First version. All models on identical folds; unpenalised Cox added for this report.")

# ---------------------------------------------------------------- emit
text_parts, ranges = [], []
idx = 1
for style, t in BLOCKS:
    line = t + "\n"
    ranges.append({"style": style, "start": idx, "end": idx + len(t), "par_end": idx + len(line),
                   "key": t if style == "table" else None})
    text_parts.append(line)
    idx += len(line)
full = "".join(text_parts)
reqs = [{"insertText": {"location": {"index": 1}, "text": full}}]
for r in ranges:
    if r["style"] in ("h1", "h2", "h3"):
        st = {"h1": "HEADING_1", "h2": "HEADING_2", "h3": "HEADING_3"}[r["style"]]
        reqs.append({"updateParagraphStyle": {
            "range": {"startIndex": r["start"], "endIndex": r["par_end"]},
            "paragraphStyle": {"namedStyleType": st}, "fields": "namedStyleType"}})
    elif r["style"] == "li":
        reqs.append({"createParagraphBullets": {
            "range": {"startIndex": r["start"], "endIndex": r["par_end"]},
            "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE"}})
    elif r["style"] == "cap":
        reqs.append({"updateTextStyle": {
            "range": {"startIndex": r["start"], "endIndex": r["end"]},
            "textStyle": {"italic": True, "fontSize": {"magnitude": 9, "unit": "PT"}},
            "fields": "italic,fontSize"}})

json.dump({"requests": reqs}, open(f"{OUT}/batch1.json", "w"))
json.dump(TABLES, open(f"{OUT}/tables.json", "w"), indent=1)
open(f"{OUT}/text.txt", "w").write(full)
print("tables:", len(TABLES), "blocks:", len(BLOCKS), "chars:", len(full))
for k, v in TABLES.items():
    print(k, len(v), "x", len(v[0]), "| max width", max(len(str(c)) for r in v for c in r))
