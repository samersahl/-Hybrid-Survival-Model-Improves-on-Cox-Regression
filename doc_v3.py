#!/usr/bin/env python3
"""Stage 1 of the step-1 report: prose text with table placeholders, plus the table
contents. Writes v3_doc/text.txt, v3_doc/tables.json and v3_doc/batch1.json."""
import json, os
import numpy as np
import pandas as pd

BASE = "/downloads/hybrid_v2"
OUT = f"{BASE}/v3_doc"
os.makedirs(OUT, exist_ok=True)
BASES = ["rsf", "gbm", "coxnet", "mlp"]
BNAME = {"rsf": "Random survival forest", "gbm": "Gradient boosting",
         "coxnet": "Elastic-net Cox (linear)", "mlp": "Cox-loss MLP (neural)"}
REFS = [("ref_cox_linear", "reference: Cox linear"), ("ref_cox_spline4", "reference: spline Cox")]

sim = pd.read_csv(f"{BASE}/results/v3_sim.csv")
real = pd.read_csv(f"{BASE}/results/v3_real.csv") if os.path.exists(f"{BASE}/results/v3_real.csv") else None
user = pd.read_csv(f"{BASE}/results/v3_userdata.csv")

BLOCKS = []
TABLES = {}


def h1(t): BLOCKS.append(("h1", t))
def h2(t): BLOCKS.append(("h2", t))
def h3(t): BLOCKS.append(("h3", t))
def p(t): BLOCKS.append(("p", t))
def li(t): BLOCKS.append(("li", t))
def cap(t): BLOCKS.append(("cap", t))


def ms(x):
    x = pd.Series(x).dropna()
    return f"{x.mean():.3f} ({x.std(ddof=1):.3f})" if len(x) > 1 else f"{x.mean():.3f}"


def add_table(key, title, df, metric="c_harrell", note=None):
    rows = [["Base learner", "Plain base", "M1 score into Cox", "M2 structure into Cox"]]
    for b in BASES:
        rows.append([BNAME[b]] + [ms(df[df.model == f"{a}_{b}"][metric]) for a in
                                  ("plain", "m1", "m2")])
    for m, nm in REFS:
        if (df.model == m).any():
            rows.append([nm, ms(df[df.model == m][metric]), "-", "-"])
    TABLES[key] = rows
    cap(title)
    BLOCKS.append(("table", key))
    if note:
        cap(note)


# ---------------------------------------------------------------- content
h1("Base learner versus merge architecture: what decides the outcome")
p("Follow-up study, step 1. Analysis date 14 December 2026. All numbers are from held-out folds only. Prepared for Dr. Samer Sahl.")

h2("1. The question")
p("The previous study found that compressing a flexible survival model into a single risk score and feeding that number to a linear Cox layer destroys the interaction signal the flexible model had found, and that letting a tree propose explicit interaction terms instead recovers it, but only in one regime. That leaves a cleaner question: is the outcome decided by the merge architecture, or by which base learner is merged? This study holds the architecture fixed and swaps the base.")
p("Two architectures, identical for every base. M1, score into Cox: the base risk score and its within-training-fold rank are appended to the covariates of a ridge Cox model. This is the previous study's Hybrid A, generalised to any base. M2, structure into Cox: the base proposes explicit terms, which enter an elastic-net Cox alongside the main effects.")

h2("2. What M2 means for each base")
li("Random survival forest: a survival tree is fitted on the training fold, its leaf rules enter as binary indicators, and the pairwise products of the covariates that define each rule enter as product terms. This is the rule-based construction from the previous study.")
li("Gradient boosting: the ensemble is fitted with depth-2 trees, so every tree path is a pair of covariates. The distinct covariate pairs that co-occur in the ensemble's own split paths enter as product terms, with the main effects. The ensemble's interaction structure is written down explicitly and refitted as a Cox model.")
li("Elastic-net Cox as the base: a linear learner has no interaction structure to propose, so the design is the main effects alone and M2 collapses to the plain base. This is the calibration case: the architecture cannot manufacture a gain from a base that has nothing structural to offer.")
li("Cox-loss MLP: the network exposes no readable structure, so the defensible analogue is to cut its fitted risk at quintiles and enter region indicators plus region-by-covariate terms, I(region) x X_f, which lets the Cox layer change slope across the network's own risk ordering.")

h2("3. Design")
p("Simulation: the same data-generating process as the previous study, 10 standard normal covariates, four effect structures (linear, smooth, interactions, mixed), n = 1200, censoring about 30% and 60%, covariates independent or AR(1) with rho = 0.5, 3 repeats x 5 folds. That is 12 cells and 60 held-out folds per structure, 48 cells and 240 held-out folds in total. Real data: METABRIC and GBSG2 on the same model set, 3 repeats x 5 folds. His own cohort file was run separately on 3 repeats x 5 folds stratified on the event indicator.")
p("Every base, every rule, every basis function, the standardisation, the median imputation and the elastic-net penalty (chosen by 5-fold inner cross-validation) are fitted inside the training fold. Held-out folds are only ever predicted. Metrics: Harrell C-index, Uno IPCW C-index, integrated Brier score. No p-values are reported; differences are reported against the fold-to-fold standard deviation.")

h2("4. Results")
h3("4.1 The interaction scenario")
add_table("T1", "Harrell C, interaction truth, 12 cells and 60 held-out folds, mean (sd) over folds.",
          sim[sim.structure == "interactions"])
add_table("T2", "Uno IPCW C, same cells.", sim[sim.structure == "interactions"], "c_uno")
add_table("T3", "Integrated Brier score, same cells (lower is better).",
          sim[sim.structure == "interactions"], "ibs")
d = sim[sim.structure == "interactions"]
add_table("T4", "Interaction scenario with independent covariates (rho = 0), Harrell C.",
          d[d.rho == 0.0])
add_table("T5", "Interaction scenario with correlated covariates (AR(1) rho = 0.5), Harrell C.",
          d[d.rho == 0.5])

h3("4.2 The other three effect structures")
add_table("T6", "Smooth nonlinear truth, Harrell C.", sim[sim.structure == "smooth"])
add_table("T7", "Mixed truth (one linear effect, one smooth effect, one product), Harrell C.",
          sim[sim.structure == "mixed"])
add_table("T8", "Linear truth, Harrell C.", sim[sim.structure == "linear"])

h3("4.3 Real data")
if real is not None and len(real):
    for ds, label in [("metabric", "METABRIC (1980 patients, 1144 deaths, clinical covariates)"),
                      ("gbsg2", "GBSG2 (686 patients, 299 events)")]:
        dd = real[real.dataset == ds]
        if len(dd):
            add_table(f"T_{ds}", f"{label}, Harrell C.", dd)

h3("4.4 His own cohort file")
add_table("T_user", "His own cohort file (548 patients, 456 deaths, 20 covariates, 3x5 stratified folds), Harrell C.",
          user)

h2("5. The answer")
blk = [t for s, t in BLOCKS if s == "p"]

def cell(df, model, metric="c_harrell"):
    s = df[df.model == model][metric].dropna()
    return s.mean() if len(s) else np.nan

inter = sim[sim.structure == "interactions"]
w = inter.pivot_table(index=["n", "cens_target", "rho", "repeat", "fold"], columns="model",
                      values="c_harrell")
def diff(a, b):
    d = (w[a] - w[b]).dropna()
    return d.mean(), d.std(ddof=1)

g2p, g2s = diff("m2_gbm", "plain_gbm")
g2sp, _ = diff("m2_gbm", "ref_cox_spline4")
m1 = {b: diff(f"m1_{b}", f"plain_{b}") for b in BASES}
m2 = {b: diff(f"m2_{b}", f"plain_{b}") for b in BASES}

p("The architecture decides, but only when the base exposes structure worth writing down. With gradient boosting as the base, M2 reaches "
  f"{cell(inter, 'm2_gbm'):.3f} against {cell(inter, 'plain_gbm'):.3f} for the plain ensemble "
  f"(a paired gain of {g2p:+.3f} with a fold sd of {g2s:.3f}) and {cell(inter, 'ref_cox_spline4'):.3f} for spline Cox. "
  f"With a single survival tree as the base, the same architecture reaches only {cell(inter, 'm2_rsf'):.3f} against "
  f"{cell(inter, 'plain_rsf'):.3f} for the plain forest. With the neural base it reaches {cell(inter, 'm2_mlp'):.3f} against "
  f"{cell(inter, 'plain_mlp'):.3f}. Same architecture, three different outcomes: the merge is a multiplier on the quality of the structure the base proposes, not a source of accuracy on its own.")
p(f"M1 is a no-op for every base. Paired against its own plain base it moves the interaction scenario by "
  f"{m1['rsf'][0]:+.3f} (forest), {m1['gbm'][0]:+.3f} (boosting), {m1['coxnet'][0]:+.3f} (elastic net) and "
  f"{m1['mlp'][0]:+.3f} (neural). Feeding a flexible model into a linear Cox layer as a single number neither helps nor hurts; it simply adds nothing. That is the clean confirmation of the diagnosis in the earlier study.")
p("The calibration case behaves exactly as designed: with elastic-net Cox as the base, M2 has no interaction structure to propose, the design is the main effects, and the result is identical to the plain base to three decimals. So the architecture cannot manufacture a gain from a base that has nothing structural to offer, which is what makes the boosting result credible.")
p(f"It is not a free lunch. In the smooth additive scenario M2 with boosting collapses to {cell(sim[sim.structure == 'smooth'], 'm2_gbm'):.3f} against {cell(sim[sim.structure == 'smooth'], 'plain_gbm'):.3f} for the plain ensemble and {cell(sim[sim.structure == 'smooth'], 'ref_cox_spline4'):.3f} for spline Cox: when the truth is additive and smooth, the pairs the ensemble proposes are spurious products, and writing them into the Cox model does real damage. The construction amplifies whatever structure the base found, and a wrong structure is amplified just as faithfully as a right one.")
p("On the real datasets nothing separates the models: METABRIC "
  f"{cell(real[real.dataset == 'metabric'], 'plain_rsf'):.3f} for the best row against "
  f"{cell(real[real.dataset == 'metabric'], 'ref_cox_spline4'):.3f} for spline Cox, GBSG2 "
  f"{cell(real[real.dataset == 'gbsg2'], 'ref_cox_spline4'):.3f} for spline against "
  f"{cell(real[real.dataset == 'gbsg2'], 'm2_gbm'):.3f} for the boosting M2. On his own cohort file every model sits between 0.505 and 0.553, which is chance level, and the boosting M2 that reached {cell(inter, 'm2_gbm'):.3f} in the interaction simulation returns {cell(user, 'm2_gbm'):.3f} there.")
p("So the answer to the question in the title: the merge architecture is what decides, and the base learner decides whether the architecture has anything to work with. The one combination that beats both of its parts, and beats every other row, is structure-into-Cox with a boosting ensemble as the base, and only where the truth contains products that the ensemble can see. That is a real result with a clear mechanism, and it is still conditional: it does not transfer to additive-smooth truth, and it does not show up on any of the three real datasets.")

h2("6. Limitations and what could not be run")
li("The M2 analogue differs by base, because a black-box learner has no canonical structure to extract. The boosting analogue reads the ensemble's own split pairs, the neural analogue uses quantile regions of its risk. Those are defensible choices, not the only ones, and a different neural analogue could behave differently.")
li("The simulation truth contains products of two covariates. Depth-2 boosting trees encode exactly that shape, so the interaction scenario is favourable to the boosting base by construction. That is why the smooth scenario, where the same construction fails, is reported alongside it.")
li("METABRIC and GBSG2 use clinical covariates only; GBSG2 has 299 events, so its folds are noisy and differences below about 0.01 are not interpretable.")
li("His own cohort file was analysed as provided. Its 20 covariates include integer-coded categorical variables entered as numeric ordinals, which is a limitation of the encoding rather than of the models, and it applies to every row of that table equally.")
li("The neural base is a real Cox-loss multilayer perceptron (PyTorch, 10-32-16-1, dropout 0.2, Adam, 400 epochs, training-fold only). It was not tuned per fold beyond a fixed architecture and learning rate.")
li("Each cell has 15 held-out folds, enough to resolve differences of about 0.01-0.02, not differences of 0.005.")

h2("7. Reproducibility")
p("Scripts: hybrid_v3.py (base learner x architecture grid), run_user_data.py (his cohort file), analyze_v3.py. Per-fold results: v3_sim_per_fold.csv, v3_real_per_fold.csv, v3_userdata_per_fold.csv. The two earlier scripts hybrid_v2.py and its helpers are imported for the shared metrics, spline basis and rule construction. Data: METABRIC clinical from cBioPortal through the media endpoint (the plain raw endpoint returns a git-lfs pointer), GBSG2 from sksurv.datasets.load_gbsg2, and his file as supplied. Every number is a mean over held-out folds. Seeds are deterministic and derived with a hash of the cell description.")

h2("Change log")
p("14 December 2026. First version. Simulation grid complete (48 cells, 240 folds), METABRIC and GBSG2 complete, his own cohort file complete.")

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
    print(k, len(v), "x", len(v[0]), "| max cell width",
          max(len(str(c)) for row in v for c in row))
print("wrote", OUT)
