#!/usr/bin/env python3
"""Figures for the real-cohort comparison: KM by median out-of-fold risk and IBS by model."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/downloads/hybrid_v2")
from hybrid_v2 import surv
from hybrid_v3 import fit_base, det_seed
from real_cohort import load, DROP, REPEATS, FOLDS, SEED

BASE = "/downloads/hybrid_v2"
FIG = f"{BASE}/figures_real"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight"})


def oof_risk(base="gbm"):
    d = load()
    feats = [c for c in d.columns if c not in DROP]
    X = d[feats].to_numpy(float)
    event = d.deadstat.to_numpy(bool); tim = d.survmonth.to_numpy(float)
    risk = np.zeros(len(d)); cnt = np.zeros(len(d))
    for rep in range(REPEATS):
        seed = SEED + rep
        skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for k, (itr, ite) in enumerate(skf.split(X, event.astype(int))):
            med = np.nanmedian(X[itr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
            Xtr = np.where(np.isnan(X[itr]), med, X[itr]); Xte = np.where(np.isnan(X[ite]), med, X[ite])
            bseed = ((seed + k) + det_seed(base)) % (2 ** 31)
            _, rte, _ = fit_base(base, Xtr, surv(event[itr], tim[itr]), Xte, bseed)
            risk[ite] += rte; cnt[ite] += 1
    return pd.DataFrame(dict(time=tim, event=event.astype(int), risk=risk / np.maximum(cnt, 1)))


def fig_km():
    oof = oof_risk("gbm")
    oof.to_csv(f"{BASE}/results/real_cohort_oof.csv", index=False)
    med = oof.risk.median()
    oof["group"] = np.where(oof.risk > med, "High risk", "Low risk")
    fig = plt.figure(figsize=(6.6, 4.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[4, 1], hspace=0.05)
    ax = fig.add_subplot(gs[0])
    colors = {"Low risk": "#2e75b6", "High risk": "#c00000"}
    at_risk = {}
    for g in ["Low risk", "High risk"]:
        d = oof[oof.group == g]
        kmf = KaplanMeierFitter().fit(d.time, d.event, label=f"{g} (n={len(d)})")
        kmf.plot_survival_function(ax=ax, ci_show=True, color=colors[g], lw=1.4)
        at_risk[g] = [(t, int((d.time >= t).sum())) for t in (6, 12, 24, 36, 48, 60)]
    ax.set_xlabel("")
    ax.set_ylabel("Overall survival probability")
    ax.set_title("MAASTRO cohort: Kaplan-Meier by median out-of-fold risk (gradient boosting)")
    ax.set_xlim(0, 120)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(color="0.9", lw=0.6)
    ax.set_xticklabels([])
    axt = fig.add_subplot(gs[1])
    axt.axis("off"); axt.set_xlim(ax.get_xlim()); axt.set_ylim(0, 1.0)
    xt = axt.get_xaxis_transform()
    times = [t for t, _ in at_risk["Low risk"]]
    axt.text(-0.015, 0.98, "Number at risk", fontsize=8, ha="right", va="center",
             transform=axt.transAxes)
    for t in times:
        axt.text(t, 0.98, str(t), fontsize=7, ha="center", va="center", color="0.4", transform=xt)
    for i, g in enumerate(["Low risk", "High risk"]):
        y = 0.58 - i * 0.40
        axt.text(-0.015, y, f"{g} (n={int((oof.group == g).sum())})", fontsize=8,
                 color=colors[g], ha="right", va="center", transform=axt.transAxes)
        for t, n in at_risk[g]:
            axt.text(t, y, str(n), fontsize=8, ha="center", va="center", transform=xt)
    fig.savefig(f"{FIG}/figure_km_real.png")
    plt.close(fig)


def fig_ibs():
    r = pd.read_csv(f"{BASE}/results/real_cohort_per_fold.csv")
    order = ["ref_cox_spline4", "ref_cox_linear", "plain_coxnet", "plain_rsf", "plain_gbm",
             "plain_mlp", "m1_coxnet", "m1_rsf", "m1_gbm", "m1_mlp",
             "m2_coxnet", "m2_rsf", "m2_gbm", "m2_mlp"]
    label = {"ref_cox_spline4": "Spline Cox", "ref_cox_linear": "Ridge Cox",
             "plain_coxnet": "EN-Cox", "plain_rsf": "RSF", "plain_gbm": "GBM",
             "plain_mlp": "MLP", "m1_coxnet": "EN-Cox M1", "m1_rsf": "RSF M1",
             "m1_gbm": "GBM M1", "m1_mlp": "MLP M1", "m2_coxnet": "EN-Cox M2",
             "m2_rsf": "RSF M2", "m2_gbm": "GBM M2", "m2_mlp": "MLP M2"}
    order = [m for m in order if m in set(r.model)]
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    xs, ys, es = [], [], []
    for i, m in enumerate(order):
        s = r[r.model == m].ibs.dropna()
        xs.append(i); ys.append(s.mean()); es.append(s.std(ddof=1))
    cols = ["#c00000" if m.startswith("m2") else "#2e75b6" if m.startswith("m1") else "#808080"
            for m in order]
    for i in range(len(xs)):
        ax.errorbar(xs[i], ys[i], yerr=es[i], fmt="o", ms=5, capsize=2, lw=1.1, color=cols[i])
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([label[m] for m in order], rotation=35, ha="right")
    ax.set_ylabel("Integrated Brier score (lower is better)")
    ax.set_title("MAASTRO cohort: integrated Brier score by model")
    ax.grid(axis="y", color="0.9", lw=0.6)
    fig.savefig(f"{FIG}/figure_ibs_real.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_km(); fig_ibs()
    for f in sorted(os.listdir(FIG)):
        print(f, os.path.getsize(f"{FIG}/{f}") // 1024, "KB")
