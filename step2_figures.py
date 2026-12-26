#!/usr/bin/env python3
"""Step 2 figures: five separate 300 dpi PNGs, one self-contained panel each."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter

BASE = "/downloads/hybrid_v2"
FIG = f"{BASE}/figures"
os.makedirs(FIG, exist_ok=True)

sim = pd.read_csv(f"{BASE}/results/v3_sim.csv")
extra = pd.read_csv(f"{BASE}/results/v3_extra.csv")
real = pd.read_csv(f"{BASE}/results/v3_real.csv")
user = pd.read_csv(f"{BASE}/results/v3_userdata.csv")
if "structure" not in user.columns:
    user["structure"] = "real"
sim = pd.concat([sim, extra[extra.dataset == "sim"]], ignore_index=True)
real = pd.concat([real, extra[extra.dataset.isin(["metabric", "gbsg2"])]], ignore_index=True)
user = pd.concat([user, extra[extra.dataset == "userdata"]], ignore_index=True)
user["cens_target"] = np.nan
user["rho"] = np.nan
sim = pd.concat([sim, extra[extra.dataset == "sim"]], ignore_index=True)
real = pd.concat([real, extra[extra.dataset.isin(["metabric", "gbsg2"])]], ignore_index=True)
user = pd.concat([user, extra[extra.dataset == "userdata"]], ignore_index=True)

ROWS = [
    ("ref_cox_unpenalised", "Cox linear (unpen.)"),
    ("ref_cox_linear", "Ridge Cox"),
    ("ref_cox_spline4", "Spline Cox (4 knots)"),
    ("plain_coxnet", "Elastic-net Cox"),
    ("plain_rsf", "RSF"),
    ("m2_rsf", "RSF + structure"),
    ("plain_gbm", "Gradient boosting"),
    ("m2_gbm", "GBM + structure"),
]
LABEL = dict(ROWS)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def paired(df, a, b, metric="c_harrell"):
    keys = ["structure", "n", "cens_target", "rho", "repeat", "fold"]
    if "structure" not in df.columns or df.structure.iloc[0] == "real":
        keys = ["dataset", "repeat", "fold"]
    w = df.pivot_table(index=keys, columns="model", values=metric)
    d = (w[a] - w[b]).dropna()
    return d.mean(), d.std(ddof=1)


def fig1():
    scen = [("interactions", "Interaction truth"), ("smooth", "Smooth truth"),
            ("mixed", "Mixed truth"), ("linear", "Linear truth")]
    colors = ["#1f4e79", "#c00000", "#548235", "#7f6000"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    n = len(ROWS)
    width = 0.2
    for si, (st, lab) in enumerate(scen):
        d = sim[sim.structure == st]
        xs, ys, es = [], [], []
        for i, (m, _) in enumerate(ROWS):
            mu, sd = paired(d, m, "ref_cox_spline4")
            xs.append(i + (si - 1.5) * width); ys.append(mu); es.append(sd)
        ax.errorbar(xs, ys, yerr=es, fmt="o", ms=4, capsize=2, lw=1,
                    color=colors[si], label=lab, alpha=0.9)
    ax.axhline(0, color="black", lw=1, ls="--")
    ax.set_xticks(range(n))
    ax.set_xticklabels([lab for _, lab in ROWS], rotation=30, ha="right")
    ax.set_ylabel("Harrell C minus spline Cox (fold mean, sd)")
    ax.set_title("Discrimination relative to spline Cox, four simulation scenarios (n = 1200)")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    ax.set_ylim(top=ax.get_ylim()[1] + 0.06)
    ax.grid(axis="y", color="0.9", lw=0.6)
    fig.savefig(f"{FIG}/figure1_discrimination.png")
    plt.close(fig)


def fig2():
    bases = [("rsf", "Random survival forest"), ("gbm", "Gradient boosting"),
             ("coxnet", "Elastic-net Cox"), ("mlp", "Cox-loss MLP")]
    arch = [("plain", "Plain base", "#808080"), ("m1", "M1: score into Cox", "#2e75b6"),
            ("m2", "M2: structure into Cox", "#c00000")]
    d = sim[sim.structure == "interactions"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    width = 0.26
    for ai, (a, lab, col) in enumerate(arch):
        xs, ys, es = [], [], []
        for i, (b, _) in enumerate(bases):
            s = d[d.model == f"{a}_{b}"].c_harrell.dropna()
            xs.append(i + (ai - 1) * width); ys.append(s.mean()); es.append(s.std(ddof=1))
        ax.errorbar(xs, ys, yerr=es, fmt="o", ms=5, capsize=2, lw=1.1, color=col, label=lab)
    ax.set_xticks(range(len(bases)))
    ax.set_xticklabels([lab for _, lab in bases])
    ax.set_ylabel("Harrell C (mean, sd over 60 folds)")
    ax.set_title("Merge architecture against base learner, interaction scenario")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color="0.9", lw=0.6)
    fig.savefig(f"{FIG}/figure2_architecture.png")
    plt.close(fig)


def fig3():
    scen = [("interactions", "Interaction truth"), ("smooth", "Smooth truth")]
    bases = [("rsf", "RSF"), ("gbm", "Gradient boosting"), ("coxnet", "Elastic-net Cox"),
             ("mlp", "Cox-loss MLP")]
    colors = ["#1f4e79", "#c00000"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    width = 0.22
    for si, (st, lab) in enumerate(scen):
        d = sim[sim.structure == st]
        xs, ys, es = [], [], []
        for i, (b, _) in enumerate(bases):
            mu, sd = paired(d, f"m2_{b}", f"plain_{b}")
            xs.append(i + (si - 0.5) * width); ys.append(mu); es.append(sd)
        ax.errorbar(xs, ys, yerr=es, fmt="o", ms=5, capsize=2, lw=1.1, color=colors[si], label=lab)
    ax.axhline(0, color="black", lw=1, ls="--")
    ax.set_xticks(range(len(bases)))
    ax.set_xticklabels([lab for _, lab in bases])
    ax.set_ylabel("Harrell C: M2 minus plain base")
    ax.set_title("What the structure merge buys and what it costs")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color="0.9", lw=0.6)
    fig.savefig(f"{FIG}/figure3_cost.png")
    plt.close(fig)


def fig4():
    oof = pd.read_csv(f"{BASE}/results/v3_metabric_oof.csv")
    med = oof.risk.median()
    oof["group"] = np.where(oof.risk > med, "High risk (above median)", "Low risk (below median)")
    fig = plt.figure(figsize=(6.6, 4.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[4, 1], hspace=0.05)
    ax = fig.add_subplot(gs[0])
    colors = {"Low risk (below median)": "#2e75b6", "High risk (above median)": "#c00000"}
    at_risk = {}
    for g, d in oof.groupby("group"):
        kmf = KaplanMeierFitter()
        kmf.fit(d.time, d.event, label=g)
        kmf.plot_survival_function(ax=ax, ci_show=True, color=colors[g], lw=1.4)
        at_risk[g] = [(t, int((d.time >= t).sum())) for t in (24, 48, 72, 96)]
    ax.set_xlabel("")
    ax.set_ylabel("Overall survival probability")
    ax.set_title("METABRIC, random survival forest: Kaplan-Meier by median out-of-fold risk")
    ax.set_xlim(0, 120)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(color="0.9", lw=0.6)
    ax.set_xticklabels([])
    axt = fig.add_subplot(gs[1])
    axt.axis("off")
    axt.set_xlim(ax.get_xlim())
    axt.set_ylim(0, 1.0)
    xt = axt.get_xaxis_transform()
    times = [t for t, _ in at_risk["Low risk (below median)"]]
    axt.text(-0.015, 0.98, "Number at risk", fontsize=8, ha="right", va="center",
             transform=axt.transAxes)
    for t in times:
        axt.text(t, 0.98, str(t), fontsize=7, ha="center", va="center", color="0.4",
                 transform=xt)
    for i, g in enumerate(["Low risk (below median)", "High risk (above median)"]):
        y = 0.60 - i * 0.38
        axt.text(-0.015, y, f"{g.split(' (')[0]} (n={int((oof.group == g).sum())})",
                 fontsize=8, color=colors[g], ha="right", va="center",
                 transform=axt.transAxes)
        for t, n in at_risk[g]:
            axt.text(t, y, str(n), fontsize=8, ha="center", va="center", transform=xt)
    fig.savefig(f"{FIG}/figure4_km_metabric.png")
    plt.close(fig)


def fig5():
    scen = [("interactions", "Interaction truth"), ("smooth", "Smooth truth"),
            ("mixed", "Mixed truth"), ("linear", "Linear truth")]
    colors = ["#1f4e79", "#c00000", "#548235", "#7f6000"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    width = 0.2
    for si, (st, lab) in enumerate(scen):
        d = sim[sim.structure == st]
        xs, ys, es = [], [], []
        for i, (m, _) in enumerate(ROWS):
            s = d[d.model == m].ibs.dropna()
            xs.append(i + (si - 1.5) * width); ys.append(s.mean()); es.append(s.std(ddof=1))
        ax.errorbar(xs, ys, yerr=es, fmt="o", ms=4, capsize=2, lw=1, color=colors[si], label=lab)
    ax.set_xticks(range(len(ROWS)))
    ax.set_xticklabels([lab for _, lab in ROWS], rotation=30, ha="right")
    ax.set_ylabel("Integrated Brier score (lower is better)")
    ax.set_title("Integrated Brier score by model, four simulation scenarios")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    ax.set_ylim(top=ax.get_ylim()[1] + 0.013)
    ax.grid(axis="y", color="0.9", lw=0.6)
    fig.savefig(f"{FIG}/figure5_brier.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5()
    for f in sorted(os.listdir(FIG)):
        print(f, os.path.getsize(f"{FIG}/{f}") // 1024, "KB")
