#!/usr/bin/env python3
"""Summarise hybrid v3 (base learner x merge architecture) results."""
import json, sys
import numpy as np
import pandas as pd

BASE = "/downloads/hybrid_v2"
BASES = ["rsf", "gbm", "coxnet", "mlp"]
BNAME = {"rsf": "Random survival forest", "gbm": "Gradient boosting",
         "coxnet": "Elastic-net Cox", "mlp": "Cox-loss MLP"}
ARCH = ["plain", "m1", "m2"]
ANAME = {"plain": "Plain base", "m1": "M1 score into Cox", "m2": "M2 structure into Cox"}


def load():
    sim = pd.read_csv(f"{BASE}/results/v3_sim.csv")
    try:
        real = pd.read_csv(f"{BASE}/results/v3_real.csv")
    except Exception:
        real = None
    return sim, real


def cell(df, model, metric):
    s = df[df.model == model][metric].dropna()
    return f"{s.mean():.3f} ({s.std(ddof=1):.3f})" if len(s) > 1 else "-"


def arch_table(df, metric="c_harrell"):
    head = ["Base learner", "Plain base", "M1 score into Cox", "M2 structure into Cox"]
    rows = []
    for b in BASES:
        rows.append([BNAME[b]] + [cell(df, f"{a}_{b}", metric) for a in ARCH])
    for ref, nm in [("ref_cox_linear", "reference: Cox linear"),
                    ("ref_cox_spline4", "reference: Cox spline 4 knots")]:
        rows.append([nm, cell(df, ref, metric), "-", "-"])
    return head, rows


def show(head, rows, title):
    print(f"--- {title} ---")
    w = [max(len(str(head[i])), max(len(str(r[i])) for r in rows)) for i in range(len(head))]
    print("  ".join(str(head[i]).ljust(w[i]) for i in range(len(head))))
    for r in rows:
        print("  ".join(str(r[i]).ljust(w[i]) for i in range(len(head))))


def main():
    sim, real = load()
    print("rows", len(sim), "| cells",
          sim.groupby(["structure", "n", "cens_target", "rho", "repeat"]).ngroups)
    for st in ["interactions", "smooth", "mixed", "linear"]:
        d = sim[sim.structure == st]
        if not len(d):
            continue
        show(*arch_table(d, "c_harrell"), f"{st}: Harrell C (sd)")
        if st == "interactions":
            show(*arch_table(d, "c_uno"), f"{st}: Uno C (sd)")
            show(*arch_table(d, "ibs"), f"{st}: integrated Brier (sd)")
        # by rho for the interaction scenario
        if st == "interactions":
            for rho in sorted(d.rho.unique()):
                dd = d[d.rho == rho]
                show(*arch_table(dd, "c_harrell"), f"{st} rho={rho}: Harrell C")
    if real is not None and len(real):
        for ds in real.dataset.unique():
            d = real[real.dataset == ds]
            show(*arch_table(d, "c_harrell"), f"{ds}: Harrell C")
    # paired comparisons: does any merged model beat both of its parts?
    print("\n--- merged vs its two parts (interaction scenario, Harrell C) ---")
    d = sim[sim.structure == "interactions"]
    w = d.pivot_table(index=["n", "cens_target", "rho", "repeat", "fold"], columns="model",
                      values="c_harrell")
    for b in BASES:
        for a in ["m1", "m2"]:
            m = f"{a}_{b}"
            dd = (w[m] - w[f"plain_{b}"]).dropna()
            ds = (w[m] - w["ref_cox_spline4"]).dropna()
            print(f"{m:12s} minus plain base {dd.mean():+.3f} (sd {dd.std(ddof=1):.3f}, "
                  f"{int((dd>0).sum())}/{len(dd)} folds) | minus spline {ds.mean():+.3f} "
                  f"(sd {ds.std(ddof=1):.3f})")


if __name__ == "__main__":
    main()
