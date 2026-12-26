#!/usr/bin/env python3
"""Run the hybrid v3 model set on the user's own cohort file (data_clean.csv).

Features: the 20 usable covariates, study_id / time / event excluded.
Missing values: median imputation with the TRAINING-fold median (same rule as the
simulation and METABRIC runs).
Folds: 3 repeats x 5 folds, stratified on the event indicator, seed 20261214.
Held-out scoring only.
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "/downloads/hybrid_v2")
from hybrid_v2 import surv
from hybrid_v3 import run_fold

PATH = "/downloads/data_clean-8199b056.csv"
OUT = "/downloads/hybrid_v2/results/v3_userdata.csv"
DROP = ["study_id", "time", "event"]
REPEATS, FOLDS, SEED = 3, 5, 20261214


def main():
    d = pd.read_csv(PATH)
    feats = [c for c in d.columns if c not in DROP]
    X = d[feats].to_numpy(float)
    event = d["event"].to_numpy(bool)
    tim = d["time"].to_numpy(float)
    print(f"n={len(d)} events={int(event.sum())} censored={int((~event).sum())} "
          f"features={len(feats)}", flush=True)
    print("features:", ", ".join(feats), flush=True)
    print("missing per feature:", {k: int(v) for k, v in d[feats].isna().sum().items()
                                   if v}, flush=True)
    rows = []
    for rep in range(REPEATS):
        seed = SEED + rep
        skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for k, (itr, ite) in enumerate(skf.split(X, event.astype(int))):
            import time as _t
            t0 = _t.perf_counter()
            r_ = run_fold(X[itr], surv(event[itr], tim[itr]), X[ite],
                          surv(event[ite], tim[ite]), seed=seed + k)
            dt = _t.perf_counter() - t0
            for row in r_:
                row.update(dict(dataset="userdata", repeat=rep, fold=k, fold_seconds=dt,
                                n_train=len(itr), n_test=len(ite),
                                event_rate_test=float(event[ite].mean())))
                rows.append(row)
            print(f"  rep={rep} fold={k} ({dt:.1f}s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    print("\n=== Harrell C / Uno C / IBS, mean (sd) over 15 held-out folds ===")
    for m, g in res.groupby("model", sort=False):
        print(f"{m:18s} {g.c_harrell.mean():.3f} ({g.c_harrell.std(ddof=1):.3f})  "
              f"{g.c_uno.mean():.3f} ({g.c_uno.std(ddof=1):.3f})  "
              f"{g.ibs.mean():.3f} ({g.ibs.std(ddof=1):.3f})  "
              f"terms={g.n_terms.median():.0f} kept={g.n_selected.median() if g.n_selected.notna().any() else float('nan'):.0f}")
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
