#!/usr/bin/env python3
"""Full model comparison on the real MAASTRO / Oberije 2015 cohort.

Parsing: semicolon separated, decimal comma with a few decimal points, -9 = missing.
Folds: 5 repeats x 5 folds stratified on the event indicator, seed 20261214.
Everything is fitted inside the training fold; held-out folds are only predicted.
"""
import os, sys, time as _time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/downloads/hybrid_v2")
from hybrid_v2 import surv, c_harrell, c_uno, time_grid, ibs_score
from hybrid_v3 import run_fold
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

PATH = "/downloads/Stage3_anonymized-a9eaa59e.csv"
OUT = "/downloads/hybrid_v2/results/real_cohort_per_fold.csv"
DROP = ["study_id", "survmonth", "survyear", "deadstat"]
REPEATS, FOLDS, SEED = 5, 5, 20261214


def load():
    raw = pd.read_csv(PATH, sep=";", dtype=str, keep_default_na=False)

    def num(s):
        s = s.astype(str).str.strip().str.replace(",", ".", regex=False)
        s = s.replace({"": np.nan, "NA": np.nan, "nan": np.nan, "-9": np.nan, "-9.0": np.nan})
        return pd.to_numeric(s, errors="coerce")

    d = pd.DataFrame({c: num(raw[c]) for c in raw.columns})
    assert len(d) == 548, len(d)
    assert d.survmonth.notna().sum() == 548
    assert int(d.deadstat.sum()) == 456
    assert d.gtv1.notna().sum() == 531
    assert d.tumorload_total.notna().sum() == 507
    return d


def verify(d):
    from sksurv.metrics import concordance_index_censored
    print("VERIFICATION")
    print(" age", round(d.age.min(), 2), round(d.age.max(), 2), "median", round(d.age.median(), 2))
    print(" gtv1 median", round(d.gtv1.median(), 2), "skew", round(d.gtv1.skew(), 2),
          "| tumorload median", round(d.tumorload_total.median(), 2))
    print(" survmonth", round(d.survmonth.min(), 2), round(d.survmonth.max(), 2),
          "median", round(d.survmonth.median(), 2))
    print(" corr(gtv1, tumorload)", round(d.gtv1.corr(d.tumorload_total), 3))
    ok = d.survmonth.notna() & d.deadstat.notna()
    for c in ["tumorload_total", "gtv1", "who3g", "countpet_all6g", "nstage", "eqd2"]:
        m = ok & d[c].notna()
        cidx = concordance_index_censored(d[m].deadstat.astype(bool).values,
                                          d[m].survmonth.values, d[m][c].values)[0]
        print(f" univariate C {c:18s} {cidx:.3f}")
    # published covariate set, in-sample
    cols = ["age", "gender", "who3g", "ott", "eqd2", "nstage", "gtv1"]
    m = ok & d[cols].notna().all(axis=1)
    Z = StandardScaler().fit_transform(d.loc[m, cols].to_numpy(float))
    y = Surv.from_arrays(d.loc[m, "deadstat"].astype(bool).values, d.loc[m, "survmonth"].values)
    mod = CoxPHSurvivalAnalysis(alpha=0.0).fit(Z, y)
    risk = mod.predict(Z)
    print(f" published covariate set, in-sample C {concordance_index_censored(y['event'], y['time'], risk)[0]:.3f}"
          f"  (n={int(m.sum())})")


def fit_unpenalised(Ztr, ytr, Zte):
    m = CoxPHSurvivalAnalysis(alpha=0.0).fit(Ztr, ytr)
    return m, m.predict(Zte)


def main():
    d = load()
    verify(d)
    feats = [c for c in d.columns if c not in DROP]
    print(f"\nfeatures ({len(feats)}): {', '.join(feats)}")
    X = d[feats].to_numpy(float)
    event = d.deadstat.to_numpy(bool); tim = d.survmonth.to_numpy(float)
    print("missing per feature:", {k: int(v) for k, v in d[feats].isna().sum().items() if v})
    rows = []
    for rep in range(REPEATS):
        seed = SEED + rep
        skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for k, (itr, ite) in enumerate(skf.split(X, event.astype(int))):
            t0 = _time.perf_counter()
            ytr, yte = surv(event[itr], tim[itr]), surv(event[ite], tim[ite])
            r_ = run_fold(X[itr], ytr, X[ite], yte, seed=seed + k)
            # add unpenalised Cox on the same fold
            med = np.nanmedian(X[itr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
            Xtr = np.where(np.isnan(X[itr]), med, X[itr]); Xte = np.where(np.isnan(X[ite]), med, X[ite])
            sc = StandardScaler().fit(Xtr)
            try:
                mu, risk = fit_unpenalised(sc.transform(Xtr), ytr, sc.transform(Xte))
                sf = mu.predict_survival_function(sc.transform(Xte))
                r_.append(dict(model="ref_cox_unpenalised", c_harrell=c_harrell(yte, risk),
                               c_uno=c_uno(ytr, yte, risk),
                               ibs=ibs_score(ytr, yte, sf, time_grid(ytr)), n_terms=len(feats)))
            except Exception as e:
                print("  unpenalised failed:", e)
            dt = _time.perf_counter() - t0
            for row in r_:
                row.update(dict(dataset="maastro", repeat=rep, fold=k, fold_seconds=dt,
                                n_train=len(itr), n_test=len(ite),
                                event_rate_test=float(event[ite].mean())))
                rows.append(row)
            print(f"  rep={rep} fold={k} ({dt:.1f}s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    print(f"\nwrote {OUT} ({len(res)} rows)\n")
    print(f"{'model':22s} {'Harrell C':>16s} {'Uno C':>16s} {'IBS':>16s}")
    for m, g in res.groupby("model", sort=False):
        print(f"{m:22s} {g.c_harrell.mean():.3f} ({g.c_harrell.std(ddof=1):.3f}) "
              f"{g.c_uno.mean():.3f} ({g.c_uno.std(ddof=1):.3f}) "
              f"{g.ibs.mean():.3f} ({g.ibs.std(ddof=1):.3f})")


if __name__ == "__main__":
    main()
