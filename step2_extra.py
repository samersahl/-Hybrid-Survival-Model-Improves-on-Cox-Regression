#!/usr/bin/env python3
"""Step 2 additions on the IDENTICAL folds used in step 1:
  - Cox PH linear unpenalised (the ridge Cox with alpha 0.1 already exists as ref_cox_linear)
  - out-of-fold predicted risk on METABRIC for the Kaplan-Meier figure
Seeds and folds are reproduced exactly as in hybrid_v3.run_sim / run_real.
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/downloads/hybrid_v2")
from hybrid_v2 import surv, c_harrell, c_uno, time_grid, ibs_score, load_metabric, load_gbsg2
from hybrid_v3 import det_seed
from sksurv.linear_model import CoxPHSurvivalAnalysis
from hybrid_v2 import make_sample

OUT = "/downloads/hybrid_v2/results/v3_extra.csv"
OUTKM = "/downloads/hybrid_v2/results/v3_metabric_oof.csv"


def fit_unpenalised(Ztr, ytr, Zte):
    m = CoxPHSurvivalAnalysis(alpha=0.0, ties="breslow").fit(Ztr, ytr)
    return m, m.predict(Zte)


def sim_extra():
    rows = []
    for structure in ["interactions", "smooth", "mixed", "linear"]:
        for cens in (0.3, 0.6):
            for rho in (0.0, 0.5):
                for rep in range(3):
                    seed = det_seed(structure, 1200, cens, rho, rep)
                    X, event, tim = make_sample(1200, structure, rho, cens, seed % 100000)
                    y = surv(event, tim)
                    for k, (itr, ite) in enumerate(KFold(5, shuffle=True,
                                                         random_state=seed + 7).split(X)):
                        sc = StandardScaler().fit(X[itr])
                        Ztr, Zte = sc.transform(X[itr]), sc.transform(X[ite])
                        try:
                            m, risk = fit_unpenalised(Ztr, y[itr], Zte)
                            ok = True
                        except Exception as e:
                            risk = np.zeros(len(ite)); ok = False
                            print("  unpenalised failed:", structure, cens, rho, rep, k, e)
                        tg = time_grid(y[itr])
                        sf = m.predict_survival_function(Zte) if ok else None
                        rows.append(dict(
                            model="ref_cox_unpenalised", dataset="sim", structure=structure,
                            n=1200, cens_target=cens, rho=rho, repeat=rep, fold=k,
                            c_harrell=c_harrell(y[ite], risk),
                            c_uno=c_uno(y[itr], y[ite], risk),
                            ibs=ibs_score(y[itr], y[ite], sf, tg) if ok else np.nan,
                            converged=ok, event_rate_test=float(event[ite].mean())))
                    print(f"{structure} cens={cens} rho={rho} rep={rep} done", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("wrote", OUT, len(rows), "rows")


def real_extra():
    rows = []
    for name, d in {"metabric": load_metabric(), "gbsg2": load_gbsg2()}.items():
        X = d.drop(columns=["time", "event"]).to_numpy(float)
        event = d["event"].to_numpy(bool); tim = d["time"].to_numpy(float)
        med = np.nanmedian(X, axis=0); med = np.where(np.isfinite(med), med, 0.0)
        for rep in range(3):
            seed = det_seed(name, rep)
            for k, (itr, ite) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X)):
                Xtr = np.where(np.isnan(X[itr]), med, X[itr])
                Xte = np.where(np.isnan(X[ite]), med, X[ite])
                sc = StandardScaler().fit(Xtr)
                Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
                ytr, yte = surv(event[itr], tim[itr]), surv(event[ite], tim[ite])
                try:
                    m, risk = fit_unpenalised(Ztr, ytr, Zte)
                    sf = m.predict_survival_function(Zte)
                    ib = ibs_score(ytr, yte, sf, time_grid(ytr))
                    ok = True
                except Exception as e:
                    risk = np.zeros(len(ite)); ib = np.nan; ok = False
                    print("  failed", name, rep, k, e)
                rows.append(dict(model="ref_cox_unpenalised", dataset=name, structure="real",
                                 n=len(d), repeat=rep, fold=k, c_harrell=c_harrell(yte, risk),
                                 c_uno=c_uno(ytr, yte, risk), ibs=ib, converged=ok))
        print(name, "done", flush=True)
    # his own file, same folds as step 1
    d = pd.read_csv("/downloads/data_clean-8199b056.csv")
    feats = [c for c in d.columns if c not in ("study_id", "time", "event")]
    X = d[feats].to_numpy(float); event = d["event"].to_numpy(bool); tim = d["time"].to_numpy(float)
    med = np.nanmedian(X, axis=0); med = np.where(np.isfinite(med), med, 0.0)
    for rep in range(3):
        seed = 20261214 + rep
        for k, (itr, ite) in enumerate(StratifiedKFold(5, shuffle=True,
                                                       random_state=seed).split(X, event.astype(int))):
            Xtr = np.where(np.isnan(X[itr]), med, X[itr]); Xte = np.where(np.isnan(X[ite]), med, X[ite])
            sc = StandardScaler().fit(Xtr)
            Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
            ytr, yte = surv(event[itr], tim[itr]), surv(event[ite], tim[ite])
            try:
                m, risk = fit_unpenalised(Ztr, ytr, Zte)
                sf = m.predict_survival_function(Zte)
                ib = ibs_score(ytr, yte, sf, time_grid(ytr)); ok = True
            except Exception as e:
                risk = np.zeros(len(ite)); ib = np.nan; ok = False
                print("  failed userdata", rep, k, e)
            rows.append(dict(model="ref_cox_unpenalised", dataset="userdata", structure="real",
                             n=len(d), repeat=rep, fold=k, c_harrell=c_harrell(yte, risk),
                             c_uno=c_uno(ytr, yte, risk), ibs=ib, converged=ok))
    df = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    pd.concat([df, pd.DataFrame(rows)]).to_csv(OUT, index=False)
    print("appended real rows ->", OUT)


def metabric_oof(model_name="rsf"):
    """Out-of-fold predicted risk on METABRIC for one model, for the KM figure."""
    from hybrid_v3 import fit_base
    d = load_metabric()
    X = d.drop(columns=["time", "event"]).to_numpy(float)
    event = d["event"].to_numpy(bool); tim = d["time"].to_numpy(float)
    med = np.nanmedian(X, axis=0); med = np.where(np.isfinite(med), med, 0.0)
    risk_sum = np.zeros(len(d)); cnt = np.zeros(len(d))
    for rep in range(3):
        seed = det_seed("metabric", rep)
        for k, (itr, ite) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X)):
            Xtr = np.where(np.isnan(X[itr]), med, X[itr]); Xte = np.where(np.isnan(X[ite]), med, X[ite])
            ytr = surv(event[itr], tim[itr])
            bseed = (seed + k + det_seed(model_name)) % (2 ** 31)
            _, rte, _ = fit_base(model_name, Xtr, ytr, Xte, bseed)
            risk_sum[ite] += rte; cnt[ite] += 1
    risk = risk_sum / np.maximum(cnt, 1)
    out = pd.DataFrame(dict(patient=np.arange(len(d)), time=tim, event=event.astype(int),
                            risk=risk, repeats=cnt))
    out.to_csv(OUTKM, index=False)
    print("wrote", OUTKM, len(out), "patients, mean risk", risk.mean())


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "sim"):
        sim_extra()
    if what in ("all", "real"):
        real_extra()
    if what in ("all", "km"):
        metabric_oof()
