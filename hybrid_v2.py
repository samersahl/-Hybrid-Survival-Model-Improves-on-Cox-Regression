#!/usr/bin/env python3
"""
Tree-proposed interaction terms in a penalised Cox model (hybrid v2).

Pre-declared question: if a survival tree proposes EXPLICIT interaction structure
and that structure enters a penalised Cox model as terms, does it beat a 4-knot
natural-spline Cox model in an interaction-driven simulation, by more than the
fold-to-fold sd, and hold its own elsewhere?

Constructions
  RULE   survival tree -> split rules as binary leaf indicators + pairwise products
         of the covariates that define each rule -> elastic-net Cox
  BASIS  survival tree -> region-by-covariate terms I(region)*X_f + region
         indicators -> elastic-net Cox

All fitting (tree, rules, basis, penalty, standardisation, imputation) happens
inside the training fold. Held-out folds are used only for .predict().
"""
import argparse, os, sys, time as _time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sksurv.util import Surv
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
from sksurv.tree import SurvivalTree
from sksurv.metrics import (concordance_index_censored, concordance_index_ipcw,
                            integrated_brier_score)
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

RSF_TREES = 200
RSF_TREES_A = 100


# ------------------------------------------------------------------ metrics
def surv(event, time):
    return Surv.from_arrays(np.asarray(event, bool), np.asarray(time, float))


def c_harrell(y, risk):
    try:
        return concordance_index_censored(y["event"], y["time"], risk)[0]
    except Exception:
        return np.nan


def c_uno(ytr, yte, risk):
    try:
        tau = np.quantile(ytr["time"], 0.9)
        return concordance_index_ipcw(ytr, yte, risk, tau=tau)[0]
    except Exception:
        return np.nan


def time_grid(ytr, n=20):
    ev = ytr["event"]
    if ev.sum() > 5:
        lo, hi = np.quantile(ytr["time"][ev], [0.1, 0.8])
    else:
        lo, hi = np.quantile(ytr["time"], [0.1, 0.8])
    return np.linspace(lo, hi, n)


def surv_matrix(fns, times):
    return np.row_stack([np.asarray(f(times), float) for f in fns])


def ibs_score(ytr, yte, fns, times):
    try:
        return integrated_brier_score(ytr, yte, surv_matrix(fns, times), times)
    except Exception:
        return np.nan


# ------------------------------------------------------------------ design helpers
def ns_basis(x, knots):
    """Natural cubic spline basis [x, d1, d2, d3] from 4 knots (3 df beyond linear)."""
    t = np.asarray(knots, float); k = len(t); x = np.asarray(x, float)
    def d(j):
        return (np.maximum(x - t[j], 0) ** 3 - np.maximum(x - t[k - 1], 0) ** 3) / (t[k - 1] - t[j])
    return np.column_stack([x] + [d(j) for j in range(k - 1)])


def spline_design(X, knots_list):
    """Spline basis for continuous columns; binary/low-cardinality columns enter linearly
    (a 4-knot spline on a 0/1 column would divide by a zero-width knot interval)."""
    cols = []
    for j in range(X.shape[1]):
        kn = knots_list[j]
        if len(np.unique(X[:, j])) < 6 or len(np.unique(kn)) < 4:
            cols.append(X[:, [j]])
        else:
            cols.append(ns_basis(X[:, j], kn))
    return np.column_stack(cols)


def fit_coxnet_cv(Xtr, ytr, l1_ratio=0.5, inner=5, seed=0):
    """Elastic-net Cox, penalty chosen by inner CV inside the training fold."""
    try:
        base = CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, n_alphas=40,
                                      alpha_min_ratio=0.01, max_iter=200000)
        base.fit(Xtr, ytr)
        alphas = np.asarray(base.alphas_, float)
    except Exception:
        m = CoxPHSurvivalAnalysis(alpha=1.0).fit(Xtr, ytr)
        return m, np.nan, Xtr.shape[1]
    scores = np.zeros(len(alphas))
    for itr, iva in KFold(inner, shuffle=True, random_state=seed).split(Xtr):
        try:
            m = CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, alphas=alphas, max_iter=200000)
            m.fit(Xtr[itr], ytr[itr])
        except Exception:
            continue
        for j, a in enumerate(alphas):
            try:
                r = m.predict(Xtr[iva], alpha=a)
                scores[j] += concordance_index_censored(ytr[iva]["event"], ytr[iva]["time"], r)[0]
            except Exception:
                pass
    if not np.any(scores > 0):
        return CoxPHSurvivalAnalysis(alpha=1.0).fit(Xtr, ytr), np.nan, Xtr.shape[1]
    best = alphas[int(np.argmax(scores))]
    try:
        final = CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, alphas=[best], max_iter=200000,
                                       fit_baseline_model=True)
        final.fit(Xtr, ytr)
    except Exception:
        return CoxPHSurvivalAnalysis(alpha=1.0).fit(Xtr, ytr), np.nan, Xtr.shape[1]
    return final, best, Xtr.shape[1]


def leaf_paths(tree):
    t = tree.tree_; out = []
    def rec(node, conds):
        if t.children_left[node] == -1:
            out.append(list(conds)); return
        f = int(t.feature[node]); th = float(t.threshold[node])
        rec(t.children_left[node], conds + [(f, th, "le")])
        rec(t.children_right[node], conds + [(f, th, "gt")])
    rec(0, [])
    return out


def apply_path(X, path):
    keep = np.ones(X.shape[0], bool)
    for f, th, op in path:
        keep &= (X[:, f] <= th) if op == "le" else (X[:, f] > th)
    return keep


def rule_builder(Xtr, ytr, max_depth=3, seed=0):
    """Return (build_fn, n_leaves, n_pairs). Tree fitted on the training fold only."""
    msl = max(30, int(0.05 * Xtr.shape[0]))
    tree = SurvivalTree(max_depth=max_depth, min_samples_leaf=msl, random_state=seed)
    tree.fit(Xtr, ytr)
    paths = [p for p in leaf_paths(tree) if len(p) > 0]
    pairs = []
    for p in paths:
        feats = sorted({f for f, _, _ in p})
        for a in range(len(feats)):
            for b in range(a + 1, len(feats)):
                if (feats[a], feats[b]) not in pairs:
                    pairs.append((feats[a], feats[b]))
    def build(X):
        cols = [X]
        if paths:
            cols.append(np.column_stack([apply_path(X, p).astype(float) for p in paths]))
        if pairs:
            cols.append(np.column_stack([X[:, a] * X[:, b] for a, b in pairs]))
        return np.column_stack(cols)
    return build, len(paths), len(pairs)


def basis_builder(Xtr, ytr, max_depth=4, seed=0):
    """Return (build_fn, n_leaves, n_terms). Tree fitted on the training fold only."""
    msl = max(25, int(0.04 * Xtr.shape[0]))
    tree = SurvivalTree(max_depth=max_depth, min_samples_leaf=msl, random_state=seed)
    tree.fit(Xtr, ytr)
    paths = [p for p in leaf_paths(tree) if len(p) > 0]
    p = Xtr.shape[1]
    def build(X):
        cols = [X]
        if paths:
            I = np.column_stack([apply_path(X, q).astype(float) for q in paths])
            cols.append(I)
            for j in range(I.shape[1]):
                cols.append(I[:, [j]] * X)
        return np.column_stack(cols)
    return build, len(paths), p + len(paths) + len(paths) * p


# ------------------------------------------------------------------ one fold
def run_fold(Xtr, ytr, Xte, yte, seed=0, models=None):
    models = models or ["cox", "spline", "rsf", "gbm", "hybrid_a", "rule", "basis"]
    if np.isnan(Xtr).any() or np.isnan(Xte).any():
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr = np.where(np.isnan(Xtr), med, Xtr)
        Xte = np.where(np.isnan(Xte), med, Xte)
    res = []
    tg = time_grid(ytr)
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)

    def finish(name, risk, surv_fn=None, extra=None):
        row = dict(model=name, c_harrell=c_harrell(yte, risk), c_uno=c_uno(ytr, yte, risk),
                   ibs=ibs_score(ytr, yte, surv_fn(Xte), tg) if surv_fn is not None else np.nan)
        if extra:
            row.update(extra)
        res.append(row)

    if "cox" in models:
        m = CoxPHSurvivalAnalysis(alpha=0.1).fit(Ztr, ytr)
        finish("cox_linear", m.predict(Zte), lambda X: m.predict_survival_function(sc.transform(X)),
               dict(n_terms=Xtr.shape[1], n_selected=Xtr.shape[1]))

    if "spline" in models:
        knots = [np.quantile(Xtr[:, j], [0.05, 0.35, 0.65, 0.95]) for j in range(Xtr.shape[1])]
        Str = spline_design(Xtr, knots); s2 = StandardScaler().fit(Str)
        m = CoxPHSurvivalAnalysis(alpha=0.1).fit(s2.transform(Str), ytr)
        finish("cox_spline4", m.predict(s2.transform(spline_design(Xte, knots))),
               lambda X: m.predict_survival_function(s2.transform(spline_design(X, knots))),
               dict(n_terms=Str.shape[1], n_selected=Str.shape[1]))

    if "rsf" in models:
        m = RandomSurvivalForest(n_estimators=RSF_TREES, min_samples_leaf=15,
                                 max_features="sqrt", n_jobs=1, random_state=seed).fit(Xtr, ytr)
        finish("rsf", m.predict(Xte), m.predict_survival_function,
               dict(n_terms=np.nan, n_selected=np.nan))

    if "gbm" in models:
        m = GradientBoostingSurvivalAnalysis(n_estimators=100, learning_rate=0.05, max_depth=2,
                                             subsample=0.8, random_state=seed).fit(Xtr, ytr)
        finish("gbm", m.predict(Xte), m.predict_survival_function,
               dict(n_terms=np.nan, n_selected=np.nan))

    if "hybrid_a" in models:
        f = RandomSurvivalForest(n_estimators=RSF_TREES_A, min_samples_leaf=15,
                                 max_features="sqrt", n_jobs=1, random_state=seed).fit(Xtr, ytr)
        str_, ste = f.predict(Xtr), f.predict(Xte)
        grid = np.sort(str_)
        rtr = np.argsort(np.argsort(str_)) / max(len(str_) - 1, 1)
        def aug(X):
            s = f.predict(X)
            return np.column_stack([sc.transform(X), s,
                                    np.interp(s, grid, np.linspace(0, 1, len(grid)))])
        Atr = np.column_stack([Ztr, str_, rtr]); a2 = StandardScaler().fit(Atr)
        m = CoxPHSurvivalAnalysis(alpha=0.1).fit(a2.transform(Atr), ytr)
        finish("hybrid_a_forest_score", m.predict(a2.transform(aug(Xte))),
               lambda X: m.predict_survival_function(a2.transform(aug(X))),
               dict(n_terms=Atr.shape[1], n_selected=Atr.shape[1]))

    if "rule" in models:
        build, nleaf, npair = rule_builder(Xtr, ytr, seed=seed)
        Rtr = build(Xtr); r2 = StandardScaler().fit(Rtr)
        m, alpha, nt = fit_coxnet_cv(r2.transform(Rtr), ytr, seed=seed)
        nz = int(np.sum(np.abs(np.asarray(m.coef_).ravel()) > 1e-8)) if hasattr(m, "coef_") else np.nan
        kw = {"alpha": alpha} if np.isfinite(alpha) else {}
        finish("new_rule_cox", m.predict(r2.transform(build(Xte)), **kw),
               lambda X: m.predict_survival_function(r2.transform(build(X)), **kw),
               dict(n_terms=nt, n_selected=nz, n_leaves=nleaf, n_pairs=npair))

    if "basis" in models:
        build, nleaf, nt = basis_builder(Xtr, ytr, seed=seed)
        Btr = build(Xtr); b2 = StandardScaler().fit(Btr)
        m, alpha, _ = fit_coxnet_cv(b2.transform(Btr), ytr, seed=seed)
        nz = int(np.sum(np.abs(np.asarray(m.coef_).ravel()) > 1e-8)) if hasattr(m, "coef_") else np.nan
        kw = {"alpha": alpha} if np.isfinite(alpha) else {}
        finish("new_basis_cox", m.predict(b2.transform(build(Xte)), **kw),
               lambda X: m.predict_survival_function(b2.transform(build(X)), **kw),
               dict(n_terms=nt, n_selected=nz, n_leaves=nleaf, n_pairs=np.nan))

    return res


# ------------------------------------------------------------------ simulation
def eta_of(X, structure):
    x = X
    if structure == "linear":
        return 1.0 * x[:, 0] + 0.8 * x[:, 1] + 0.6 * x[:, 2] + 0.4 * x[:, 3]
    if structure == "smooth":
        return (1.5 * np.sin(np.pi * x[:, 0]) + 1.2 * (x[:, 1] ** 2 - 1.0)
                + 0.9 * np.cos(np.pi * x[:, 2]) + 0.3 * x[:, 3])
    if structure == "interactions":
        return 1.3 * x[:, 0] * x[:, 1] + 1.3 * x[:, 2] * x[:, 3] + 0.3 * (x[:, 0] + x[:, 2])
    if structure == "mixed":
        return 0.8 * x[:, 0] + 1.1 * np.sin(np.pi * x[:, 1]) + 1.0 * x[:, 2] * x[:, 3]
    raise ValueError(structure)


def cov_matrix(p, rho):
    return np.eye(p) if rho == 0 else rho ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))


def make_sample(n, structure, rho, cens, seed, p=10):
    rng = np.random.default_rng(seed)
    X = rng.multivariate_normal(np.zeros(p), cov_matrix(p, rho), size=n)
    T = rng.exponential(1.0 / np.exp(eta_of(X, structure)))
    prng = np.random.default_rng(seed + 99991)
    Xp = prng.multivariate_normal(np.zeros(p), cov_matrix(p, rho), size=20000)
    Tp = prng.exponential(1.0 / np.exp(eta_of(Xp, structure)))
    lo, hi = 1e-4, 5 * np.quantile(Tp, 0.99)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if np.mean(prng.uniform(0, mid, size=Tp.shape[0]) < Tp) > cens:
            lo = mid   # censoring fraction decreases in the censoring window width
        else:
            hi = mid
    C = rng.uniform(0, 0.5 * (lo + hi), size=n)
    return X, T <= C, np.minimum(T, C)


def run_sim(out_path, repeats=3, folds=5,
            structures=("linear", "smooth", "interactions", "mixed"),
            ns=(600, 1200), censs=(0.3, 0.6), rhos=(0.0, 0.5), models=None):
    done = set()
    if os.path.exists(out_path):
        try:
            prev = pd.read_csv(out_path)
            done = set(zip(prev.structure, prev.n, prev.cens_target, prev.rho, prev.repeat))
        except Exception:
            pass
    header = not os.path.exists(out_path)
    cells = [(s, n, c, r) for s in structures for n in ns for c in censs for r in rhos]
    for (structure, n, cens, rho) in cells:
        for rep in range(repeats):
            if (structure, n, cens, rho, rep) in done:
                continue
            seed = (abs(hash((structure, n, cens, rho, rep))) & 0x7FFFFFFF)
            X, event, tim = make_sample(n, structure, rho, cens, seed)
            rows = []
            for k, (itr, ite) in enumerate(KFold(folds, shuffle=True, random_state=seed + 7).split(X)):
                t0 = _time.perf_counter()
                r_ = run_fold(X[itr], surv(event[itr], tim[itr]), X[ite], surv(event[ite], tim[ite]),
                              seed=seed + k, models=models)
                dt = _time.perf_counter() - t0
                for row in r_:
                    row.update(dict(dataset="sim", structure=structure, n=n, cens_target=cens,
                                    rho=rho, repeat=rep, fold=k, fold_seconds=dt,
                                    n_train=len(itr), n_test=len(ite),
                                    event_rate_test=float(event[ite].mean())))
                    rows.append(row)
            pd.DataFrame(rows).to_csv(out_path, mode="a", header=header, index=False)
            header = False
            print(f"{structure} n={n} cens={cens} rho={rho} rep={rep} "
                  f"({dt:.1f}s/fold, cens_real={1-event.mean():.2f})", flush=True)


# ------------------------------------------------------------------ real data
def load_metabric(path="/downloads/data/metabric_clinical.txt"):
    """METABRIC overall survival. Analysis set = patients with OS recorded
    (n=1980, 1144 deaths), the same cohort size as the earlier study.
    Continuous covariates are median-imputed with the training-fold median;
    missingness indicators carry no outcome information."""
    df = pd.read_csv(path, sep="\t", comment="#", low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    t = pd.to_numeric(df["OS_MONTHS"], errors="coerce")
    e = df["OS_STATUS"].astype(str).str.startswith("1")
    ok = t.notna() & (t > 0)
    df, t, e = df[ok], t[ok], e[ok]
    her2_raw = df["HER2_SNP6"].astype(str).str.upper()
    d = pd.DataFrame({
        "age": pd.to_numeric(df["AGE_AT_DIAGNOSIS"], errors="coerce"),
        "nodes_pos": pd.to_numeric(df["LYMPH_NODES_EXAMINED_POSITIVE"], errors="coerce"),
        "npi": pd.to_numeric(df["NPI"], errors="coerce"),
        "er_pos": df["ER_IHC"].astype(str).str.lower().str.startswith("pos").astype(float),
        "her2_pos": her2_raw.map({"GAIN": 1.0, "NEUTRAL": 0.0, "LOSS": 0.0}),
        "chemo": df["CHEMOTHERAPY"].astype(str).str.upper().eq("YES").astype(float),
        "hormone": df["HORMONE_THERAPY"].astype(str).str.upper().eq("YES").astype(float),
        "radio": df["RADIO_THERAPY"].astype(str).str.upper().eq("YES").astype(float),
    })
    d["nodes_missing"] = d["nodes_pos"].isna().astype(float)
    d["her2_missing"] = d["her2_pos"].isna().astype(float)
    d["time"] = t.to_numpy(float)
    d["event"] = e.to_numpy(int)
    return d


def load_gbsg2():
    from sksurv.datasets import load_gbsg2
    X, y = load_gbsg2()
    X = pd.get_dummies(X, drop_first=True)
    names = y.dtype.names
    tn = "time" if "time" in names else names[0]
    cn = "cens" if "cens" in names else names[1]
    d = X.astype(float)
    d["time"] = np.asarray(y[tn], float)
    d["event"] = np.asarray(y[cn], bool).astype(int)
    return d


def run_real(out_path, repeats=3, folds=5, models=None):
    header = not os.path.exists(out_path)
    sets = {"metabric": load_metabric(), "gbsg2": load_gbsg2()}
    for name, d in sets.items():
        X = d.drop(columns=["time", "event"]).to_numpy(float)
        event = d["event"].to_numpy(bool); tim = d["time"].to_numpy(float)
        done = set()
        if os.path.exists(out_path):
            try:
                prev = pd.read_csv(out_path)
                done = set(zip(prev.dataset, prev.repeat))
            except Exception:
                pass
        print(f"{name}: n={len(d)} events={int(event.sum())} p={X.shape[1]}", flush=True)
        for rep in range(repeats):
            if (name, rep) in done:
                continue
            seed = 1000 + rep
            rows = []
            for k, (itr, ite) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(X)):
                t0 = _time.perf_counter()
                r_ = run_fold(X[itr], surv(event[itr], tim[itr]), X[ite], surv(event[ite], tim[ite]),
                              seed=seed + k, models=models)
                dt = _time.perf_counter() - t0
                for row in r_:
                    row.update(dict(dataset=name, structure="real", n=len(d), cens_target=np.nan,
                                    rho=np.nan, repeat=rep, fold=k, fold_seconds=dt,
                                    n_train=len(itr), n_test=len(ite),
                                    event_rate_test=float(event[ite].mean())))
                    rows.append(row)
                print(f"  {name} rep={rep} fold={k} ({dt:.1f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out_path, mode="a", header=header, index=False)
            header = False


# ------------------------------------------------------------------ timing
def timing():
    X, event, tim = make_sample(600, "interactions", 0.0, 0.3, 12345)
    y = surv(event, tim); idx = np.arange(len(X)); tr, te = idx[:480], idx[480:]
    for name in ["cox", "spline", "rsf", "gbm", "hybrid_a", "rule", "basis"]:
        t0 = _time.perf_counter()
        r = run_fold(X[tr], y[tr], X[te], y[te], seed=1, models=[name])[0]
        print(f"{name:10s} {_time.perf_counter()-t0:6.2f}s  C={r['c_harrell']:.3f} "
              f"Uno={r['c_uno']:.3f} IBS={r['ibs']:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["timing", "sim", "real"])
    ap.add_argument("--out", default="results/out.csv")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--models", default=None)
    ap.add_argument("--structures", default="linear,smooth,interactions,mixed")
    ap.add_argument("--ns", default="600,1200")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    models = a.models.split(",") if a.models else None
    structures = tuple(a.structures.split(","))
    ns = tuple(int(x) for x in a.ns.split(","))
    if a.mode == "timing":
        timing()
    elif a.mode == "sim":
        run_sim(a.out, repeats=a.repeats, folds=a.folds, models=models,
                structures=structures, ns=ns)
    else:
        run_real(a.out, repeats=a.repeats, folds=a.folds, models=models)
