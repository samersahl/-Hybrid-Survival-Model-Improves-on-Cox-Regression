#!/usr/bin/env python3
"""
Step 1 follow-up: hold the merge architecture fixed and vary the base learner.

Architectures, identical for every base:
  M1 score-into-Cox      base risk score + its within-training-fold rank appended to the
                         covariates of a ridge Cox  (= Hybrid A generalised to any base)
  M2 structure-into-Cox  the base proposes explicit terms that enter an elastic-net Cox:
                           tree base     -> leaf rules + pairwise products of rule covariates (RULE)
                           boosting base -> pairwise products of covariates that co-occur in a
                                            split path of the ensemble's own trees
                           linear base   -> no interaction structure to propose, so the design is
                                            the main effects only and M2 collapses to the base
                           neural base   -> region-by-covariate terms I(region) x X_f, regions cut
                                            at quintiles of the base's fitted risk
Everything is fitted inside the training fold; held-out folds are only predicted.

Usage: python3 hybrid_v3.py {timing|sim|real} --out results/v3_sim.csv
"""
import argparse, hashlib, os, time as _time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sksurv.util import Surv
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw, integrated_brier_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from hybrid_v2 import (surv, c_harrell, c_uno, time_grid, ibs_score, spline_design,
                       fit_coxnet_cv, rule_builder, leaf_paths, make_sample)

BASES = ["rsf", "gbm", "coxnet", "mlp"]
BASE_NAME = {"rsf": "Random survival forest", "gbm": "Gradient boosting",
             "coxnet": "Elastic-net Cox (linear)", "mlp": "Cox-loss MLP (neural)"}


def det_seed(*parts):
    """Deterministic across processes (python hash() is salted per run)."""
    h = hashlib.md5("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16)


# ------------------------------------------------------------------ bases
def fit_base(name, Xtr, ytr, Xte, seed):
    """Fit one base on the training fold; return (risk_train, risk_test, extra)."""
    if name == "rsf":
        m = RandomSurvivalForest(n_estimators=200, min_samples_leaf=15, max_features="sqrt",
                                 n_jobs=1, random_state=seed).fit(Xtr, ytr)
        return m.predict(Xtr), m.predict(Xte), {"model": m}
    if name == "gbm":
        m = GradientBoostingSurvivalAnalysis(n_estimators=100, learning_rate=0.05, max_depth=2,
                                             subsample=0.8, random_state=seed).fit(Xtr, ytr)
        return m.predict(Xtr), m.predict(Xte), {"model": m}
    if name == "coxnet":
        m, alpha, _ = fit_coxnet_cv(Xtr, ytr, seed=seed)
        kw = {"alpha": alpha} if np.isfinite(alpha) else {}
        return m.predict(Xtr, **kw), m.predict(Xte, **kw), {"model": m, "alpha": alpha}
    if name == "mlp":
        import torch
        torch.manual_seed(seed); torch.set_num_threads(1)
        Xt = torch.tensor(Xtr, dtype=torch.float32)
        Xe = torch.tensor(Xte, dtype=torch.float32)
        ev = torch.tensor(ytr["event"].astype(np.float32))
        ti = torch.tensor(ytr["time"].astype(np.float32))
        order = torch.argsort(ti)
        Xs, evs = Xt[order], ev[order]
        net = torch.nn.Sequential(
            torch.nn.Linear(Xtr.shape[1], 32), torch.nn.ReLU(), torch.nn.Dropout(0.2),
            torch.nn.Linear(32, 16), torch.nn.ReLU(),
            torch.nn.Linear(16, 1))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(400):
            opt.zero_grad()
            eta = net(Xs).squeeze(-1)
            eta = eta - eta.max()
            exp_eta = torch.exp(eta)
            log_cum = torch.log(torch.cumsum(exp_eta.flip(0), 0).flip(0) + 1e-9)
            loss = -(eta - log_cum)[evs.bool()].mean()
            loss.backward(); opt.step()
        with torch.no_grad():
            rtr = net(Xt).squeeze(-1).numpy()
            rte = net(Xe).squeeze(-1).numpy()
        return rtr, rte, {"model": None, "net": net}
    raise ValueError(name)


def paths_of(t):
    """Leaf paths of a raw sklearn Tree object (children_left/feature/threshold)."""
    out = []
    def rec(node, conds):
        if t.children_left[node] == -1:
            out.append(list(conds)); return
        f = int(t.feature[node]); th = float(t.threshold[node])
        rec(t.children_left[node], conds + [(f, th, "le")])
        rec(t.children_right[node], conds + [(f, th, "gt")])
    rec(0, [])
    return out


def gbm_pairs(model):
    """Covariate pairs that co-occur in a split path of the boosted ensemble."""
    pairs = set()
    for est in np.asarray(model.estimators_).ravel():
        tr = est.tree_ if hasattr(est, "tree_") else est
        for path in paths_of(tr):
            feats = sorted({f for f, _, _ in path})
            for i in range(len(feats)):
                for j in range(i + 1, len(feats)):
                    pairs.add((feats[i], feats[j]))
    return sorted(pairs)


def m2_build(name, Xtr, ytr, Xte, extra, seed):
    """Return (build_fn, design_train, design_test, n_leaves, n_pairs)."""
    p = Xtr.shape[1]
    if name == "rsf":
        build, nleaf, npair = rule_builder(Xtr, ytr, seed=seed)
        return build, build(Xtr), build(Xte), nleaf, npair
    if name == "gbm":
        pairs = gbm_pairs(extra["model"])
        def build(X):
            cols = [X]
            if pairs:
                cols.append(np.column_stack([X[:, a] * X[:, b] for a, b in pairs]))
            return np.column_stack(cols)
        return build, build(Xtr), build(Xte), 0, len(pairs)
    if name == "coxnet":
        return (lambda X: X), Xtr.copy(), Xte.copy(), 0, 0
    if name == "mlp":
        q = np.quantile(extra["risk_train"], [0.2, 0.4, 0.6, 0.8])
        def build(X, risk):
            reg = np.column_stack([(risk <= q[0]).astype(float)] +
                                  [((risk > q[i]) & (risk <= q[i + 1])).astype(float)
                                   for i in range(len(q) - 1)] +
                                  [(risk > q[-1]).astype(float)])
            cols = [X, reg]
            for j in range(reg.shape[1]):
                cols.append(reg[:, [j]] * X)
            return np.column_stack(cols)
        return build, build(Xtr, extra["risk_train"]), build(Xte, extra["risk_test"]), q.size + 1, 0
    raise ValueError(name)


def breslow_fns(ytr, rtr, rte):
    """Survival functions from a risk score and a Breslow baseline, for bases that do not
    expose survival functions of their own (the MLP)."""
    t = ytr["time"]; e = ytr["event"]
    order = np.argsort(t)
    t, e, r = t[order], e[order], np.exp(rtr[order] - rtr.max())
    uniq = np.unique(t[e])
    h0, cum = [], 0.0
    for u in uniq:
        d = np.sum((t == u) & e)
        cum += d / max(np.sum(r[t >= u]), 1e-12)
        h0.append(cum)
    h0 = np.asarray(h0); uniq = np.asarray(uniq)
    etas = np.exp(rte - rtr.max())
    return [lambda tt, eta=eta: np.exp(-np.interp(tt, uniq, h0, left=0.0) * eta) for eta in etas]


# ------------------------------------------------------------------ one fold
def run_fold(Xtr, ytr, Xte, yte, seed=0):
    if np.isnan(Xtr).any() or np.isnan(Xte).any():
        med = np.nanmedian(Xtr, axis=0); med = np.where(np.isfinite(med), med, 0.0)
        Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
    tg = time_grid(ytr)
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    rows = []

    def finish(name, risk, surv_fn, extra=None):
        row = dict(model=name, c_harrell=c_harrell(yte, risk), c_uno=c_uno(ytr, yte, risk),
                   ibs=ibs_score(ytr, yte, surv_fn, tg) if surv_fn is not None else np.nan)
        if extra:
            row.update(extra)
        rows.append(row)

    # reference models
    m = CoxPHSurvivalAnalysis(alpha=0.1).fit(Ztr, ytr)
    finish("ref_cox_linear", m.predict(Zte),
           m.predict_survival_function(sc.transform(Xte)), {"n_terms": Xtr.shape[1]})
    knots = [np.quantile(Xtr[:, j], [0.05, 0.35, 0.65, 0.95]) for j in range(Xtr.shape[1])]
    Str = spline_design(Xtr, knots); s2 = StandardScaler().fit(Str)
    ms = CoxPHSurvivalAnalysis(alpha=0.1).fit(s2.transform(Str), ytr)
    finish("ref_cox_spline4", ms.predict(s2.transform(spline_design(Xte, knots))),
           ms.predict_survival_function(s2.transform(spline_design(Xte, knots))),
           {"n_terms": Str.shape[1]})

    for base in BASES:
        bseed = (seed + det_seed(base)) % (2 ** 31)
        rtr, rte, extra = fit_base(base, Xtr, ytr, Xte, bseed)
        extra["risk_train"], extra["risk_test"] = rtr, rte

        def risk_of(X, base=base, extra=extra):
            if base == "rsf" or base == "gbm":
                return extra["model"].predict(X)
            if base == "coxnet":
                kw = {"alpha": extra["alpha"]} if np.isfinite(extra["alpha"]) else {}
                return extra["model"].predict(X, **kw)
            import torch
            with torch.no_grad():
                return extra["net"](torch.tensor(sc.transform(X), dtype=torch.float32)
                                    ).squeeze(-1).numpy()

        # plain base
        if base in ("rsf", "gbm"):
            finish(f"plain_{base}", rte, extra["model"].predict_survival_function(Xte),
                   {"n_terms": Xtr.shape[1]})
        elif base == "coxnet":
            kwp = {"alpha": extra["alpha"]} if np.isfinite(extra["alpha"]) else {}
            finish(f"plain_{base}", rte,
                   extra["model"].predict_survival_function(Xte, **kwp), {"n_terms": Xtr.shape[1]})
        else:
            finish(f"plain_{base}", rte, breslow_fns(ytr, rtr, rte), {"n_terms": Xtr.shape[1]})

        # M1: score + rank into ridge Cox
        grid = np.sort(rtr)
        rnk_tr = np.argsort(np.argsort(rtr)) / max(len(rtr) - 1, 1)
        def aug(X, grid=grid, risk_of=risk_of):
            s = risk_of(X)
            return np.column_stack([sc.transform(X), s,
                                    np.interp(s, grid, np.linspace(0, 1, len(grid)))])
        Atr = np.column_stack([Ztr, rtr, rnk_tr]); a2 = StandardScaler().fit(Atr)
        m1 = CoxPHSurvivalAnalysis(alpha=0.1).fit(a2.transform(Atr), ytr)
        finish(f"m1_{base}", m1.predict(a2.transform(aug(Xte))),
               m1.predict_survival_function(a2.transform(aug(Xte))),
               {"n_terms": Atr.shape[1]})

        # M2: structure into penalised Cox
        build, Dtr, Dte, nleaf, npair = m2_build(base, Xtr, ytr, Xte, extra, bseed)
        d2 = StandardScaler().fit(Dtr)
        m2, alpha, nt = fit_coxnet_cv(d2.transform(Dtr), ytr, seed=bseed)
        nz = int(np.sum(np.abs(np.asarray(m2.coef_).ravel()) > 1e-8)) if hasattr(m2, "coef_") else np.nan
        kw = {"alpha": alpha} if np.isfinite(alpha) else {}
        if base == "mlp":
            Dte2 = build(Xte, risk_of(Xte))
        else:
            Dte2 = build(Xte)
        finish(f"m2_{base}", m2.predict(d2.transform(Dte2), **kw),
               m2.predict_survival_function(d2.transform(Dte2), **kw),
               {"n_terms": nt, "n_selected": nz, "n_leaves": nleaf, "n_pairs": npair})
    return rows


# ------------------------------------------------------------------ simulation
def run_sim(out_path, repeats=3, folds=5,
            structures=("interactions", "smooth", "mixed", "linear"),
            ns=(1200,), censs=(0.3, 0.6), rhos=(0.0, 0.5)):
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
            seed = det_seed(structure, n, cens, rho, rep)
            X, event, tim = make_sample(n, structure, rho, cens, seed % 100000)
            rows = []
            for k, (itr, ite) in enumerate(KFold(folds, shuffle=True, random_state=seed + 7).split(X)):
                t0 = _time.perf_counter()
                r_ = run_fold(X[itr], surv(event[itr], tim[itr]), X[ite], surv(event[ite], tim[ite]),
                              seed=seed + k)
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
def run_real(out_path, repeats=3, folds=5):
    from hybrid_v2 import load_metabric, load_gbsg2
    header = not os.path.exists(out_path)
    done = set()
    if os.path.exists(out_path):
        try:
            prev = pd.read_csv(out_path)
            done = set(zip(prev.dataset, prev.repeat))
        except Exception:
            pass
    for name, d in {"metabric": load_metabric(), "gbsg2": load_gbsg2()}.items():
        X = d.drop(columns=["time", "event"]).to_numpy(float)
        event = d["event"].to_numpy(bool); tim = d["time"].to_numpy(float)
        print(f"{name}: n={len(d)} events={int(event.sum())} p={X.shape[1]}", flush=True)
        for rep in range(repeats):
            if (name, rep) in done:
                continue
            seed = det_seed(name, rep)
            rows = []
            for k, (itr, ite) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(X)):
                t0 = _time.perf_counter()
                r_ = run_fold(X[itr], surv(event[itr], tim[itr]), X[ite], surv(event[ite], tim[ite]),
                              seed=seed + k)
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


def timing():
    X, event, tim = make_sample(1200, "interactions", 0.0, 0.3, 4242)
    y = surv(event, tim); idx = np.arange(len(X)); tr, te = idx[:960], idx[960:]
    t0 = _time.perf_counter()
    rows = run_fold(X[tr], y[tr], X[te], y[te], seed=7)
    print(f"full suite: {_time.perf_counter()-t0:.1f}s per fold")
    for r in rows:
        print(f"  {r['model']:18s} C={r['c_harrell']:.3f} Uno={r['c_uno']:.3f} "
              f"IBS={r['ibs']:.3f} terms={r.get('n_terms')} kept={r.get('n_selected')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["timing", "sim", "real"])
    ap.add_argument("--out", default="results/v3_sim.csv")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--structures", default="interactions,smooth,mixed,linear")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.mode == "timing":
        timing()
    elif a.mode == "sim":
        run_sim(a.out, repeats=a.repeats, folds=a.folds, structures=tuple(a.structures.split(",")))
    else:
        run_real(a.out, repeats=a.repeats, folds=a.folds)
