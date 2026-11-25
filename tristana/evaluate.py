"""TSTR utility, group and individual fairness, and data quality."""
from __future__ import annotations

import warnings
from itertools import combinations

warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------------------------
def encode_pair(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], numeric: set):
    num = [c for c in cols if c in numeric]
    cat = [c for c in cols if c not in numeric]
    a = pd.get_dummies(train[cat].astype(str)) if cat else pd.DataFrame(index=train.index)
    b = pd.get_dummies(test[cat].astype(str)) if cat else pd.DataFrame(index=test.index)
    a, b = a.align(b, join="outer", axis=1, fill_value=0)
    Xa = np.hstack([train[num].astype(float).to_numpy(), a.to_numpy(dtype=float)])
    Xb = np.hstack([test[num].astype(float).to_numpy(), b.to_numpy(dtype=float)])
    return Xa, Xb


def make_classifier(name: str, seed: int):
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.9,
                             eval_metric="logloss", random_state=seed, n_jobs=1)  # one thread: identical results
                                                                                   # whatever OMP_NUM_THREADS is
    # the four traditional classifiers use the settings of the evaluation of SENNA
    if name == "dt":
        return DecisionTreeClassifier(random_state=seed)
    if name == "nb":
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB()
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5)
    if name == "mlp":
        return MLPClassifier(max_iter=300, random_state=seed)
    raise ValueError(name)


def tstr_predict(syn: pd.DataFrame, test_feats: pd.DataFrame, cols, numeric, label, clf_name, seed):
    """Train on synthetic, predict real (or transported real) test features."""
    Xa, Xb = encode_pair(syn, test_feats, cols, numeric)
    y = syn[label].astype(int).to_numpy()
    if len(np.unique(y)) < 2:  # degenerate generator: constant prediction
        p = np.full(len(Xb), float(y[0]))
        return p, (p >= 0.5).astype(int), True
    if clf_name in ("knn", "mlp"):
        sc = StandardScaler().fit(Xa)
        Xa, Xb = sc.transform(Xa), sc.transform(Xb)
    m = make_classifier(clf_name, seed).fit(Xa, y)
    p = m.predict_proba(Xb)[:, 1]
    return p, (p >= 0.5).astype(int), False


# ---------------------------------------------------------------------------------------------
# Fairness
# ---------------------------------------------------------------------------------------------
def _groups(test, attrs, min_size):
    key = test[list(attrs)].astype(str).agg("|".join, axis=1)
    vc = key.value_counts()
    return key, [g for g in vc.index if vc[g] >= min_size]


def _abroca(y, p, m1, m2):
    grid = np.linspace(0, 1, 1001)
    out = []
    for m in (m1, m2):
        if len(np.unique(y[m])) < 2:
            return np.nan
        fpr, tpr, _ = roc_curve(y[m], p[m])
        out.append(np.interp(grid, fpr, tpr))
    return float(np.trapezoid(np.abs(out[0] - out[1]), grid))


_STRATA_CACHE = {}


def r_strata(test: pd.DataFrame, y: np.ndarray, resolving: list[str], numeric: set) -> pd.Series:
    key = (len(test), int(pd.util.hash_pandas_object(test[resolving], index=False).sum()), tuple(resolving))
    if key in _STRATA_CACHE:
        return _STRATA_CACHE[key]
    if len(resolving) == 1:
        c = resolving[0]
        if c in numeric:
            r = pd.qcut(test[c].astype(float).rank(method="first"), 5, labels=False).astype(str)
        else:
            r = test[c].astype(str)
    else:
        import lightgbm as lgb
        from sklearn.model_selection import cross_val_predict
        X = pd.get_dummies(test[resolving].astype({c: str for c in resolving if c not in numeric}), dtype=float)
        m = lgb.LGBMClassifier(n_estimators=100, num_leaves=15, verbose=-1, random_state=0)
        score = cross_val_predict(m, X.to_numpy(), y, cv=5, method="predict_proba")[:, 1]
        r = pd.Series(pd.qcut(pd.Series(score).rank(method="first"), 5, labels=False).astype(str).to_numpy(),
                      index=test.index)
    _STRATA_CACHE[key] = r
    return r


def _roc_on_grid(y, p, m, grid):
    if len(np.unique(y[m])) < 2:
        return None
    fpr, tpr, _ = roc_curve(y[m], p[m])
    return np.interp(grid, fpr, tpr)


def _gap(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(max(v) - min(v)) if len(v) > 1 else np.nan


def group_metrics(y, yhat, p, key, gs):
    """Largest gap between the groups gs of one attribute set, for each group-fairness metric.
    SP positive rate, EO true positive rate, PE false positive rate, EOd max(EO, PE), PP precision,
    TE ratio FN/FP (groups without false positives are skipped), ABROCA largest area between ROC curves."""
    stats = []
    grid = np.linspace(0, 1, 1001)
    rocs = []
    for g in gs:
        m = (key == g).to_numpy()
        pos, neg, pred1 = m & (y == 1), m & (y == 0), m & (yhat == 1)
        fn = int((pos & (yhat == 0)).sum())
        fp = int((neg & (yhat == 1)).sum())
        stats.append((yhat[m].mean(),
                      yhat[pos].mean() if pos.any() else np.nan,
                      yhat[neg].mean() if neg.any() else np.nan,
                      y[pred1].mean() if pred1.any() else np.nan,
                      fn / fp if fp > 0 else np.nan))
        rocs.append(_roc_on_grid(y, p, m, grid))
    if len(stats) < 2:
        return {k: np.nan for k in ("SP", "EO", "PE", "EOd", "PP", "TE", "ABROCA")}
    sp, tpr, fpr, prec, te = (list(c) for c in zip(*stats))
    eo, pe = _gap(tpr), _gap(fpr)
    abr = [float(np.trapezoid(np.abs(a - b), grid)) for a, b in combinations([r for r in rocs if r is not None], 2)]
    return {"SP": _gap(sp), "EO": eo, "PE": pe,
            "EOd": float(np.nanmax([eo, pe])) if not (np.isnan(eo) and np.isnan(pe)) else np.nan,
            "PP": _gap(prec), "TE": _gap(te), "ABROCA": float(max(abr)) if abr else np.nan}


def _csp_r(test, y, yhat, protected, resolving, numeric, min_size):
    """Conditional SP given R: size-weighted largest gap between cells within each stratum of R."""
    rkey = r_strata(test, y, resolving, numeric)
    num, den = 0.0, 0
    cell = test[protected].astype(str).agg("|".join, axis=1)
    for rv, idx in rkey.groupby(rkey).groups.items():
        sub = cell.loc[idx]
        vc = sub.value_counts()
        ok = vc[vc >= min_size].index
        if len(ok) < 2:
            continue
        rates = [yhat[sub.index[sub == g]].mean() for g in ok]
        num += len(idx) * (max(rates) - min(rates))
        den += len(idx)
    return float(num / den) if den else np.nan


def fairness(test: pd.DataFrame, y: np.ndarray, yhat: np.ndarray, p: np.ndarray, protected: list[str],
             resolving: list[str], numeric: set, min_size: int = 10, null_only: bool = False) -> dict:
    """Group and individual fairness of predictions. null_only: only SP over all cells and CSP_R, the two
    quantities of the permutation null floor (same values, much faster)."""
    res = {}
    for r in range(1, len(protected) + 1):
        for attrs in combinations(protected, r):
            if null_only and r < len(protected):
                continue
            key, gs = _groups(test, attrs, min_size)
            name = "x".join(attrs)
            if null_only:
                rates = [yhat[(key == g).to_numpy()].mean() for g in gs]
                res[f"SP[{name}]"] = float(max(rates) - min(rates)) if len(rates) > 1 else np.nan
                continue
            gm = group_metrics(y, yhat, p, key, gs)
            res[f"SP[{name}]"] = gm["SP"]
            for k in ("EO", "PE", "EOd", "PP", "TE", "ABROCA"):
                res[f"{k}[{name}]"] = gm[k]
    if null_only:
        if resolving:
            res["CSP_R"] = _csp_r(test, y, yhat, protected, resolving, numeric, min_size)
        return res
    # error-rate and ranking metrics over all cells
    key, gs = _groups(test, protected, min_size)
    masks = [(key == g).to_numpy() for g in gs]
    eod, pp, abr = [], [], []
    prec = []
    for m in masks:
        pos, neg = m & (y == 1), m & (y == 0)
        tpr = yhat[pos].mean() if pos.any() else np.nan
        fpr = yhat[neg].mean() if neg.any() else np.nan
        pr = y[m & (yhat == 1)].mean() if (m & (yhat == 1)).any() else np.nan
        prec.append((tpr, fpr, pr))
    for i, j in combinations(range(len(masks)), 2):
        (t1, f1, p1), (t2, f2, p2) = prec[i], prec[j]
        eod.append(abs(t1 - t2) + abs(f1 - f2))
        pp.append(abs(p1 - p2))
        abr.append(_abroca(y, p, masks[i], masks[j]))
    res["EOD"] = float(np.nanmax(eod)) if eod else np.nan
    res["PP"] = float(np.nanmax(pp)) if pp else np.nan
    res["ABROCA"] = float(np.nanmax(abr)) if abr and not np.all(np.isnan(abr)) else np.nan
    # differential fairness over all cells (Dirichlet smoothing alpha = 1)
    eps = 0.0
    rates = [((yhat[m] == 1).sum() + 1) / (m.sum() + 2) for m in masks]
    for a, b in combinations(rates, 2):
        eps = max(eps, abs(np.log(a) - np.log(b)), abs(np.log(1 - a) - np.log(1 - b)))
    res["eps-DF"] = float(eps)
    # conditional SP given R: strata of R (one column: its values, numeric in quintiles; several columns:
    # quintiles of a cross-fitted score P(Y | R), a balancing score of R, so that strata are not too small)
    if resolving:
        res["CSP_R"] = _csp_r(test, y, yhat, protected, resolving, numeric, min_size)
    # individual fairness: Theil index with benefit b = yhat - y + 1
    b = yhat - y + 1.0
    mu = b.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        ti = np.where(b > 0, (b / mu) * np.log(b / mu), 0.0)
    res["TI"] = float(ti.mean())
    return res


def evaluate_predictions(test, y, p, yhat, protected, resolving, numeric, min_size):
    out = {"F1": float(f1_score(y, yhat)) if yhat.any() else 0.0,
           "AUC": float(roc_auc_score(y, p)) if len(np.unique(p)) > 1 else 0.5,
           "Acc": float(np.mean(yhat == y)),
           "BA": float(balanced_accuracy_score(y, yhat))}
    out.update(fairness(test, y, yhat, p, protected, resolving, numeric, min_size))
    return out


# ---------------------------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------------------------
def data_quality(real: pd.DataFrame, syn: pd.DataFrame, cols: list[str], numeric: set, k: int = 5,
                 max_real: int = 5000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    r = real.iloc[rng.permutation(len(real))[:max_real]]
    Xr, Xs = encode_pair(r, syn, cols, numeric)
    lo, hi = Xr.min(0), Xr.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    Xr, Xs = (Xr - lo) / span, (Xs - lo) / span
    nn_r = NearestNeighbors(n_neighbors=k + 1).fit(Xr)
    radii = nn_r.kneighbors(Xr)[0][:, -1]
    inside = 0
    for i in range(0, len(Xs), 256):  # exact pairwise distances in chunks
        D = euclidean_distances(Xs[i:i + 256], Xr)
        inside += int((D < radii[None, :]).sum())
    density = float(inside / (k * len(Xs)))
    nn_s = NearestNeighbors(n_neighbors=1).fit(Xs)
    d_real_to_syn = nn_s.kneighbors(Xr)[0][:, 0]
    coverage = float(np.mean(d_real_to_syn < radii))
    dcr = float(np.mean(NearestNeighbors(n_neighbors=1).fit(Xr).kneighbors(Xs)[0][:, 0]))
    return {"Density": density, "Coverage": coverage, "DCR": dcr}


def copy_rate(train: pd.DataFrame, syn: pd.DataFrame, cols: list[str], numeric: set, k: int = 1) -> float:
    """Share of synthetic rows equal to a training combination that occurs fewer than k times
    (k = 1 counts every exact copy)."""
    from .util import rare_keys, row_keys
    keys = set(row_keys(train, cols, numeric)) if k <= 1 else rare_keys(train, cols, numeric, k)
    return float(row_keys(syn, cols, numeric).isin(keys).mean())
