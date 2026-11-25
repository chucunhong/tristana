"""Stage 2 and 3 of TRISTANA: sequential barycentric repair and budgeted partial repair.

Notation follows the paper. For each feature X_j (in plan order) we fit pi_j(b | s, c), the
probability of bin b given the cell s and the context c = (R, repaired X_<j). The record's rank
U_j is the randomized PIT in its own cell; the repaired bin is the rounded weighted average of the
cell-wise quantiles at U_j (barycenter), or the quantile of a reference cell (fairadapt-style).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

LGB_PARAMS = dict(n_estimators=100, learning_rate=0.1, num_leaves=15, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1)


# ---------------------------------------------------------------------------------------------
# Binning and ordinal encoding
# ---------------------------------------------------------------------------------------------
@dataclass
class Binner:
    """Ordered bins of one column. Numeric: pooled quantile bins. Ordinal (few numeric values, e.g.
    counts): values in their natural order. Nominal: categories ordered by their smoothed association
    with the label. Ordinal and nominal values are merged into at most k bins by frequency."""
    is_numeric: bool
    k: int
    edges: np.ndarray | None = None
    cat_to_bin: dict = field(default_factory=dict)
    bin_values: list = field(default_factory=list)     # pooled training values per bin
    bin_probs: list = field(default_factory=list)      # pooled frequencies (categorical)
    n_bins: int = 0
    is_int: bool = False
    nominal: bool = True

    def fit(self, x: pd.Series, y: pd.Series) -> "Binner":
        if self.is_numeric:
            v = x.astype(float).to_numpy()
            self.is_int = bool(np.all(np.mod(v, 1) == 0))
            qs = np.unique(np.quantile(v, np.linspace(0, 1, self.k + 1)[1:-1]))
            self.edges = qs
            b = np.searchsorted(self.edges, v, side="right")
            self.n_bins = len(self.edges) + 1
            self.bin_values = [v[b == i] if np.any(b == i) else np.array([np.median(v)])
                               for i in range(self.n_bins)]
        else:
            x = x.astype(str)
            prior, m = y.mean(), 20.0
            g = pd.DataFrame({"x": x, "y": y.to_numpy()}).groupby("x")["y"].agg(["sum", "count"])
            rate = (g["sum"] + m * prior) / (g["count"] + m)
            if self.nominal:
                order = rate.sort_values().index.tolist()
            else:  # ordinal: natural numeric order
                order = sorted(rate.index.tolist(), key=float)
            freq = g["count"].reindex(order).to_numpy(dtype=float)
            if len(order) <= self.k:
                bins = np.arange(len(order))
            else:
                cum = np.cumsum(freq) / freq.sum()
                bins = np.minimum((cum * self.k - 1e-9).astype(int), self.k - 1)
                _, bins = np.unique(bins, return_inverse=True)
            self.cat_to_bin = dict(zip(order, bins.tolist()))
            self.n_bins = int(bins.max()) + 1
            self.bin_values, self.bin_probs = [], []
            for i in range(self.n_bins):
                cats = [c for c in order if self.cat_to_bin[c] == i]
                f = g["count"].reindex(cats).to_numpy(dtype=float)
                self.bin_values.append(np.array(cats, dtype=object))
                self.bin_probs.append(f / f.sum())
            self._default_bin = int(np.median(bins))
        return self

    def transform(self, x: pd.Series) -> np.ndarray:
        if self.is_numeric:
            return np.searchsorted(self.edges, x.astype(float).to_numpy(), side="right")
        return x.astype(str).map(self.cat_to_bin).fillna(self._default_bin).astype(int).to_numpy()

    def sample(self, bins: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = np.empty(len(bins), dtype=object)
        for i in np.unique(bins):
            idx = np.where(bins == i)[0]
            vals = self.bin_values[i]
            if self.is_numeric:
                out[idx] = rng.choice(vals, size=len(idx), replace=True)
            else:
                out[idx] = rng.choice(vals, size=len(idx), replace=True, p=self.bin_probs[i])
        if self.is_numeric:
            out = out.astype(float)
            if self.is_int:
                out = np.round(out)
        return out


class OrdinalEncoder:
    """Encoder for context columns (R): numeric as is, categorical by smoothed label rate.
    A class (not a closure) so that fitted repair maps can be pickled."""

    def __init__(self, train_col: pd.Series, y: pd.Series, is_numeric: bool):
        self.is_numeric = is_numeric
        if not is_numeric:
            self.prior, m = float(y.mean()), 20.0
            g = pd.DataFrame({"x": train_col.astype(str), "y": y.to_numpy()}).groupby("x")["y"].agg(["sum", "count"])
            self.rate = ((g["sum"] + m * self.prior) / (g["count"] + m)).to_dict()

    def __call__(self, s: pd.Series) -> np.ndarray:
        if self.is_numeric:
            return s.astype(float).to_numpy()
        return s.astype(str).map(self.rate).fillna(self.prior).astype(float).to_numpy()


def ordinal_encode(train_col: pd.Series, y: pd.Series, is_numeric: bool) -> OrdinalEncoder:
    return OrdinalEncoder(train_col, y, is_numeric)


# ---------------------------------------------------------------------------------------------
# Repair map
# ---------------------------------------------------------------------------------------------
class RepairMap:
    """Sequential barycentric repair T = (T_1, ..., T_p).

    target: 'barycenter' (TRISTANA) or 'reference' (map every cell to the largest cell, as in
    reference-group repair). context: 'all' (R and all preceding repaired features, as in the
    theory) or 'parents' (R and repaired plan parents only, ablation).
    """

    def __init__(self, ds, order: list[str], parents: dict | None = None, bins: int = 16,
                 n_folds: int = 3, target: str = "barycenter", context: str = "all", seed: int = 0):
        self.ds, self.order, self.parents = ds, list(order), parents or {}
        self.k, self.n_folds, self.target, self.context, self.seed = bins, n_folds, target, context, seed

    # -- helpers -----------------------------------------------------------------------------
    def _cell_index(self, df):
        return df[self.ds.protected].astype(str).agg("|".join, axis=1).map(self.cell_id).to_numpy()

    def _cell_block(self, cidx: np.ndarray) -> np.ndarray:
        """Indicators per protected attribute value and per cell."""
        n, C = len(cidx), len(self.cells)
        cell_oh = np.zeros((n, C))
        cell_oh[np.arange(n), cidx] = 1.0
        return np.hstack([cell_oh @ self.attr_design, cell_oh])

    def _context(self, R_enc: np.ndarray, Xt_bins: dict, j: int) -> np.ndarray:
        col = self.order[j]
        prev = self.order[:j] if self.context == "all" else [c for c in self.parents.get(col, []) if c in Xt_bins]
        cols = [R_enc] + [Xt_bins[c][:, None].astype(float) for c in prev if c in Xt_bins]
        return np.hstack(cols) if cols else np.zeros((R_enc.shape[0], 0))

    def _fit_model(self, Z: np.ndarray, b: np.ndarray, n_bins: int):
        classes = np.unique(b)
        if len(classes) == 1:
            return ("const", int(classes[0]), n_bins)
        m = lgb.LGBMClassifier(objective="multiclass" if len(classes) > 2 else "binary",
                               random_state=self.seed, **LGB_PARAMS)
        m.fit(Z, b)
        return ("lgb", m, n_bins)

    @staticmethod
    def _predict(model, Z: np.ndarray) -> np.ndarray:
        kind, m, n_bins = model
        P = np.zeros((Z.shape[0], n_bins))
        if kind == "const":
            P[:, m] = 1.0
        else:
            P[:, m.classes_] = m.predict_proba(Z)
        P = P + 1e-6
        return P / P.sum(1, keepdims=True)

    def _probs_all_cells(self, model, ctx: np.ndarray) -> np.ndarray:
        """pi_j(. | s, c) for every cell s at every context: shape (n, C, k)."""
        n, C = ctx.shape[0], len(self.cells)
        out = np.empty((n, C, model[2]))
        for s in range(C):
            Z = np.hstack([ctx, self._cell_block(np.full(n, s))])
            out[:, s, :] = self._predict(model, Z)
        return out

    def _repair_bins(self, P_all: np.ndarray, cidx: np.ndarray, b: np.ndarray, t: float,
                     rng: np.random.Generator, nominal: bool = False) -> tuple[np.ndarray, np.ndarray]:
        n, C, k = P_all.shape
        cdf = np.cumsum(P_all, axis=2)
        cdf[:, :, -1] = 1.0
        own_cdf = cdf[np.arange(n), cidx]                       # (n, k)
        own_p = P_all[np.arange(n), cidx, b]
        F_prev = np.where(b > 0, own_cdf[np.arange(n), np.maximum(b - 1, 0)], 0.0)
        U = np.clip(F_prev + rng.random(n) * own_p, 0.0, 1.0 - 1e-12)
        if self.target == "reference":
            Q = (cdf >= U[:, None, None]).argmax(axis=2)
            full = Q[:, self.ref_cell]
        elif nominal:
            # nominal features: monotone coupling to the cell mixture G = sum_s w_s pi(. | s, c). Averaging
            # category indices would create values between categories that have no meaning.
            G = np.einsum("nck,c->nk", cdf, self.weights)
            G[:, -1] = 1.0
            full = (G >= U[:, None]).argmax(axis=1)
        else:
            # ordered features: Wasserstein barycenter, averaged quantile functions (Agueh and Carlier)
            Q = (cdf >= U[:, None, None]).argmax(axis=2)        # (n, C) quantile bins per cell
            full = np.rint(Q @ self.weights).astype(int)
        full = np.clip(full, 0, k - 1)
        rep = np.where(rng.random(n) < t, full, b)
        return rep, full

    # -- fitting -----------------------------------------------------------------------------
    def fit(self, train: pd.DataFrame, t: dict | None = None):
        """Fit the conditional models with repair levels t (default: full repair).
        Returns self; also stores the transported training data (out-of-fold) in self.train_rep."""
        ds, rng = self.ds, np.random.default_rng(self.seed)
        t = t or {c: 1.0 for c in self.order}
        self.t = dict(t)
        y = train[ds.label]
        cells = ds.cells(train)
        counts = cells.value_counts()
        self.cells = counts.index.tolist()
        self.cell_id = {c: i for i, c in enumerate(self.cells)}
        self.weights = (counts / counts.sum()).to_numpy()
        self.ref_cell = 0  # largest cell
        # attribute-value design: cell -> indicators of each attribute value
        vals = [sorted(train[a].astype(str).unique()) for a in ds.protected]
        cols = [(a, v) for a, vs in zip(range(len(vals)), vals) for v in vs]
        self.attr_design = np.array([[1.0 if c.split("|")[a] == v else 0.0 for (a, v) in cols]
                                     for c in self.cells])
        cidx = self._cell_index(train).astype(int)

        self.r_enc = {c: ordinal_encode(train[c], y, ds.is_numeric(c)) for c in ds.resolving}
        R_enc = self._enc_R(train)
        self.binners = {c: Binner(ds.is_numeric(c), self.k, nominal=c not in ds.ordinal).fit(train[c], y)
                        for c in self.order}
        B = {c: self.binners[c].transform(train[c]) for c in self.order}

        self.models, self.delta, self.k_bins = {}, {}, {}
        Xt_bins, full_bins, oof_all = {}, {}, {}
        kf = KFold(self.n_folds, shuffle=True, random_state=self.seed)
        for j, col in enumerate(self.order):
            nb = self.binners[col].n_bins
            self.k_bins[col] = nb
            ctx = self._context(R_enc, Xt_bins, j)
            Zfull = np.hstack([ctx, self._cell_block(cidx)])
            P_all = np.empty((len(train), len(self.cells), nb))
            for tr_i, te_i in kf.split(Zfull):
                m = self._fit_model(Zfull[tr_i], B[col][tr_i], nb)
                P_all[te_i] = self._probs_all_cells(m, ctx[te_i])
            self.models[col] = self._fit_model(Zfull, B[col], nb)
            rep, full = self._repair_bins(P_all, cidx, B[col], self.t.get(col, 1.0), rng,
                                          nominal=self.binners[col].nominal and not self.binners[col].is_numeric)
            Xt_bins[col], full_bins[col], oof_all[col] = rep, full, P_all
            # disparity contribution: 95th percentile over contexts of the largest pairwise TV
            self.delta[col] = float(np.percentile(_max_pairwise_tv(P_all), 95))
        self._train_bins = B
        self._train_full = full_bins
        self.train_rep = self._materialize(train, Xt_bins, rng)
        return self

    def _enc_R(self, df):
        cols = [self.r_enc[c](df[c])[:, None] for c in self.ds.resolving]
        return np.hstack(cols) if cols else np.zeros((len(df), 0))

    def _materialize(self, df, Xt_bins, rng):
        out = df.copy()
        for col in self.order:
            out[col] = self.binners[col].sample(Xt_bins[col], rng)
        return out

    # -- transforming new records ------------------------------------------------------------
    def transform(self, df: pd.DataFrame, seed: int = 0, return_bins: bool = False):
        """Apply T to new real records (deployment)."""
        rng = np.random.default_rng(seed)
        cidx = self._cell_index(df)
        if np.any(pd.isna(cidx)):
            raise ValueError("record with a cell unseen in training")
        cidx = cidx.astype(int)
        R_enc = self._enc_R(df)
        Xt_bins = {}
        for j, col in enumerate(self.order):
            b = self.binners[col].transform(df[col])
            ctx = self._context(R_enc, Xt_bins, j)
            P_all = self._probs_all_cells(self.models[col], ctx)
            rep, _ = self._repair_bins(P_all, cidx, b, self.t.get(col, 1.0), rng,
                                       nominal=self.binners[col].nominal and not self.binners[col].is_numeric)
            Xt_bins[col] = rep
        out = self._materialize(df, Xt_bins, rng)
        return (out, Xt_bins) if return_bins else out

    # -- utility cost c_j ----------------------------------------------------------------------
    def utility_costs(self, train: pd.DataFrame, seed: int = 0) -> dict:
        """c_j = mean |g(R,X) - g(R,X^(j))| for an auxiliary label model g without S (held-out 20%)."""
        ds = self.ds
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(train))
        n_te = max(1, len(train) // 5)
        te, tr = idx[:n_te], idx[n_te:]
        R_enc = self._enc_R(train)
        Xb = np.column_stack([self._train_bins[c] for c in self.order]) if self.order else np.zeros((len(train), 0))
        Z = np.hstack([R_enc, Xb])
        g = lgb.LGBMClassifier(random_state=seed, **LGB_PARAMS).fit(Z[tr], train[ds.label].to_numpy()[tr])
        base = g.predict_proba(Z[te])[:, 1]
        costs = {}
        for j, col in enumerate(self.order):
            Zj = Z[te].copy()
            Zj[:, R_enc.shape[1] + j] = self._train_full[col][te]
            costs[col] = float(np.mean(np.abs(g.predict_proba(Zj)[:, 1] - base)))
        return costs


def _max_pairwise_tv(P_all: np.ndarray) -> np.ndarray:
    n, C, _ = P_all.shape
    best = np.zeros(n)
    for a in range(C):
        for b in range(a + 1, C):
            best = np.maximum(best, 0.5 * np.abs(P_all[:, a] - P_all[:, b]).sum(1))
    return best


def allocate_uniform(delta: dict, eps: float) -> dict:
    """Same repair level for every feature, spending the same budget."""
    tot = sum(delta.values())
    t = max(0.0, 1.0 - eps / tot) if tot > 0 else 0.0
    return {j: t for j in delta}


def allocate_random(delta: dict, eps: float, seed: int = 0) -> dict:
    """Greedy allocation in a random feature order (control for the optimal order)."""
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(list(delta)))
    return allocate_budget(delta, {j: float(len(order) - i) * delta[j] for i, j in enumerate(order)}, eps)


def allocate_budget(delta: dict, cost: dict, eps: float) -> dict:
    """Optimal repair levels for  min sum c_j t_j  s.t.  sum (1 - t_j) delta_j <= eps  (Prop. 4).
    Leave unrepaired the features with the largest c_j / delta_j while the budget allows."""
    t = {j: 1.0 for j in delta}
    remaining = eps
    order = sorted(delta, key=lambda j: -(cost[j] / delta[j]) if delta[j] > 0 else -np.inf)
    for j in order:
        if delta[j] <= 0:
            t[j] = 0.0
            continue
        if remaining <= 0:
            break
        u = min(1.0, remaining / delta[j])
        t[j] = 1.0 - u
        remaining -= u * delta[j]
    return t
