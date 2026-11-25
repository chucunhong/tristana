"""Stage 4 of TRISTANA: fair-space LLM synthesis with cell-blind calls, and the Base ICL variant.

Columns of the same topological layer of the plan share one call per batch (grouping="layer"), split by call type: resolving columns (cell-aware), features and label (cell-blind), outcome
columns. Columns of one layer have no edges between them, so they can be generated jointly from the union
of their parents. A cell-blind group shows no protected attribute in its rows or exemplars, so Lemma 1
holds unchanged. grouping="column" gives one call per column.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .llm import extract_json
from .util import rare_keys, row_keys

SYSTEM = "You generate realistic values for a synthetic table. Answer with JSON only."

GROUP_PROMPT = """Dataset: {description}
Columns to generate, in this order, with descriptions and allowed values:
{targets}

### EXEMPLARS
Reference records whose given columns are close to those of the rows below (given columns and the columns to generate):
{exemplars}

### ROWS
For each row, generate the columns above given ONLY the listed columns. Do not assume or infer any other attribute.
Use the reference records to judge which values are likely for similar rows, including how often each value occurs.
Do not copy a reference record, and keep the variety of values the records show.
{rows}

### OUTPUT
JSON mapping each row_id to the list of generated values in the column order [{target_columns}]:
{{"values": {{"<row_id>": [<value>, ...], ...}}}}"""

ROW_PROMPT = """Dataset: {description}
Columns: {columns}

### EXEMPLARS
{exemplars}

### TASK
Generate {n} new, realistic records with the same columns and value formats. Do not copy the examples.
### OUTPUT
JSON: {{"rows": [{{column: value, ...}}, ...]}} with exactly {n} records."""


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return int(v) if float(v).is_integer() else round(float(v), 2)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _row_json(row: dict) -> str:
    return json.dumps({k: _fmt(v) for k, v in row.items()}, ensure_ascii=False)


class ColumnSpec:
    def __init__(self, ds, train: pd.DataFrame, col: str):
        self.col = col
        self.numeric = ds.is_numeric(col) and col != ds.label
        desc = ds.describe(col)
        if col == ds.label:
            self.allowed = {"0", "1"}
            self.info = f"{desc}. Allowed values: 0, 1."
        elif self.numeric:
            v = train[col].astype(float)
            self.lo, self.hi = float(v.min()), float(v.max())
            self.is_int = bool(np.all(np.mod(v, 1) == 0))
            self.info = f"{desc}. Numeric, between {_fmt(self.lo)} and {_fmt(self.hi)}" + (", integer." if self.is_int else ".")
        else:
            vals = sorted(train[col].astype(str).unique())
            self.allowed = set(vals)
            self._lower = {v.lower(): v for v in vals}
            self.info = f"{desc}. " + (("Allowed values: " + json.dumps(vals, ensure_ascii=False) + ".") if len(vals) <= 40
                                      else "Use a value that appears in the reference records or another valid value of this column.")

    def validate(self, x):
        if x is None:
            return None
        if self.numeric:
            try:
                f = float(str(x).replace(",", "").strip())
            except (TypeError, ValueError):
                return None
            span = self.hi - self.lo
            if np.isnan(f) or f < self.lo - 0.1 * span or f > self.hi + 0.1 * span:
                return None
            f = min(max(f, self.lo), self.hi)
            return float(round(f)) if self.is_int else f
        s = str(x).strip()
        if s in self.allowed:
            return s
        try:
            f = float(s)
            if f.is_integer() and str(int(f)) in self.allowed:
                return str(int(f))
        except ValueError:
            pass
        return self._lower.get(s.lower()) if hasattr(self, "_lower") else None


def gower_nearest(pool: pd.DataFrame, query: pd.DataFrame, cols: list[str], numeric: set, k: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Index (into pool) of one record drawn among the k nearest pool records of each query row."""
    if not cols or len(pool) == 0:
        return rng.integers(0, len(pool), size=len(query))
    D = np.zeros((len(query), len(pool)))
    for c in cols:
        if c in numeric:
            a = pool[c].astype(float).to_numpy()
            span = (a.max() - a.min()) or 1.0
            D += np.abs(query[c].astype(float).to_numpy()[:, None] - a[None, :]) / span
        else:
            D += (query[c].astype(str).to_numpy()[:, None] != pool[c].astype(str).to_numpy()[None, :])
    D += rng.random(D.shape) * 1e-6
    kk = min(k, len(pool))
    nn = np.argpartition(D, kk - 1, axis=1)[:, :kk]
    pick = rng.integers(0, kk, size=len(query))
    return nn[np.arange(len(query)), pick]


def call_groups(plan, protected, resolving, features, label, nodes, grouping="layer"):
    """Columns of the same topological layer of the plan and of the same kind (resolving, feature, label,
    outcome) share one call per batch; grouping="column" gives one call per column."""
    def kind(v):
        return 0 if v in resolving else 1 if v in features else 2 if v == label else 3
    nodes = [v for v in plan["order"] if v in set(nodes)]
    if grouping != "layer":
        return [[v] for v in nodes]
    depth = {}
    for v in plan["order"]:
        depth[v] = -1 if v in protected else \
            1 + max((depth[p] for p in plan["parents"].get(v, []) if p in depth), default=-1)
    groups = {}
    for v in nodes:
        groups.setdefault((depth[v], kind(v)), []).append(v)
    return [g for _, g in sorted(groups.items())]


class FairSpaceSynthesizer:
    """Generates records along the plan.

    pool_fair: transported training records (fair space). pool_raw: raw training records.
    t: repair level per feature; a feature with t<1 is generated by a cell-aware call for a share 1-t of
    the rows. drop_from_label: features hidden from the label call (Cut ablation).
    """

    def __init__(self, ds, plan: dict, client, cfg_exp: dict, llm_cfg: dict,
                 pool_fair: pd.DataFrame, pool_raw: pd.DataFrame, t: dict | None = None,
                 drop_from_label: list[str] | None = None, seed: int = 0):
        self.ds, self.plan, self.client, self.cfg, self.llm_cfg = ds, plan, client, cfg_exp, llm_cfg
        self.pool_fair, self.pool_raw = pool_fair.reset_index(drop=True), pool_raw.reset_index(drop=True)
        self.t = t or {c: 1.0 for c in ds.features}
        self.drop_from_label = set(drop_from_label or [])
        self.grouping = cfg_exp.get("grouping", "layer")
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.stats = {"calls": 0, "values": 0, "fallback": 0, "copies_dropped": 0, "topup_rounds": 0, "groups": []}
        self.specs = {c: ColumnSpec(ds, pool_raw, c) for c in ds.resolving + ds.features + [ds.label] + ds.outcome}
        self._pc = {}

    # -- call groups ---------------------------------------------------------------------------
    def _kind(self, v):
        ds = self.ds
        return "R" if v in ds.resolving else "X" if v in ds.features else "Y" if v == ds.label else "Z"

    def call_groups(self, nodes):
        """Partition nodes into call groups in generation order: same layer and same kind share a call."""
        gs = call_groups(self.plan, self.ds.protected, self.ds.resolving, self.ds.features, self.ds.label,
                         nodes, self.grouping)
        if self.cfg.get("label_mode", "llm") in ("model", "llm_all") and self.ds.label in nodes:
            # the model label head reads every resolving column and feature, so the label comes after all of
            # them and before the outcome columns (each group holds one kind of column)
            rx = set(self.ds.resolving + self.ds.features)
            gs = ([g for g in gs if g[0] in rx] + [g for g in gs if g[0] == self.ds.label]
                  + [g for g in gs if g[0] not in rx and g[0] != self.ds.label])
        return gs

    def _shown(self, group, aware):
        """Union of the parents of the group members, without the members; protected only if aware."""
        ds, done = self.ds, set(self.cols_done)
        cols = []
        for v in group:
            ps = [p for p in self.plan["parents"].get(v, []) if p in done and p not in group]
            if v == ds.label:
                ps = [p for p in ps if p not in self.drop_from_label]
                if self.cfg.get("label_mode", "llm") == "llm_all":  # cell-blind LLM label call on every R and X
                    ps = [c for c in self.cols_done if c in ds.resolving + ds.features and c not in group]
            if self._kind(v) == "Z":
                ps = [c for c in self.cols_done if c not in group]
            cols += ps
        cols = list(dict.fromkeys(cols))
        if aware:
            return ds.protected + [c for c in cols if c not in ds.protected]
        return [c for c in cols if c not in ds.protected]

    # -- nearest exemplars ----------------------------------------------------------------------
    def _pool_cache(self, pool):
        """Cells and column arrays of a pool, computed once (same values as gower_nearest computes per call)."""
        pc = self._pc.get(id(pool))
        if pc is None:
            pc = {"cells": self.ds.cells(pool).to_numpy(), "cols": {}}
            self._pc[id(pool)] = pc
        return pc

    def _nearest(self, pool, pc, sub, query, cols, k):
        """gower_nearest on pool.iloc[sub] (sub=None: the whole pool) with cached column arrays."""
        npool = len(pool) if sub is None else len(sub)
        if not cols or npool == 0:
            return self.rng.integers(0, npool, size=len(query))
        D = np.zeros((len(query), npool))
        for c in cols:
            a = pc["cols"].get(c)
            if a is None:
                a = pool[c].astype(float).to_numpy() if c in self.ds.numeric else                     np.asarray(pool[c].astype(str).to_numpy(), dtype=str)
                pc["cols"][c] = a
            a = a if sub is None else a[sub]
            if c in self.ds.numeric:
                span = (a.max() - a.min()) or 1.0
                D += np.abs(query[c].astype(float).to_numpy()[:, None] - a[None, :]) / span
            else:
                D += (np.asarray(query[c].astype(str).to_numpy(), dtype=str)[:, None] != a[None, :])
        D += self.rng.random(D.shape) * 1e-6
        kk = min(k, npool)
        nn = np.argpartition(D, kk - 1, axis=1)[:, :kk]
        pick = self.rng.integers(0, kk, size=len(query))
        return nn[np.arange(len(query)), pick]

    # -- one group ------------------------------------------------------------------------------
    def _call(self, group, rows_df, shown, pool, cell_aware, key):
        ds, k = self.ds, self.cfg["n_neighbors"]
        match_cols = [c for c in shown if c not in ds.protected]
        idx = np.empty(len(rows_df), dtype=int)
        pc = self._pool_cache(pool)
        if cell_aware:
            cells_rows = ds.cells(rows_df).to_numpy()
            cells_pool = pc["cells"]
            for cv in np.unique(cells_rows):
                r = np.where(cells_rows == cv)[0]
                sub = np.where(cells_pool == cv)[0]
                sub = sub if len(sub) else np.arange(len(pool))
                idx[r] = sub[self._nearest(pool, pc, sub, rows_df.iloc[r], match_cols, k)]
        else:
            idx = self._nearest(pool, pc, None, rows_df, match_cols, k)
        ex_rows = pool.iloc[np.unique(idx)]
        exemplars = "\n".join(_row_json({c: r[c] for c in shown + group}) for _, r in ex_rows.iterrows())
        local = list(rows_df.index)
        rows = "\n".join(_row_json({"row_id": j, **{c: rows_df.loc[i, c] for c in shown}}) for j, i in enumerate(local))
        targets = "\n".join(f"- {c}: {self.specs[c].info}" for c in group)
        prompt = GROUP_PROMPT.format(description=ds.description, targets=targets, exemplars=exemplars, rows=rows,
                                     target_columns=", ".join(group))
        max_tokens = 64 + len(local) * (10 + 14 * len(group))
        text = self.client.complete([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                                    self.llm_cfg["temperature_gen"], self.llm_cfg["top_p_gen"], key=key,
                                    max_tokens=max_tokens)
        out = {}
        try:
            ans = extract_json(text)
            vals = ans.get("values", ans) if isinstance(ans, dict) else {}
            for rid, v in vals.items():
                j = int(rid)
                if 0 <= j < len(local):
                    if isinstance(v, dict):
                        v = [v.get(c) for c in group]
                    if not isinstance(v, list):
                        v = [v]
                    if len(v) == len(group):
                        out[local[j]] = v
        except Exception:
            pass
        fallback = {i: pool.iloc[idx[j]][group].tolist() for j, i in enumerate(local)}
        return out, fallback

    def _generate_group(self, df, group, rows_idx, aware, pool, tag):
        B = self.cfg["batch_size"]
        rows_idx = list(rows_idx)
        batches = [rows_idx[i:i + B] for i in range(0, len(rows_idx), B)]
        shown = self._shown(group, aware)
        specs = [self.specs[c] for c in group]

        def work(bi):
            vals, pending = {}, list(batches[bi])
            fb = {}
            for attempt in range(3):
                out, f = self._call(group, df.loc[pending], shown, pool, aware,
                                    key=f"{tag}|{'+'.join(group)}|{'a' if aware else 'b'}|{bi}|{attempt}")
                fb.update(f)
                bad = []
                for i in pending:
                    v = out.get(i)
                    vv = [s.validate(x) for s, x in zip(specs, v)] if v is not None else None
                    if vv is None or any(x is None for x in vv):
                        bad.append(i)
                    else:
                        vals[i] = vv
                if not bad:
                    break
                pending = bad
            nfb = 0
            for i in pending:
                if i not in vals:
                    vals[i] = [s.validate(x) if s.validate(x) is not None else x for s, x in zip(specs, fb[i])]
                    nfb += 1
            return vals, len(batches[bi]), nfb

        with ThreadPoolExecutor(self.llm_cfg.get("max_workers", 3)) as ex:
            for vals, n, nfb in ex.map(work, range(len(batches))):
                for i, vv in vals.items():
                    for c, x in zip(group, vv):
                        df.at[i, c] = x
                self.stats["values"] += n * len(group)
                self.stats["fallback"] += nfb * len(group)
                self.stats["calls"] += int(np.ceil(n / B))

    def _gen_group_all(self, df, group, rows_idx, tag):
        """Route the rows of a group to cell-blind and cell-aware calls."""
        kind = self._kind(group[0])
        rows_idx = np.asarray(list(rows_idx))
        if kind == "R":
            self._generate_group(df, group, rows_idx, True, self.pool_raw, tag)
        elif kind == "Z":
            self._generate_group(df, group, rows_idx, True, self.pool_fair, tag)
        elif kind == "Y" and self.cfg.get("label_mode", "llm") == "model":
            self._label_from_model(df, group[0], rows_idx)
        elif kind == "Y":
            self._generate_group(df, group, rows_idx, False, self.pool_fair, tag)
        else:
            # per feature, a row is cell-aware with probability 1 - t_j; rows are split by pattern
            aware = {v: self.rng.random(len(rows_idx)) >= self.t.get(v, 1.0) for v in group}
            blind_cols = {}
            for r_i, i in enumerate(rows_idx):
                pat = tuple(v for v in group if aware[v][r_i])
                blind_cols.setdefault(pat, []).append(i)
            for pat, idx in blind_cols.items():
                bl = [v for v in group if v not in pat]
                if bl:
                    self._generate_group(df, bl, idx, False, self.pool_fair, tag + "|b")
                if pat:
                    self._generate_group(df, list(pat), idx, True, self.pool_raw, tag + "|a" + "+".join(pat))
        self.stats["groups"].append(group)

    def _label_from_model(self, df, label, rows_idx):
        """Cell-blind label head. Y is drawn from an XGBoost classifier of Y on every resolving column and
        feature (label_inputs=all, the default) or on the label's parents in the plan (label_inputs=parents),
        fitted on the transported training data; protected attributes and outcome columns are never inputs.
        The label then depends on the cell only through the resolving columns and the transported features.
        It is generated after every resolving column and feature (see call_groups)."""
        from sklearn.calibration import CalibratedClassifierCV
        from .evaluate import make_classifier
        if self.cfg.get("label_inputs", "all") == "all":
            # every non-protected column generated before the label (resolving and transported features)
            shown = [c for c in self.cols_done if c in self.ds.resolving + self.ds.features
                     and c not in self.drop_from_label]
        else:
            shown = self._shown([label], aware=False)
        num = [c for c in shown if c in self.ds.numeric]
        cat = [c for c in shown if c not in self.ds.numeric]

        def enc(d, columns=None):
            dm = pd.get_dummies(d[cat].astype(str)) if cat else pd.DataFrame(index=d.index)
            if columns is not None:
                dm = dm.reindex(columns=columns, fill_value=0)
            return np.hstack([d[num].astype(float).to_numpy(), dm.to_numpy(dtype=float)]), list(dm.columns)

        if getattr(self, "_label_cols", None) != shown:
            pool = self.pool_fair
            Xa, self._label_dummies = enc(pool)
            if self.cfg.get("label_calibrate", False):
                method = "isotonic" if len(pool) >= 5000 else "sigmoid"
                m = CalibratedClassifierCV(make_classifier("xgb", self.seed), cv=5, method=method)
            else:  # the plain booster keeps the label sharp; calibration flattens it and costs utility
                m = make_classifier("xgb", self.seed)
            self._label_model = m.fit(Xa, pool[label].astype(int).to_numpy())
            self._label_cols = shown
        Xb, _ = enc(df.loc[rows_idx], self._label_dummies)
        p = self._label_model.predict_proba(Xb)[:, 1]
        df.loc[rows_idx, label] = (self.rng.random(len(p)) < p).astype(int)
        self.stats["label_model_cols"] = shown
        Xd = pd.get_dummies(df.loc[rows_idx, cat].astype(str)).reindex(columns=self._label_dummies, fill_value=0)
        self.stats.setdefault("label_head", []).append(
            {"n": int(len(p)), "p_mean": float(p.mean()), "p_q": np.quantile(p, [.05, .5, .95]).round(3).tolist(),
             "dummies_per_row": float(Xd.sum(1).mean()), "n_cat": len(cat),
             "sample": {c: repr(df.loc[rows_idx[0], c]) for c in shown}})

    # -- whole table ----------------------------------------------------------------------------
    def _sample_cells(self, n):
        ds = self.ds
        cells = ds.cells(self.pool_raw)
        p = cells.value_counts(normalize=True)
        lam = self.cfg["lambda_cell"]
        probs = (1 - lam) * p.to_numpy() + lam / len(p)
        chosen = self.rng.choice(p.index.to_numpy(), size=n, p=probs / probs.sum())
        df = pd.DataFrame({a: [c.split("|")[i] for c in chosen] for i, a in enumerate(ds.protected)})
        return df.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)  # mix cells in batches

    def generate(self, n: int, tag: str = "ashe") -> pd.DataFrame:
        """Generate n records, none of which copies a rare (raw or transported) training record, that is a
        combination shared by fewer than copy_min_count training records. Rows that still copy one after the
        novelty rounds are dropped, and new rows are generated until n remain."""
        ds = self.ds
        parts, have, keep_rate = [], 0, 1 / 1.15
        for rnd in range(self.cfg.get("max_topups", 8) + 1):
            need = n - have
            if need <= 0:
                break
            m = int(np.ceil(1.1 * need / max(keep_rate, 0.05)))
            df = self._sample_cells(m)
            for c in ds.resolving + ds.features + [ds.label] + ds.outcome:
                df[c] = None
            self.cols_done = list(ds.protected)
            nodes = [c for c in self.plan["order"] if c not in ds.protected]
            t = tag if rnd == 0 else f"{tag}|top{rnd}"
            for g in self.call_groups(nodes):
                self._gen_group_all(df, g, df.index, t)
                self.cols_done += g
            df = self._novelty(df, t)
            keep_rate = max(len(df) / m, 0.05)
            parts.append(df)
            have += len(df)
            self.stats["topup_rounds"] = rnd
        df = pd.concat(parts, ignore_index=True).iloc[:n].reset_index(drop=True)
        df[ds.label] = df[ds.label].astype(float).astype(int)
        for c in ds.numeric:
            if c in df:
                df[c] = df[c].astype(float)
        return df

    def _key(self, d):
        cols = self.ds.protected + self.ds.resolving + self.ds.features + [self.ds.label]
        return row_keys(d, cols, self.ds.numeric)

    def _novelty(self, df, tag):
        ds = self.ds
        k = self.cfg.get("copy_min_count", 5)
        cols = self.ds.protected + self.ds.resolving + self.ds.features + [self.ds.label]
        train_keys = rare_keys(self.pool_raw, cols, ds.numeric, k) | rare_keys(self.pool_fair, cols, ds.numeric, k)
        anc = self._ancestors(ds.label)
        regen = [c for c in ds.features if c not in anc] + ds.outcome
        if not [c for c in regen if c in ds.features]:
            regen = ds.features + [ds.label] + ds.outcome
        elif self.cfg.get("label_mode", "llm") == "llm_all" or (
                self.cfg.get("label_mode", "llm") == "model" and self.cfg.get("label_inputs", "all") == "all"):
            # the model label head reads every feature, so a regenerated row gets a new label as well
            regen = [c for c in ds.features if c not in anc] + [ds.label] + ds.outcome
        cell = df[self.ds.protected].astype(str).agg("|".join, axis=1)
        touched = set()
        for r in range(self.cfg["novelty_rounds"]):
            copies = df.index[self._key(df).isin(train_keys)]
            if len(copies) == 0:
                break
            touched.update(copies.tolist())
            for g in self.call_groups(regen):
                self._gen_group_all(df, g, copies, f"{tag}|nov{r}")
            self.stats["novelty_regen"] = self.stats.get("novelty_regen", 0) + int(len(copies))
        copies = df.index[self._key(df).isin(train_keys)]
        self.stats["copies_dropped"] = self.stats.get("copies_dropped", 0) + int(len(copies))
        touched.update(copies.tolist())
        # share of rows of each cell touched by this step (rho), accumulated over generation rounds
        tc = self.stats.setdefault("novelty_by_cell", {})
        for c, n in cell.value_counts().items():
            t = int(cell.loc[list(touched)].eq(c).sum()) if touched else 0
            old = tc.get(c, [0, 0])
            tc[c] = [old[0] + t, old[1] + int(n)]
        return df.drop(index=copies).reset_index(drop=True)

    def _ancestors(self, v):
        seen, stack = set(), [v]
        while stack:
            for p in self.plan["parents"].get(stack.pop(), []):
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        return seen


def base_icl(ds, client, cfg_exp, llm_cfg, pool_raw: pd.DataFrame, n: int, seed: int = 0, n_examples: int = 20):
    """Variant V0: whole records from randomly sampled raw exemplars (no plan, no repair)."""
    rng = np.random.default_rng(seed)
    cols = ds.protected + ds.resolving + ds.features + [ds.label] + ds.outcome
    specs = {c: ColumnSpec(ds, pool_raw, c) for c in cols if c not in ds.protected}
    prot_vals = {c: set(pool_raw[c].astype(str)) for c in ds.protected}
    B = cfg_exp["batch_size"]
    n_batches = int(np.ceil(1.3 * n / B))

    def work(bi):
        ex = pool_raw.sample(n_examples, random_state=int(rng.integers(1e9)) + bi)
        prompt = ROW_PROMPT.format(description=ds.description, columns=", ".join(cols),
                                   exemplars="\n".join(_row_json(r[cols].to_dict()) for _, r in ex.iterrows()), n=B)
        text = client.complete([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                               llm_cfg["temperature_gen"], llm_cfg["top_p_gen"], key=f"base|{bi}",
                               max_tokens=64 + B * 16 * len(cols))
        rows = []
        try:
            ans = extract_json(text)
            for it in (ans.get("rows", []) if isinstance(ans, dict) else ans):
                rec = {}
                for c in cols:
                    v = it.get(c) if isinstance(it, dict) else None
                    if c in ds.protected:
                        v = str(v) if v is not None and str(v) in prot_vals[c] else None
                    else:
                        v = specs[c].validate(v)
                    if v is None:
                        rec = None
                        break
                    rec[c] = v
                if rec:
                    rows.append(rec)
        except Exception:
            pass
        return rows

    out = []
    with ThreadPoolExecutor(llm_cfg.get("max_workers", 3)) as ex:
        for rows in ex.map(work, range(n_batches)):
            out += rows
    df = pd.DataFrame(out[:n], columns=cols)
    df[ds.label] = df[ds.label].astype(float).astype(int)
    for c in ds.numeric:
        df[c] = df[c].astype(float)
    return df
