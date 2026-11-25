"""Stage 1 of TRISTANA: LLM role/edge proposals tested on data.

The resolving columns are selected by the LLM by majority vote (propose_resolving). The edges proposed by the
LLM are tested on held-out data: per-record loss rise of a predictor of the target when the parent is shuffled,
one-sided paired t-test, Holm-Bonferroni correction over all proposed edges.
The plan respects the layer order  protected -> resolving -> features -> label -> outcomes.
Within a layer, edges are added in order of decreasing held-out gain and an edge that would close
a cycle is discarded.
"""
from __future__ import annotations

import json

import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from .llm import extract_json
from .repair import Binner, LGB_PARAMS, ordinal_encode

ROLE_PROMPT = """You are helping to set up a fairness analysis of a tabular dataset.
Task: {description}
Protected attributes: {protected}. Label: {label}.
Columns with example values:
{columns}

A resolving column is a column through which the protected attributes may legitimately influence
the label, because the outcome may justifiably depend on it (for example a qualification that is
relevant to the decision). Which of the remaining columns are resolving columns?
Answer with JSON only: {{"resolving": [column names], "reasons": {{column: one sentence}}}}"""

EDGE_PROMPT = """You are building a generation plan for a tabular dataset.
Task: {description}
Target column: "{target}": {target_desc} (example values: {target_values}).
Candidate columns that may be generated before it:
{candidates}

Which candidate columns plausibly have a direct influence on "{target}"? Only list direct
influences, not columns that are merely correlated through other columns.
Answer with JSON only: {{"parents": [column names], "reasons": {{column: one sentence}}}}"""


def _describe(df: pd.DataFrame, cols: list[str], n: int = 5, ds=None) -> str:
    lines = []
    for c in cols:
        vals = df[c].dropna().astype(str).unique()[:n]
        desc = ds.describe(c) if ds is not None and ds.describe(c) != c else ""
        lines.append(f"- {c}: " + (f"{desc}. " if desc else "") + f"Examples: {', '.join(vals)}")
    return "\n".join(lines)


def propose_resolving(ds, train: pd.DataFrame, client, K: int = 5, temperature: float = 0.7) -> dict:
    """Select the resolving columns with the LLM: K independent proposals, and a column is resolving when more
    than half of them name it (Eq. resolving of the paper). The LLM sees the task, the protected attributes, the
    label and every other column with a description and example values from the training records.
    Called once per dataset by scripts/propose_roles.py; the result is shared by every method and the evaluation."""
    cols = ds.resolving + ds.features
    prompt = ROLE_PROMPT.format(description=ds.description, protected=", ".join(ds.protected),
                                label=ds.label, columns=_describe(train, cols, ds=ds))
    votes, reasons = {c: 0 for c in cols}, {}
    for k in range(K):
        try:
            ans = extract_json(client.complete([{"role": "user", "content": prompt}], temperature, key=f"role{k}"))
        except Exception:
            continue
        for c in ans.get("resolving", []):
            if c in votes:
                votes[c] += 1
                reasons.setdefault(c, ans.get("reasons", {}).get(c, ""))
    cands = [c for c, v in votes.items() if v >= (K // 2 + 1)]
    return {"votes": votes, "candidates": cands, "reasons": reasons}


def _layer(ds, c):
    if c in ds.protected:
        return 0
    if c in ds.resolving:
        return 1
    if c in ds.features:
        return 2
    if c == ds.label:
        return 3
    return 4


def _encode_matrix(ds, train, cols, y):
    mats = []
    for c in cols:
        enc = ordinal_encode(train[c], y, ds.is_numeric(c) if c not in ds.protected else False)
        mats.append(enc(train[c])[:, None])
    return np.hstack(mats) if mats else np.zeros((len(train), 0))


def _target_bins(ds, train, v, y):
    if v == ds.label:
        return train[v].to_numpy()
    return Binner(ds.is_numeric(v), 16).fit(train[v], y).transform(train[v])


def _gain_test(ds, train, v, parents, n_perm, seed):
    """Held-out log-loss gain of each parent of v, with a permutation p-value."""
    rng = np.random.default_rng(seed)
    y = train[ds.label]
    tgt = _target_bins(ds, train, v, y)
    X = _encode_matrix(ds, train, parents, y)
    idx = rng.permutation(len(train))
    n_te = len(train) // 3
    te, tr = idx[:n_te], idx[n_te:]
    classes = np.unique(tgt[tr])
    if len(classes) < 2:
        return {u: (0.0, 1.0) for u in parents}
    m = lgb.LGBMClassifier(random_state=seed, **LGB_PARAMS).fit(X[tr], tgt[tr])

    def losses(Xte):
        P = np.full((len(te), tgt.max() + 1), 1e-9)
        P[:, m.classes_] = np.clip(m.predict_proba(Xte), 1e-9, 1)
        P = P / P.sum(1, keepdims=True)
        return -np.log(P[np.arange(len(te)), tgt[te]])

    base = losses(X[te])
    out = {}
    for i, u in enumerate(parents):
        diff = np.zeros(len(te))
        for _ in range(n_perm):
            Xp = X[te].copy()
            Xp[:, i] = rng.permutation(Xp[:, i])
            diff += (losses(Xp) - base) / n_perm
        gain = float(diff.mean())
        # one-sided paired test of the per-record loss increase when u is permuted
        p = float(ttest_1samp(diff, 0.0, alternative="greater").pvalue) if diff.std() > 0 else 1.0
        out[u] = (gain, p)
    return out


def induce_plan(ds, train: pd.DataFrame, client, cfg_exp: dict, temperature: float = 0.0, seed: int = 0):
    """Returns dict(parents=..., order=..., log=...)."""
    cols = ds.protected + ds.resolving + ds.features + [ds.label] + ds.outcome
    proposals, log = {}, {}
    for v in cols:
        if v in ds.protected:
            proposals[v] = []
            continue
        cands = [c for c in cols if c != v and _layer(ds, c) <= _layer(ds, v) and _layer(ds, c) < 4
                 and not (_layer(ds, v) == 1 and _layer(ds, c) == 2)]
        if not cands:
            proposals[v] = []
            continue
        prompt = EDGE_PROMPT.format(description=ds.description, target=v, target_desc=ds.describe(v),
                                    target_values=", ".join(train[v].astype(str).unique()[:5]),
                                    candidates=_describe(train, cands, ds=ds))
        try:
            ans = extract_json(client.complete([{"role": "user", "content": prompt}], temperature, key="edge"))
            proposals[v] = [c for c in ans.get("parents", []) if c in cands]
        except Exception:
            proposals[v] = []

    # data test with Holm correction over all proposed edges
    tests = {}
    for v, ps in proposals.items():
        if ps:
            sub = train.sample(min(len(train), 20000), random_state=seed)
            for u, (g, p) in _gain_test(ds, sub, v, ps, cfg_exp["edge_permutations"], seed).items():
                tests[(u, v)] = (g, p)
    m = len(tests)
    ranked = sorted(tests.items(), key=lambda kv: kv[1][1])
    kept = []
    for i, ((u, v), (g, p)) in enumerate(ranked):
        if p * (m - i) > cfg_exp["edge_tau"]:
            break
        if g > cfg_exp["edge_min_gain"]:
            kept.append((u, v, g))

    G = nx.DiGraph()
    G.add_nodes_from(cols)
    dropped_cycle, label_fallback = [], None
    for u, v, g in sorted(kept, key=lambda e: -e[2]):
        G.add_edge(u, v)
        if not nx.is_directed_acyclic_graph(G):
            G.remove_edge(u, v)
            dropped_cycle.append(f"{u}->{v}")
    # label parents the LLM missed: test every resolving column and feature as a parent of the label,
    # jointly with the kept parents, and add those the data support (Holm over the candidates)
    label_added = []
    cur = list(G.predecessors(ds.label))
    cands = [c for c in ds.resolving + ds.features if c not in cur]
    if cands:
        sub = train.sample(min(len(train), 20000), random_state=seed)
        res = _gain_test(ds, sub, ds.label, cur + cands, cfg_exp["edge_permutations"], seed)
        ranked_y = sorted(((u, res[u]) for u in cands), key=lambda kv: kv[1][1])
        for i, (u, (g, p)) in enumerate(ranked_y):
            if p * (len(ranked_y) - i) > cfg_exp["edge_tau"]:
                break
            if g > cfg_exp["edge_min_gain"]:
                G.add_edge(u, ds.label)
                label_added.append(f"{u}->{ds.label}")
                tests[(u, ds.label)] = (g, p)
    # the label always needs at least one parent: add the strongest tested candidate if empty
    if not list(G.predecessors(ds.label)):
        cand = [(u, g) for (u, v), (g, p) in tests.items() if v == ds.label]
        if cand:
            label_fallback = f"{max(cand, key=lambda x: x[1])[0]}->{ds.label}"
            G.add_edge(max(cand, key=lambda x: x[1])[0], ds.label)

    order = []
    for layer in range(5):
        sub = [c for c in nx.topological_sort(G) if _layer(ds, c) == layer]
        order += sub
    parents = {v: list(G.predecessors(v)) for v in cols}
    kept_set = {(u, v) for u, v, _ in kept}
    log = {"proposals": proposals,
           "tests": {f"{u}->{v}": t for (u, v), t in tests.items()},
           "rejected_test": [f"{u}->{v}" for (u, v) in tests if (u, v) not in kept_set],
           "dropped_cycle": dropped_cycle,
           "label_fallback": label_fallback,
           "label_added": label_added,
           "kept": [f"{u}->{v}" for u, v in G.edges()]}
    return {"parents": parents, "order": order, "log": log}


def save_plan(plan: dict, path):
    with open(path, "w") as f:
        json.dump(plan, f, indent=2)


def load_plan(path):
    with open(path) as f:
        return json.load(f)
