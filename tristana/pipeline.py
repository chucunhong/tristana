"""End-to-end steps shared by the run scripts."""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import split
from .evaluate import copy_rate, data_quality, evaluate_predictions, fairness, tstr_predict
from .plan import induce_plan, load_plan, save_plan
from .repair import RepairMap, allocate_budget, allocate_random, allocate_uniform


# 2: full group metrics (SP, EO, EOd, PP, PE, TE, ABROCA per attribute set, BA, Acc) and single-thread XGBoost
EVAL_VERSION = 3   # 3: DT, NB, MLP and kNN with the settings of SENNA


def get_client(model_key: str, cfg: dict, mock: bool, seed: int):
    if mock:
        from .mock import MockClient
        return MockClient(seed)
    from .llm import LLMClient
    return LLMClient(cfg["llm"]["models"][model_key], cfg["llm"], run_tag=f"seed{seed}")


def get_plan(ds, train, client, cfg, out_dir: Path, tag: str, seed: int):
    f = out_dir / f"plan_{tag}_seed{seed}.json"
    if f.exists():
        return load_plan(f)
    # the resolving columns ds.resolving were selected by the LLM beforehand (scripts/propose_roles.py)
    plan = induce_plan(ds, train, client, cfg["experiment"], temperature=cfg["llm"]["temperature_edges"], seed=seed)
    save_plan(plan, f)
    return plan


def null_delta(ds, fit_df, order, parents, e, target, context, seed):
    """Disparity contributions when the cells carry no information: the cells of the training records are
    permuted jointly and the repair is refitted. The largest value over gate_reps permutations is the
    threshold of the significance gate."""
    rng = np.random.default_rng(seed + 7)
    out = {c: 0.0 for c in order}
    for r in range(e.get("gate_reps", 5)):
        d = fit_df.copy()
        perm = rng.permutation(len(d))
        for a in ds.protected:
            d[a] = d[a].to_numpy()[perm]
        m = RepairMap(ds, order, parents, e["bins"], e["n_folds"], target, context, seed + r).fit(d)
        out = {c: max(out[c], m.delta[c]) for c in order}
    return out


def fit_repairs(ds, train, plan, cfg, budgets, seed, target="barycenter", context="all", allocation="optimal",
                gate=False):
    """Full repair first (gives delta and c), then one refit per budget whose allocation is not full.
    gate: features whose disparity contribution does not exceed the permutation null are left unrepaired
    (t_j = 0), so that the repair does not act on differences that are indistinguishable from noise."""
    e = cfg["experiment"]
    order = [c for c in plan["order"] if c in ds.features]
    fit_df = train if len(train) <= e["max_rows_fit"] else train.sample(e["max_rows_fit"], random_state=seed)
    full = RepairMap(ds, order, plan["parents"], e["bins"], e["n_folds"], target, context, seed).fit(fit_df)
    costs = full.utility_costs(fit_df, seed)
    maps, info = {}, {"delta": full.delta, "cost": costs, "k": full.k_bins, "t": {}}
    sig = {c: True for c in order}
    if gate and len(fit_df) <= e.get("gate_max_rows", 20000):
        d0 = null_delta(ds, fit_df, order, plan["parents"], e, target, context, seed)
        sig = {c: full.delta[c] > d0[c] for c in order}
        info["delta_null"] = d0
    info["significant"] = sig
    for eps in budgets:
        if allocation == "uniform":
            t = allocate_uniform(full.delta, eps)
        elif allocation == "random":
            t = allocate_random(full.delta, eps, seed)
        else:
            t = allocate_budget(full.delta, costs, eps)
        t = {c: (v if sig[c] else 0.0) for c, v in t.items()}
        info["t"][str(eps)] = t
        if all(v >= 1.0 for v in t.values()):
            maps[eps] = full
        else:
            maps[eps] = RepairMap(ds, order, plan["parents"], e["bins"], e["n_folds"], target, context, seed).fit(fit_df, t)
    if len(fit_df) < len(train):  # transport the rest of the training data with the fitted maps
        for eps, m in maps.items():
            m.train_rep = m.transform(train, seed=seed)
    return maps, info


def evaluate_run(ds, train, test, syn, cfg, seed, repair_map=None, extra=None, feats=None):
    """Raw protocol for every method, deployment protocol when a repair map is given."""
    e = cfg["experiment"]
    feats = feats or (ds.resolving + ds.features)
    res = {"classifiers": evaluate_classifiers(ds, test, syn, cfg, seed, repair_map, feats),
           "quality": {}, "meta": extra or {}, "eval_version": EVAL_VERSION}
    cols = ds.protected + feats + [ds.label]
    res["quality"]["raw"] = data_quality(train, syn, feats + [ds.label], ds.numeric, seed=seed)
    res["quality"]["copy"] = copy_rate(train, syn, cols, ds.numeric)
    res["quality"]["copy_rare"] = copy_rate(train, syn, cols, ds.numeric, k=cfg["experiment"].get("copy_min_count", 5))
    if repair_map is not None:
        res["quality"]["transported"] = data_quality(repair_map.train_rep, syn, feats + [ds.label], ds.numeric, seed=seed)
    res["n_syn"] = int(len(syn))
    return res


def evaluate_classifiers(ds, test, syn, cfg, seed, repair_map=None, feats=None):
    """Train every classifier on syn and score it on real test records, raw and (with a map) transported."""
    e = cfg["experiment"]
    feats = feats or (ds.resolving + ds.features)
    y = test[ds.label].to_numpy()
    out = {}
    protocols = {"raw": test}
    if repair_map is not None:
        protocols["dep"] = repair_map.transform(test, seed=seed + 1000)
    for proto, tfe in protocols.items():
        for clf in e["classifiers"]:
            p, yhat, degenerate = tstr_predict(syn, tfe, feats, ds.numeric, ds.label, clf, seed)
            m = evaluate_predictions(test, y, p, yhat, ds.protected, ds.resolving, ds.numeric, e["min_group_size"])
            m["degenerate"] = degenerate
            if clf == "xgb":  # noise floor of max-gap metrics: cells permuted at random
                m.update(null_floor(test, y, p, yhat, ds, e["min_group_size"], seed))
            out[f"{proto}|{clf}"] = m
    return out


def null_floor(test, y, p, yhat, ds, min_size, seed, reps=20):
    """Value of SP over all cells and CSP_R when cells carry no information (permutation null).
    Max-gap metrics over many small cells are positive even for a perfectly fair classifier."""
    rng = np.random.default_rng(seed)
    allname = "SP[" + "x".join(ds.protected) + "]"
    vals = []
    for _ in range(reps):
        t2 = test.copy()
        perm = rng.permutation(len(t2))
        for a in ds.protected:
            t2[a] = t2[a].to_numpy()[perm]
        m = fairness(t2, y, yhat, p, ds.protected, ds.resolving, ds.numeric, min_size, null_only=True)
        vals.append((m[allname], m.get("CSP_R", np.nan)))
    v = np.nanmean(np.array(vals, dtype=float), axis=0)
    return {"null_SP_all": float(v[0]), "null_CSP_R": float(v[1])}


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)))


def save_pickle(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


class _RenamedUnpickler(pickle.Unpickler):
    """Maps fitted from before the rename were pickled under the old package name ashe_exp."""

    def find_class(self, module, name):
        if module == "ashe_exp" or module.startswith("ashe_exp."):
            module = "tristana" + module[len("ashe_exp"):]
        return super().find_class(module, name)


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return _RenamedUnpickler(f).load()
