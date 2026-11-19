"""Sanity check of the barycentric repair on the toy data (no LLM calls).

After full repair, the cell should be no more predictable from (R, X~) than from R alone, and a classifier trained
and applied in the fair space should leave less disparity given R than on the raw data, close to the value obtained
when the cells of the test records are permuted (null floor).

  python tests/make_toy.py          # once, writes data/processed/toy/data.csv
  python -m pytest tests -q
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from ashe_exp.data import load_config, load_dataset, split  # noqa: E402
from ashe_exp.evaluate import evaluate_predictions, tstr_predict  # noqa: E402
from ashe_exp.repair import OrdinalEncoder, RepairMap  # noqa: E402


@pytest.fixture(scope="module")
def toy():
    import os
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        if not (ROOT / "data/processed/toy/data.csv").exists():
            pytest.skip("run python tests/make_toy.py first")
        cfg = load_config("config.yaml")
        ds = load_dataset("toy", cfg)
        train, test = split(ds, 0)
        rm = RepairMap(ds, ds.features, bins=16, n_folds=3).fit(train)
        return ds, train, test, rm, rm.transform(test, seed=1)
    finally:
        os.chdir(cwd)


def _cell_auc(ds, df_tr, df_te, cols):
    enc = [OrdinalEncoder(df_tr[c], df_tr[ds.label], ds.is_numeric(c)) for c in cols]
    xa = np.column_stack([e(df_tr[c]) for e, c in zip(enc, cols)])
    xb = np.column_stack([e(df_te[c]) for e, c in zip(enc, cols)])
    ca, cb = ds.cells(df_tr), ds.cells(df_te)
    m = lgb.LGBMClassifier(n_estimators=100, verbose=-1).fit(xa, ca)
    keep = cb.isin(m.classes_)
    return roc_auc_score(cb[keep], m.predict_proba(xb)[keep.to_numpy()], multi_class="ovr", labels=m.classes_)


def test_repair_removes_cell_information(toy):
    ds, train, test, rm, test_rep = toy
    feats = ds.resolving + ds.features
    auc_r = _cell_auc(ds, train, test, ds.resolving)
    auc_raw = _cell_auc(ds, train, test, feats)
    auc_rep = _cell_auc(ds, rm.train_rep, test_rep, feats)
    assert auc_raw > auc_r + 0.05          # the raw features carry the cell
    assert auc_rep <= auc_r + 0.03         # the transported features do not add to R


def test_repair_reduces_conditional_disparity(toy):
    ds, train, test, rm, test_rep = toy
    feats = ds.resolving + ds.features
    y = test[ds.label].to_numpy()
    csp = {}
    for name, tr, te in [("raw", train, test), ("fair", rm.train_rep, test_rep)]:
        p, yhat, _ = tstr_predict(tr, te, feats, ds.numeric, ds.label, "xgb", 0)
        csp[name] = evaluate_predictions(test, y, p, yhat, ds.protected, ds.resolving, ds.numeric, 10)["CSP_R"]
    # null floor: the same predictions with the cells of the test records permuted
    p, yhat, _ = tstr_predict(rm.train_rep, test_rep, feats, ds.numeric, ds.label, "xgb", 0)
    rng = np.random.default_rng(0)
    null = []
    for _ in range(20):
        t2 = test.copy()
        perm = rng.permutation(len(t2))
        for a in ds.protected:
            t2[a] = t2[a].to_numpy()[perm]
        null.append(evaluate_predictions(t2, y, p, yhat, ds.protected, ds.resolving, ds.numeric, 10)["CSP_R"])
    assert csp["fair"] < csp["raw"]
    assert csp["fair"] <= np.mean(null) + 0.05
