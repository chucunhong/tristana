"""Repair diagnostics on held-out real records: how well the cell can be predicted from R alone, from the raw
features and from the transported features (cell AUC), and how far the transport moves the records.

  python scripts/repair_diagnostics.py --dataset adult --model Q --eps 0.0
Requires the fitted maps of scripts/run_tristana.py (results/<ds>/TRISTANA-<m>-v5/maps/seed<s>.pkl).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from tristana.data import load_config, load_dataset, split  # noqa: E402
from tristana.evaluate import evaluate_predictions, tstr_predict  # noqa: E402
from tristana.pipeline import load_pickle, save_json  # noqa: E402
from tristana.repair import OrdinalEncoder, RepairMap  # noqa: E402


def cell_auc(ds, tr, te, cols):
    if not cols:
        return 0.5
    enc = [OrdinalEncoder(tr[c], tr[ds.label], ds.is_numeric(c)) for c in cols]
    Xa = np.column_stack([f(tr[c]) for f, c in zip(enc, cols)])
    Xb = np.column_stack([f(te[c]) for f, c in zip(enc, cols)])
    ca, cb = ds.cells(tr), ds.cells(te)
    m = lgb.LGBMClassifier(n_estimators=100, verbose=-1).fit(Xa, ca)
    keep = cb.isin(m.classes_).to_numpy()
    return float(roc_auc_score(cb[keep], m.predict_proba(Xb)[keep], multi_class="ovr", labels=m.classes_))


def calibration_eta(rm, df, bins):
    """Proxy of eta_j: largest gap between the mean predicted CDF and the empirical CDF of the bin,
    per cell, on held-out data. This is a lower bound of the sup-norm error of the fitted conditional model."""
    cidx = rm._cell_index(df).astype(int)
    R_enc = rm._enc_R(df)
    eta = {}
    for j, col in enumerate(rm.order):
        ctx = rm._context(R_enc, bins, j)
        P = rm._probs_all_cells(rm.models[col], ctx)[np.arange(len(df)), cidx]
        b = rm.binners[col].transform(df[col])
        gap = 0.0
        for s in np.unique(cidx):
            m = cidx == s
            if m.sum() < 30:
                continue
            Fp = np.cumsum(P[m], 1).mean(0)
            Fe = np.array([(b[m] <= k).mean() for k in range(P.shape[1])])
            gap = max(gap, float(np.max(np.abs(Fp - Fe))))
        eta[col] = gap
    return eta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="Q")
    ap.add_argument("--eps", type=float, default=0.0)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--variant", default="v5", help="suffix of the TRISTANA result folder (TRISTANA-Q-v5); '' for none")
    args = ap.parse_args()
    cfg = load_config(args.config)
    e = cfg["experiment"]
    ds = load_dataset(args.dataset, cfg)
    root = Path("results") / args.dataset / (f"TRISTANA-{args.model}" + (f"-{args.variant}" if args.variant else ""))
    for seed in (args.seeds if args.seeds is not None else e["seeds"]):
        train, test = split(ds, seed, e["test_size"])
        rm = load_pickle(root / "maps" / f"seed{seed}.pkl")[args.eps]
        info = json.loads((root / f"repair_seed{seed}.json").read_text())
        t = info["t"][str(args.eps)]
        test_rep, bins = rm.transform(test, seed=seed + 1000, return_bins=True)
        feats = ds.resolving + ds.features
        out = {"cellAUC_R": cell_auc(ds, train, test, ds.resolving),
               "cellAUC_RX": cell_auc(ds, train, test, feats),
               "cellAUC_RXt": cell_auc(ds, rm.train_rep, test_rep, feats)}
        eta = calibration_eta(rm, test, bins)
        out["bound"] = float(sum((1 - t[c]) * info["delta"][c] + 6 * t[c] * info["k"][c] * eta[c] for c in rm.order))
        y = test[ds.label].to_numpy()
        p, yhat, _ = tstr_predict(rm.train_rep, test_rep, feats, ds.numeric, ds.label, "xgb", seed)
        out["observed_CSP_R"] = evaluate_predictions(test, y, p, yhat, ds.protected, ds.resolving, ds.numeric,
                                                     e["min_group_size"]).get("CSP_R")
        # displacement of the barycentric map vs the reference-group map (full repair, bin scale)
        ref = RepairMap(ds, rm.order, rm.parents, e["bins"], e["n_folds"], "reference", "all", seed).fit(
            train if len(train) <= e["max_rows_fit"] else train.sample(e["max_rows_fit"], random_state=seed))
        _, bins_ref = ref.transform(test, seed=seed + 1000, return_bins=True)
        _, bins_bar = (rm.transform(test, seed=seed + 1000, return_bins=True) if args.eps == 0.0 else
                       (None, bins))
        raw_bins = {c: rm.binners[c].transform(test[c]) for c in rm.order}
        out["disp_barycenter"] = float(np.mean([np.mean((bins_bar[c] - raw_bins[c]) ** 2) for c in rm.order]))
        out["disp_reference"] = float(np.mean([np.mean((bins_ref[c] - raw_bins[c]) ** 2) for c in rm.order]))
        out["eta_proxy"] = eta
        save_json(out, root / f"diagnostics_eps{args.eps}_seed{seed}.json")
        print(seed, {k: (round(v, 3) if isinstance(v, float) else "...") for k, v in out.items()})


if __name__ == "__main__":
    main()
