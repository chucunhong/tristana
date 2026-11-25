"""Intersectional resolved parity (IRP) of the generator itself, measured on the synthetic records.

  python scripts/generator_parity.py

For each dataset and backbone, CSP_R is computed on the synthetic labels instead of predictions: the size-weighted
largest gap in P(Y=1 | cell) between cells within each stratum of the resolving columns (the strata of the
evaluation code, built on the data at hand). It is compared with the same quantity on the real training data and
with its permutation null (cells permuted at random, 20 times), and the novelty share rho (largest
share of rows of a cell touched by the novelty step) is reported. Writes tables/generator_parity.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tristana.data import load_config, load_dataset, norm_cat, split  # noqa: E402
from tristana.evaluate import _STRATA_CACHE, _csp_r  # noqa: E402

DS = ["adult", "acs_income", "compas", "credit_scoring", "german"]


def csp_labels(df, ds, rng=None):
    d = df.reset_index(drop=True).copy()
    if rng is not None:
        perm = rng.permutation(len(d))
        for a in ds.protected:
            d[a] = d[a].to_numpy()[perm]
    y = d[ds.label].astype(int).to_numpy()
    _STRATA_CACHE.clear()
    return _csp_r(d, y, y, ds.protected, ds.resolving, ds.numeric, 10)


def main():
    Path("tables").mkdir(exist_ok=True)
    cfg = load_config("config.yaml")
    out = {}
    for name in DS:
        ds = load_dataset(name, cfg)
        if not ds.resolving:
            continue
        row = {}
        for s in range(3):
            train, _ = split(ds, s, cfg["experiment"]["test_size"])
            rng = np.random.default_rng(s)
            row.setdefault("real", []).append(csp_labels(train, ds))
            row.setdefault("real_null", []).append(np.mean([csp_labels(train, ds, rng) for _ in range(20)]))
            for m in ("TRISTANA-Q-v5", "TRISTANA-D-v5"):
                syn = pd.read_csv(f"outputs/{name}/{m}/eps0.0/seed{s}.csv")
                for c in ds.protected + ds.resolving + ds.features:
                    if c not in ds.numeric:
                        syn[c] = norm_cat(syn[c])
                row.setdefault(m, []).append(csp_labels(syn, ds))
                row.setdefault(m + "_null", []).append(np.mean([csp_labels(syn, ds, rng) for _ in range(20)]))
                res = json.loads(Path(f"results/{name}/{m}/eps0.0/seed{s}.json").read_text())
                nb = res["meta"].get("gen_stats", {}).get("novelty_by_cell")
                if nb:
                    row.setdefault(m + "_rho", []).append(max(t / max(n, 1) for t, n in nb.values()))
        out[name] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in row.items()}
        print(name, {k: round(v[0], 3) for k, v in out[name].items()}, flush=True)
    Path("tables/generator_parity.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
