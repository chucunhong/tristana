"""Paired comparison of TRISTANA with every baseline over (dataset, seed) pairs.

  python scripts/paired_tests.py

For each baseline B and metric (AUC, SP over all cells, CSP_R; XGBoost), the pairs are the runs of B and of TRISTANA
on the same dataset and seed (train on synthetic, test on real for both).
Reported are the median difference TRISTANA minus B, the number of pairs in which TRISTANA is
better, and the two-sided Wilcoxon signed-rank p-value with Holm correction over the baselines of one metric.
Writes tables/paired_tests.tex and tables/paired_tests.json.
"""
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import wilcoxon

DS = ["adult", "acs_income", "compas", "credit_scoring", "german"]
BASE = [("CTGAN", "raw"), ("TabDDPM", "raw"), ("GReaT", "raw"), ("CLLM", "raw"), ("TabGen-ICL", "raw"),
        ("TabFairGAN", "raw"), ("SENNA", "raw")]
DISPLAY = {"CLLM": "Curated LLM"}
METRICS = [("AUC", False), ("SPM", True), ("CSP_R", True)]   # (name, lower is better)


def value(res, proto, metric, allname):
    x = res["classifiers"][f"{proto}|xgb"]
    return x[allname] if metric == "SPM" else x[metric]


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    out = {}
    for ours in ("TRISTANA-Q-v5", "TRISTANA-D-v5"):
        out[ours] = {}
        for metric, lower in METRICS:
            rows = []
            for b, proto in BASE:
                diffs = []
                for ds in DS:
                    allname = "SP[" + "x".join(cfg["datasets"][ds]["protected"]) + "]"
                    for s in range(3):
                        fa = Path(f"results/{ds}/{ours}/eps0.0/seed{s}.json")
                        fb = Path(f"results/{ds}/{b}/seed{s}.json")
                        if fa.exists() and fb.exists():
                            a = value(json.loads(fa.read_text()), "raw", metric, allname)
                            v = value(json.loads(fb.read_text()), proto, metric, allname)
                            diffs.append(a - v)
                d = np.array(diffs)
                better = int(np.sum(d < 0)) if lower else int(np.sum(d > 0))
                p = float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else np.nan
                rows.append({"baseline": b, "n": len(d), "median": float(np.median(d)) if len(d) else np.nan,
                             "better": better, "p": p})
            ps = np.array([r["p"] for r in rows])
            ok = ~np.isnan(ps)
            adj = np.full(len(ps), np.nan)
            adj[ok] = holm(ps[ok])
            for r, a in zip(rows, adj):
                r["p_holm"] = float(a)
            out[ours][metric] = rows
    Path("tables").mkdir(exist_ok=True)
    Path("tables/paired_tests.json").write_text(json.dumps(out, indent=1))

    def cell(r, nd=3):
        star = "$^{*}$" if r["p_holm"] == r["p_holm"] and r["p_holm"] < 0.05 else ""
        p = "--" if r["p_holm"] != r["p_holm"] else f"{r['p_holm']:.3f}"
        return f"{r['median']:+.{nd}f}{star} & {r['better']}/{r['n']} & {p}"
    lines = []
    for b, _ in BASE:
        r = [next(x for x in out["TRISTANA-Q-v5"][m] if x["baseline"] == b) for m, _ in METRICS]
        lines.append(f"{DISPLAY.get(b, b)} & " + " & ".join(cell(x) for x in r) + " \\\\")
    Path("tables/paired_tests.tex").write_text("\n".join(lines), encoding="utf-8")
    for ours in out:
        print("==", ours)
        for m, _ in METRICS:
            for r in out[ours][m]:
                print(f"  {m:6s} {r['baseline']:13s} n={r['n']:2d} median={r['median']:+.3f} better={r['better']:2d} "
                      f"p={r['p']:.4f} holm={r['p_holm']:.4f}")


if __name__ == "__main__":
    main()
