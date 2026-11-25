"""Data-quality, classifier and cost tables, and the summary of every reported mean.

  python scripts/make_extra.py

Writes
  tables/quality_all.tex       body of the data-quality table, every dataset (Density, Coverage, DCR, Copy, rare copy)
  tables/classifiers_full.tex  DT, NB, MLP and kNN tables (AUC and SP over all cells)
  tables/cost.tex              body of the cost table (calls, tokens, time per 1,000 records, Stage 2 time)
  tables/rho.json              largest share of rows touched by the novelty step per dataset and backbone
  tables/summary.json          every mean and standard deviation used in the text
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

DS = ["adult", "acs_income", "compas", "credit_scoring", "german"]
DSNAME = {"adult": "Adult", "german": "German credit", "credit_scoring": "Credit scoring", "compas": "COMPAS",
          "acs_income": "ACS Income"}
BASE = ["CTGAN", "TabDDPM", "GReaT", "CLLM", "TabGen-ICL", "TabFairGAN", "SENNA"]
DISPLAY = {"CLLM": "Curated LLM"}
TRISTANA = {"TRISTANA-Q": "TRISTANA-Q-v5", "TRISTANA-D": "TRISTANA-D-v5"}


def load(glob):
    return [json.loads(f.read_text()) for f in sorted(Path(".").glob(glob))]


def runs_of(ds, m, eps="0.0"):
    if m.startswith("TRISTANA"):
        return load(f"results/{ds}/{m}/eps{eps}/seed*.json")
    return load(f"results/{ds}/{m}/seed*.json")


def mean(runs, key, metric):
    v = [r["classifiers"][key].get(metric) for r in runs if key in r["classifiers"]]
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (np.nan, np.nan, 0)


def f3(x):
    return "--" if x is None or np.isnan(x) else f"{x:.3f}"


def mark(vals, lower):
    """best / second index among finite values."""
    idx = [i for i, v in enumerate(vals) if not np.isnan(v)]
    idx.sort(key=lambda i: vals[i] if lower else -vals[i])
    return {idx[0]: "best", idx[1]: "second"} if len(idx) >= 2 else {}


def cell(v, m):
    s = f3(v)
    return f"\\{m}{{{s}}}" if m and s != "--" else s


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    Path("tables").mkdir(exist_ok=True)
    summary = {}
    allname = {ds: "SP[" + "x".join(cfg["datasets"][ds]["protected"]) + "]" for ds in DS}

    # ---------------- data quality, every dataset (mean and std over seeds, SENNA style)
    def ms(vals):
        v = np.array([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
        return (float(v.mean()), float(v.std()) if len(v) > 1 else None) if len(v) else (np.nan, None)

    def pm(m, sd, mk=None, grey=False):
        if m is None or np.isnan(m):
            return ""
        core = f"\\mathbf{{{m:.4f}}}" if mk == "best" else f"{m:.4f}"
        body = f"${core}_{{\\,\\pm {sd:.4f}}}$" if sd is not None else f"${core}$"
        if grey:
            return f"\\textcolor{{black!45}}{{{body}}}"
        return f"\\{mk}{{{body}}}" if mk else body

    out = []
    for ds in DS:
        rows = []
        for name, m in [(DISPLAY.get(b, b), b) for b in BASE] + \
                [(f"\\textbf{{{a}}}", folder) for a, folder in TRISTANA.items()]:
            rs = runs_of(ds, m)
            if rs:
                q = [ms([r["quality"]["raw"][k] for r in rs]) for k in ("Density", "Coverage", "DCR")]
                q += [ms([r["quality"]["copy"] for r in rs]), ms([r["quality"]["copy_rare"] for r in rs])]
                rows.append((name, q))
        if not rows:
            continue
        marks = [mark([r[1][j][0] for r in rows], lower=j >= 3) if j != 2 else {} for j in range(5)]
        body = [f"& {name} & " + " & ".join(pm(q[j][0], q[j][1], marks[j].get(i)) for j in range(5)) + " \\\\"
                for i, (name, q) in enumerate(rows)]
        out.append(f"\\multirow{{{len(rows)}}}{{*}}{{{DSNAME[ds]}}}\n" + "\n".join(body) + "\n\\hline")
    Path("tables/quality_all.tex").write_text("\n".join(out), encoding="utf-8")

    # ---------------- DT, NB, MLP, kNN (settings of SENNA): AUC and SP over all cells, two tables
    methods = [("Original", "Original")] + [(DISPLAY.get(b, b), b) for b in BASE]
    methods += [(f"\\textbf{{{a}}}", folder) for a, folder in TRISTANA.items()]
    names = ["Adult", "ACS Income", "COMPAS", "Credit scoring", "German credit"]
    tabs = []
    for metric, lower, title in (("AUC", False, "AUC"), ("SPM", True, "SP over all intersectional cells")):
        blocks = []
        for clf, cname in (("dt", "Decision tree (DT)"), ("nb", "Gaussian naive Bayes (NB)"),
                           ("mlp", "Multilayer perceptron (MLP)"), ("knn", "$k$-nearest neighbours (kNN)")):
            rows = []
            for name, m in methods:
                vals, low = [], []
                for ds in DS:
                    rs = runs_of(ds, m)
                    k = allname[ds] if metric == "SPM" else "AUC"
                    vals.append(ms([r["classifiers"].get(f"raw|{clf}", {}).get(k) for r in rs]))
                    low.append(name != "Original" and mean(rs, f"raw|{clf}", "BA")[0] < 0.6)
                if not all(np.isnan(v[0]) for v in vals):
                    rows.append((name, vals, low))
            marks = []
            for j in range(len(DS)):
                ok = [i for i, r in enumerate(rows) if r[0] != "Original" and not r[2][j]]
                mk = mark([rows[i][1][j][0] for i in ok], lower=lower)
                marks.append({ok[x]: v for x, v in mk.items()})
            lines = [f"\\multicolumn{{{1 + len(DS)}}}{{l}}{{\\textit{{{cname}}}}} \\\\"]
            for i, (name, vals, low) in enumerate(rows):
                cells = [pm(v[0], v[1], marks[j].get(i), grey=low[j]) for j, v in enumerate(vals)]
                lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
            blocks.append("\n".join(lines))
        head = " & ".join(["\\textbf{Method}"] + [f"\\textbf{{{n}}}" for n in names]) + " \\\\"
        lab = "tab:classifiers" if metric == "AUC" else "tab:classifiers_b"
        cap = ("AUC of the four traditional classifiers of the evaluation of SENNA~\\cite{giang2026fair}, "
               "trained on synthetic data and tested on real data, mean$_{\\pm\\mathrm{std}}$ over three seeds "
               "(one run for SENNA). Grey: balanced accuracy below 0.6, not ranked." if metric == "AUC" else
               "SP over all intersectional cells for the classifiers of Table~\\ref{tab:classifiers}.")
        tabs.append("\\begin{table*}[p]\n\\centering\n" f"\\caption{{{cap}}}\n\\label{{{lab}}}\n\\scriptsize\n"
                    "\\setlength{\\tabcolsep}{3pt}\n\\begin{adjustbox}{max width=\\textwidth}\n"
                    "\\begin{tabular}{lccccc}\n\\hline\n" + head + "\n\\hline\n" + "\n\\hline\n".join(blocks) +
                    "\n\\hline\n\\end{tabular}\n\\end{adjustbox}\n\\end{table*}\n")
    Path("tables/classifiers_full.tex").write_text("\n".join(tabs), encoding="utf-8")

    # ---------------- cost per 1,000 records, and the novelty share rho
    cost, rho = [], {}
    for ds in DS:
        for a, folder in TRISTANA.items():
            rs = runs_of(ds, folder)
            rs_t = [r for r in rs if r["meta"].get("seconds", {}).get("generate")]
            if not rs:
                continue
            n = [r["n_syn"] for r in rs]
            calls = np.mean([r["meta"]["usage"]["calls"] + r["meta"]["usage"].get("cached", 0) for r in rs]) / np.mean(n) * 1000
            pt = np.mean([r["meta"]["usage"]["prompt_tokens"] for r in rs if r["meta"]["usage"]["calls"] > 0]) / np.mean(n)
            ct = np.mean([r["meta"]["usage"]["completion_tokens"] for r in rs if r["meta"]["usage"]["calls"] > 0]) / np.mean(n)
            gen = np.mean([r["meta"]["seconds"]["generate"] for r in rs_t]) / np.mean(n) * 1000 / 60 if rs_t else np.nan
            fit = np.mean([r["meta"]["seconds"]["plan_repair"] for r in rs_t]) / 60 if rs_t else np.nan
            cost.append(f"{DSNAME[ds]} & {a} & {calls:.0f} & {pt:.2f} & {ct:.2f} & {gen:.1f} & {fit:.1f} \\\\")
            summary[f"cost|{ds}|{a}"] = [calls, pt * 1000, ct * 1000, gen, fit, len(rs_t)]
            mx, per = 0.0, []
            for r in rs:
                nb = r["meta"].get("gen_stats", {}).get("novelty_by_cell")
                if nb:
                    v = max(t / max(n_, 1) for t, n_ in nb.values())
                    per.append(v)
                    mx = max(mx, v)
            rho[f"{ds}|{a}"] = {"max": mx, "per_run": per, "runs_with_rho": len(per), "runs": len(rs)}
    Path("tables/cost.tex").write_text("\n".join(cost), encoding="utf-8")
    Path("tables/rho.json").write_text(json.dumps(rho, indent=1))

    # ---------------- every mean/std of the main tables (XGBoost) for the text
    for ds in DS:
        prot = cfg["datasets"][ds]["protected"]
        subs = ["x".join(c) for r in range(1, len(prot) + 1) for c in combinations(prot, r)]
        keys = ["F1", "AUC"] + [f"SP[{s}]" for s in subs] + ["CSP_R", "EOD", "PP", "ABROCA", "eps-DF", "TI",
                                                              "null_SP_all", "null_CSP_R"]
        for m in ["Original"] + BASE + list(TRISTANA.values()):
            rs = runs_of(ds, m)
            for proto in ("raw", "dep"):
                if rs and f"{proto}|xgb" in rs[0]["classifiers"]:
                    summary[f"xgb|{ds}|{m}|{proto}"] = {k: mean(rs, f"{proto}|xgb", k) for k in keys}
            if rs:
                summary[f"meta|{ds}|{m}"] = {"n_runs": len(rs),
                                            "fallback": [r["meta"].get("gen_stats", {}).get("fallback") for r in rs],
                                            "values": [r["meta"].get("gen_stats", {}).get("values") for r in rs],
                                            "topup": [r["meta"].get("gen_stats", {}).get("topup_rounds") for r in rs],
                                            "copies_dropped": [r["meta"].get("gen_stats", {}).get("copies_dropped") for r in rs]}
    Path("tables/summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("written: quality_all, classifiers_full, cost, rho.json, summary.json")


if __name__ == "__main__":
    main()
