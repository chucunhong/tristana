"""Main result tables: every metric (SP, EO, EOd, PP, PE, TE, ABROCA) for each protected attribute and each
intersection of them, XGBoost, written as mean_{+-std} over seeds as in the evaluation of SENNA.

  python scripts/make_attr_tables.py

Three protected attributes: one panel for utility and CSP_R and one panel per metric (seven attribute sets).
Two protected attributes: four panels with three attribute sets per metric. Writes tables/attr_<ds>.tex.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

DS = ["adult", "acs_income", "compas", "german", "credit_scoring"]
DSNAME = {"adult": "Adult", "german": "German credit", "credit_scoring": "Credit scoring", "compas": "COMPAS",
          "acs_income": "ACS Income"}
BASE = ["CTGAN", "TabDDPM", "GReaT", "CLLM", "TabGen-ICL", "TabFairGAN", "SENNA"]
DISPLAY = {"CLLM": "Curated LLM"}
SHORT = {"sex": "s", "race": "r", "age": "a"}
METRICS = ["SP", "EO", "EOd", "PP", "PE", "TE", "ABROCA"]
UTIL = ["AUC", "BA", "Acc"]
MIN_BA = 0.6          # a classifier below this balanced accuracy is close to chance and is not ranked
MAX_LINES = 70        # lines of one table before it continues in a second one
SKIP = {"Original", "\\textit{Null floor}"}


def load(glob):
    return [json.loads(f.read_text()) for f in sorted(Path(".").glob(glob))]


def combos(prot):
    return [c for r in range(1, len(prot) + 1) for c in combinations(prot, r)]


def stats(runs, proto, cols):
    """(mean, std) over runs for every column, or None when the runs lack the metrics."""
    key = f"{proto}|xgb"
    runs = [r for r in runs if key in r["classifiers"] and "BA" in r["classifiers"][key]]
    if not runs:
        return None
    out = []
    for c in cols:
        v = np.array([np.nan if r["classifiers"][key].get(c) is None else float(r["classifiers"][key][c])
                      for r in runs])
        v = v[~np.isnan(v)]
        out.append((float(v.mean()), float(v.std()) if len(v) > 1 else None) if len(v) else (np.nan, None))
    return out


def num(v):
    return f"{v:.2f}" if abs(v) >= 10 else f"{v:.4f}"


def cell(m, s, mark=None, grey=False):
    """SENNA style: $0.1247_{\\,\\pm 0.0503}$; best values in bold, grey for unranked methods."""
    if m is None or np.isnan(m):
        return ""
    core = f"\\mathbf{{{num(m)}}}" if mark == "best" else num(m)
    body = f"${core}_{{\\,\\pm {num(s)}}}$" if s is not None else f"${core}$"
    if grey:
        return f"\\textcolor{{black!45}}{{{body}}}"
    return f"\\{mark}{{{body}}}" if mark else body


def render(rows, cols, grey):
    marks = [{} for _ in cols]
    for j, c in enumerate(cols):
        hi = c in UTIL
        idx = [i for i, (n, v) in enumerate(rows) if n not in SKIP and n not in grey and not np.isnan(v[j][0])]
        idx.sort(key=lambda i: -rows[i][1][j][0] if hi else rows[i][1][j][0])
        if len(idx) >= 2:
            marks[j] = {idx[0]: "best", idx[1]: "second"}
    lines = []
    for i, (n, v) in enumerate(rows):
        g = n in grey
        name = f"\\textcolor{{black!45}}{{{n}$^\\dagger$}}" if g else n
        lines.append(name + " & " + " & ".join(cell(m, s, marks[j].get(i) if n not in SKIP else None, g)
                                              for j, (m, s) in enumerate(v)) + " \\\\")
    return "\n".join(lines)


def panel(title, groups, cols, rows, grey):
    """groups: list of (heading, number of columns, column labels)."""
    h1 = [f"\\textbf{{{title}}}"] + [f"\\multicolumn{{{k}}}{{c}}{{\\textbf{{{h}}}}}" for h, k, _ in groups]
    h2 = ["\\textbf{Method}"] + [lab for _, _, labs in groups for lab in labs]
    cm, c = [], 2
    for _, k, _ in groups:
        cm.append(f"\\cmidrule(lr){{{c}-{c + k - 1}}}")
        c += k
    return ("\\begin{adjustbox}{max width=\\textwidth}\n"
            f"\\begin{{tabular}}{{l{'c' * len(cols)}}}\n\\hline\n" + " & ".join(h1) + " \\\\\n" + "".join(cm) +
            "\n" + " & ".join(h2) + " \\\\\n\\hline\n" + render(rows, cols, grey) +
            "\n\\hline\n\\end{tabular}\n\\end{adjustbox}")


def table(panels, caption, label):
    groups, cur, n = [], [], 0
    for text, lines in panels:
        if cur and n + lines > MAX_LINES:
            groups.append(cur)
            cur, n = [], 0
        cur.append(text)
        n += lines
    groups.append(cur)
    out = []
    for g, ps in enumerate(groups):
        lab = label if g == 0 else f"{label}_{'abcd'[g]}"
        cap = caption if g == 0 else f"{caption.split('.')[0]} (continued)."
        out.append("\\begin{table*}[p]\n\\centering\n"
                   f"\\caption{{{cap}}}\n\\label{{{lab}}}\n\\scriptsize\n\\setlength{{\\tabcolsep}}{{2pt}}\n" +
                   "\n\n\\vspace{6pt}\n".join(ps) + "\n\\end{table*}\n")
    return "\n".join(out)


def main():
    Path("tables").mkdir(exist_ok=True)
    cfg = yaml.safe_load(open("config.yaml"))
    for ds in DS:
        prot = cfg["datasets"][ds]["protected"]
        sets = ["x".join(c) for c in combos(prot)]
        labs = ["$\\times$".join(SHORT[x] for x in c) for c in combos(prot)]
        allsp = f"SP[{'x'.join(prot)}]"
        specs = [("Original", "Original")] + [(DISPLAY.get(b, b), b) for b in BASE] + \
                [("\\textbf{TRISTANA-Q}", "TRISTANA-Q-v5/eps0.0"),
                 ("\\textbf{TRISTANA-D}", "TRISTANA-D-v5/eps0.0")]
        runs = {n: load(f"results/{ds}/{m}/seed*.json") for n, m in specs}
        grey = {n for n, _ in specs if n != "Original" and runs[n]
                and stats(runs[n], "raw", ["BA"])[0][0] < MIN_BA}
        null_runs = runs["\\textbf{TRISTANA-Q}"]

        def null_row(cols):
            out = []
            for c in cols:
                k = "null_SP_all" if c == allsp else "null_CSP_R" if c == "CSP_R" else None
                if k is None:
                    out.append((np.nan, None))
                else:
                    v = np.array([r["classifiers"]["raw|xgb"][k] for r in null_runs])
                    out.append((float(v.mean()), float(v.std())))
            return out

        def build(title, groups):
            cols = [c for _, cs, _ in groups for c in cs]
            rows = [(n, stats(runs[n], "raw", cols)) for n, _ in specs if runs[n]]
            nr = null_row(cols)
            if not all(np.isnan(m) for m, _ in nr):
                rows.append(("\\textit{Null floor}", nr))
            g = [(h, len(cs), lab) for h, cs, lab in groups]
            return panel(title, g, cols, rows, grey), len(rows) + 5

        panels = []
        if len(prot) == 3:
            panels.append(build("(a)", [("Utility", UTIL, UTIL), ("CSP$_R$", ["CSP_R"], ["all"])]))
            for k, m in enumerate(METRICS):
                panels.append(build(f"({'bcdefgh'[k]})", [(m, [f"{m}[{s}]" for s in sets], labs)]))
        else:
            panels.append(build("(a)", [("Utility", UTIL, UTIL), ("CSP$_R$", ["CSP_R"], ["all"]),
                                        ("SP", [f"SP[{s}]" for s in sets], labs)]))
            for k, (m1, m2) in enumerate([("EO", "EOd"), ("PP", "PE"), ("TE", "ABROCA")]):
                panels.append(build(f"({'bcd'[k]})", [(m1, [f"{m1}[{s}]" for s in sets], labs),
                                                      (m2, [f"{m2}[{s}]" for s in sets], labs)]))
        leg = ", ".join(f"{SHORT[p]} {p if p != 'age' else 'age group'}" for p in prot)
        cap = (f"{DSNAME[ds]}, XGBoost, mean$_{{\\pm\\mathrm{{std}}}}$ over three seeds (one run for SENNA). "
               f"Columns are attribute sets ({leg}, $\\times$ intersection). Orange best, yellow second best; "
               "$^\\dagger$ balanced accuracy below 0.6, not ranked.")
        Path(f"tables/attr_{ds}.tex").write_text(table(panels, cap, f"tab:results_{ds}"), encoding="utf-8")
    print("written", [str(p) for p in sorted(Path("tables").glob("attr_*.tex"))])


if __name__ == "__main__":
    main()
