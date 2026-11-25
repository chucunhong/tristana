"""t-SNE of the real data and of every generator, one figure per dataset.

  python scripts/make_tsne.py [--datasets adult ...] [--seed 0] [--n 1000] [--jobs 6]
  -> figures/tsne_<dataset>.{pdf,png}, results/tsne_all_cell_auc.json

All panels of one dataset share one embedding of the resolving columns and features (protected attributes and
the label are not inputs), computed from n real training records and n records of each generator (seed 0).
Points are coloured by intersectional cell; in the panel of a generator its records are drawn over the real
records in light grey, so that both coverage and the mixing of the cells are visible. Each panel reports the
cell AUC, the macro one-vs-rest AUC of a logistic regression that predicts the cell from the same columns
(5-fold cross-validation); 0.5 means that the cell cannot be read from the record. Rows of a generator whose
protected attributes take values outside their domain are dropped (a few rows of GReaT).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

from tristana.data import load_config, load_dataset, norm_cat, split  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.preprocessing import LabelEncoder  # noqa: E402

NAMES = {"adult": "Adult", "acs_income": "ACS Income", "compas": "COMPAS", "german": "German credit",
         "credit_scoring": "Credit scoring"}
# 12 cells: hue by the first two attributes, lightness by the third
PAL12 = ["#08519c", "#3182bd", "#9ecae1", "#a63603", "#e6550d", "#fdae6b",
         "#006d2c", "#31a354", "#a1d99b", "#54278f", "#756bb1", "#bcbddc"]
PAL4 = ["#3182bd", "#9ecae1", "#e6550d", "#fdae6b"]


def cell_key(cell):
    """Order cells by attribute, with numeric bands (age) in increasing order, so that lightness follows age."""
    key = []
    for v in cell.split("|"):
        digits = "".join(ch if ch.isdigit() else " " for ch in v).split()
        if digits:
            lo = float(digits[0]) - (0.5 if "<" in v else 0) + (0.5 if ">" in v else 0)
            key.append((1, lo, v))
        else:
            key.append((0, 0.0, v))
    return key


SHORT = {"female": "F", "male": "M", "white": "W", "non-white": "nW", "african-american": "AA", "other": "oth"}


def short_cell(cell):
    """Short legend label of a cell, e.g. Female|African-American|25-45 -> F, AA, 25-45."""
    return ", ".join(SHORT.get(v.lower(), v) for v in cell.split("|"))


def encode(frames, ds, cols):
    """Standardised numeric columns and one-hot categorical columns, scaled so that every column has the same
    total weight (one-hot blocks are divided by sqrt(2), as a binary indicator pair has variance 1/2 each)."""
    allf = pd.concat(frames, ignore_index=True)
    num = [c for c in cols if c in ds.numeric]
    cat = [c for c in cols if c not in ds.numeric]
    parts = []
    if num:
        x = allf[num].astype(float)
        ref = frames[0][num].astype(float)
        parts.append(((x - ref.mean()) / ref.std().replace(0, 1)).to_numpy())
    if cat:
        parts.append(pd.get_dummies(allf[cat].astype(str)).to_numpy(dtype=float) / np.sqrt(2))
    X = np.hstack(parts)
    out, i = [], 0
    for f in frames:
        out.append(X[i:i + len(f)])
        i += len(f)
    return out


def cell_auc(X, cells, seed):
    """Macro one-vs-rest AUC of predicting the cell; also valid when a generator produced only two cells."""
    y = LabelEncoder().fit_transform(cells)
    counts = np.bincount(y)
    if len(counts) < 2 or counts.min() < 2:
        keep = np.isin(y, np.where(counts >= 2)[0])
        X, y = X[keep], LabelEncoder().fit_transform(y[keep])
        counts = np.bincount(y)
        if len(counts) < 2:
            return float("nan")
    k = min(5, counts.min())
    p = cross_val_predict(LogisticRegression(max_iter=3000, C=1.0), X, y,
                          cv=StratifiedKFold(k, shuffle=True, random_state=seed), method="predict_proba")
    if p.shape[1] == 2:
        return float(roc_auc_score(y, p[:, 1]))
    return float(roc_auc_score(y, p, multi_class="ovr", average="macro"))

METHODS = [("CTGAN", "CTGAN"), ("TabDDPM", "TabDDPM"), ("GReaT", "GReaT"), ("Curated LLM", "CLLM"),
           ("TabGen-ICL", "TabGen-ICL"), ("TabFairGAN", "TabFairGAN"), ("SENNA", "SENNA"),
           ("TRISTANA-Q", "TRISTANA-Q-v5/eps0.0"), ("TRISTANA-D", "TRISTANA-D-v5/eps0.0")]
TEXTWIDTH = 5.15


def prepare(frame, ds, cols):
    f = frame.copy()
    for c in ds.protected + [c for c in cols if c not in ds.numeric]:
        f[c] = norm_cat(f[c])
    for c in [c for c in cols if c in ds.numeric]:
        f[c] = pd.to_numeric(f[c], errors="coerce")
    return f


def main():
    Path("figures").mkdir(exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["adult", "acs_income", "compas", "german", "credit_scoring"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    cfg = load_config("config.yaml")
    out_json = Path("results/tsne_all_cell_auc.json")
    report = json.loads(out_json.read_text()) if out_json.exists() else {}
    for d in a.datasets:
        ds = load_dataset(d, cfg)
        train, _ = split(ds, a.seed, cfg["experiment"]["test_size"])
        cols = ds.resolving + ds.features
        real = prepare(train.sample(min(a.n, len(train)), random_state=a.seed).reset_index(drop=True), ds, cols)
        domain = set(ds.cells(real).unique()) | set(ds.cells(prepare(train, ds, cols)).unique())
        frames, names = [real], ["Real data"]
        for name, folder in METHODS:
            p = Path("outputs") / d / folder / f"seed{a.seed}.csv"
            if not p.exists():
                continue
            s = prepare(pd.read_csv(p), ds, cols)
            s = s[ds.cells(s).isin(domain)]
            s = s.sample(min(a.n, len(s)), random_state=a.seed).reset_index(drop=True)
            frames.append(s)
            names.append(name)
        med = real[[c for c in cols if c in ds.numeric]].median()
        frames = [f.fillna(med) for f in frames]
        Xs = encode(frames, ds, cols)
        emb = TSNE(2, perplexity=30, init="pca", random_state=a.seed, n_jobs=a.jobs).fit_transform(np.vstack(Xs))
        E, i = [], 0
        for x in Xs:
            E.append(emb[i:i + len(x)])
            i += len(x)
        order = sorted(domain, key=cell_key)
        pal = PAL12 if len(order) == 12 else PAL4 if len(order) == 4 else plt.cm.tab20.colors
        cmap = {c: pal[j % len(pal)] for j, c in enumerate(order)}
        leg_h = 0.5 if len(order) > 6 else 0.36   # inches reserved below the panels for the cell legend
        fig_h = 2.55 + leg_h
        fig, axes = plt.subplots(2, 5, figsize=(TEXTWIDTH, fig_h))
        rng = np.random.default_rng(a.seed)
        report[d] = {}
        for ax, f, e, x, nm in zip(axes.ravel(), frames, E, Xs, names):
            if nm != "Real data":
                ax.scatter(E[0][:, 0], E[0][:, 1], s=1.2, c="#dcdcd8", linewidths=0, rasterized=True, zorder=1)
            cells = ds.cells(f).to_numpy()
            perm = rng.permutation(len(e))
            ax.scatter(e[perm, 0], e[perm, 1], s=1.6, c=[cmap[c] for c in cells[perm]], linewidths=0, alpha=0.85,
                       rasterized=True, zorder=2)
            auc = cell_auc(x, cells, a.seed)
            report[d][nm] = round(auc, 3)
            ax.set_title(nm, fontsize=6.8, pad=2)
            ax.text(0.03, 0.03, f"cell AUC {auc:.2f}", transform=ax.transAxes, fontsize=5.6, va="bottom",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=3)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#bdbcb6")
                sp.set_linewidth(0.5)
        for ax in axes.ravel()[len(frames):]:
            ax.axis("off")
        handles = [plt.Line2D([], [], ls="", marker="o", ms=3, color=cmap[c], label=short_cell(c)) for c in order]
        fig.legend(handles=handles, loc="lower center", ncol=min(len(order), 6), fontsize=5.8, frameon=False,
                   handletextpad=0.1, columnspacing=0.8, bbox_to_anchor=(0.5, 0.0), borderaxespad=0.0,
                   title=" × ".join(ds.protected), title_fontsize=6)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=(leg_h + 0.04) / fig_h, wspace=0.05,
                            hspace=0.22)
        fig.savefig(f"figures/tsne_{d}.pdf", bbox_inches="tight", dpi=300)
        fig.savefig(f"figures/tsne_{d}.png", bbox_inches="tight", dpi=300)
        plt.close(fig)
        print(d, report[d], flush=True)
        out_json.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
