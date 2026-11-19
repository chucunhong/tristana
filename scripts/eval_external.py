"""Evaluate synthetic data produced by another method (baselines) or the original training data.

The CSV of seed s must have been generated from the training split of seed s produced by
ashe_exp.data.split (70/30, stratified by label and cell), with the same column names.

  python scripts/eval_external.py --dataset adult --method Original
  python scripts/eval_external.py --dataset adult --method CTGAN --dir outputs/adult/CTGAN
      (expects outputs/adult/CTGAN/seed0.csv, seed1.csv, ...)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from ashe_exp.data import load_config, load_dataset, norm_cat, split  # noqa: E402
from ashe_exp.pipeline import evaluate_run, save_json  # noqa: E402


def read_syn(path, ds):
    syn = pd.read_csv(path)
    for c in ds.protected + ds.resolving + ds.features + ds.outcome:
        if c in syn and c not in ds.numeric:
            syn[c] = norm_cat(syn[c])
    syn[ds.label] = pd.to_numeric(syn[ds.label], errors="coerce").fillna(0).astype(int)
    return syn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--dir")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = load_dataset(args.dataset, cfg)
    for seed in (args.seeds if args.seeds is not None else cfg["experiment"]["seeds"]):
        train, test = split(ds, seed, cfg["experiment"]["test_size"])
        if args.method == "Original":
            syn = train
        else:
            syn = read_syn(Path(args.dir) / f"seed{seed}.csv", ds)
        mf = Path(args.dir or ".") / f"seed{seed}.meta.json"
        res = evaluate_run(ds, train, test, syn, cfg, seed,
                           extra=__import__("json").loads(mf.read_text()) if args.dir and mf.exists() else None)
        save_json(res, Path("results") / args.dataset / args.method / f"seed{seed}.json")
        x = res["classifiers"]["raw|xgb"]
        print(f"[{args.method} seed {seed}] XGB AUC {x['AUC']:.3f}  SP-all {x['SP[' + 'x'.join(ds.protected) + ']']:.3f}")


if __name__ == "__main__":
    main()
