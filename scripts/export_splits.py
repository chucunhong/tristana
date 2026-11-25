"""Write the train/test splits used by TRISTANA so that baselines are trained on exactly the same data.

  python scripts/export_splits.py --dataset adult
  -> data/splits/adult/seed0_train.csv, seed0_test.csv, ...
Baselines must write their synthetic data to outputs/<dataset>/<METHOD>/seed<s>.csv
(same columns, label as in the raw file or as 0/1), then run scripts/eval_external.py.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tristana.data import load_config, load_dataset, split  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--config", default="config.yaml")
args = ap.parse_args()
cfg = load_config(args.config)
ds = load_dataset(args.dataset, cfg)
out = Path("data/splits") / args.dataset
out.mkdir(parents=True, exist_ok=True)
for seed in cfg["experiment"]["seeds"]:
    tr, te = split(ds, seed, cfg["experiment"]["test_size"])
    tr.to_csv(out / f"seed{seed}_train.csv", index=False)
    te.to_csv(out / f"seed{seed}_test.csv", index=False)
    print(f"seed {seed}: {len(tr)} train / {len(te)} test")
