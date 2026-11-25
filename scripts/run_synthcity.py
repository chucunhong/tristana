"""TabDDPM and DECAF baselines with synthcity, trained on the TRISTANA split of each seed.

synthcity has pinned dependencies, so this script runs in the separate environment .venv_sc and only writes
the synthetic data; evaluation uses the main environment and the same evaluate_run as every other method:

  .venv_sc/Scripts/python scripts/run_synthcity.py --method TabDDPM --dataset german --seeds 0
  python scripts/eval_external.py --dataset german --method TabDDPM --dir outputs/german/TabDDPM --seeds 0

Configuration (also stated in the paper):
  TabDDPM  synthcity plugin "ddpm" (Kotelnikov et al. 2023) with its default architecture and schedule
           (MLP denoiser, 1,000 diffusion steps, batch 1,024), label as classification target, 1,000 epochs
           capped at about 6,000 gradient steps (1,000 epochs on German, COMPAS and Credit scoring, about 190 and
           150 epochs on Adult and ACS Income) to fit the CPU budget.
  DECAF    synthcity plugin "decaf" (van Breugel et al. 2021) with its default training. The DAG is the plan of
           TRISTANA-Q for the same seed (key "parents"), so that both methods use the same graph. At generation every
           edge leaving a protected attribute is removed (DECAF-DP, demographic parity variant).
           NOT REPORTED: on German credit seed 0 the debiasing generator returned a constant for every node with a
           parent in the DAG (label always 1, purpose and installment rate a single value), with and without removed
           edges, with batch 500 and 64, and with categories coded as continuous values, while its baseline GAN
           was not degenerate. DECAF is therefore excluded.
  Both     categorical columns are integer-coded before fitting and mapped back after rounding to the nearest
           valid code; training sets above 20,000 records are subsampled to 40,000 records, as for CTGAN.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tristana.data import load_config, load_dataset  # noqa: E402


def encode(df, ds):
    codes, out = {}, df.copy()
    for c in df.columns:
        if c in ds.numeric or c == ds.label:
            out[c] = df[c].astype(float) if c != ds.label else df[c].astype(int)
            continue
        cats = sorted(df[c].astype(str).unique())
        codes[c] = cats
        out[c] = df[c].astype(str).map({v: i for i, v in enumerate(cats)}).astype(int)
    return out, codes


def decode(syn, codes, ds, train):
    out = syn.copy()
    for c, cats in codes.items():
        v = np.clip(np.round(pd.to_numeric(out[c], errors="coerce").fillna(0).to_numpy()), 0, len(cats) - 1).astype(int)
        out[c] = [cats[i] for i in v]
    for c in ds.numeric:
        if c in out:
            lo, hi = train[c].min(), train[c].max()
            out[c] = pd.to_numeric(out[c], errors="coerce").clip(lo, hi)
            if np.all(np.mod(train[c], 1) == 0):
                out[c] = out[c].round()
    out[ds.label] = pd.to_numeric(out[ds.label], errors="coerce").fillna(0).round().clip(0, 1).astype(int)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["TabDDPM", "DECAF"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--n-syn", type=int, default=3000)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--eval-python", help="python of the main environment; evaluates each seed after generation")
    a = ap.parse_args()
    from synthcity.plugins import Plugins
    from synthcity.plugins.core.dataloader import GenericDataLoader
    from synthcity.utils.reproducibility import enable_reproducible_results
    cfg = load_config(a.config)
    ds = load_dataset(a.dataset, cfg)
    cols = ds.protected + ds.resolving + ds.features + ds.outcome + [ds.label]
    for seed in a.seeds:
        out_f = Path("outputs") / a.dataset / a.method / f"seed{seed}.csv"
        if out_f.exists():
            evaluate(a, seed)
            continue
        enable_reproducible_results(seed)
        train = pd.read_csv(f"data/splits/{a.dataset}/seed{seed}_train.csv")
        for c in cols:
            if c not in ds.numeric and c != ds.label:
                train[c] = train[c].map(lambda v: str(int(v)) if isinstance(v, float) and v.is_integer() else str(v).strip())
        data = train[cols]
        if len(data) > 20000:
            data = data.sample(min(len(data), 40000), random_state=seed)
        enc, codes = encode(data, ds)
        t0 = time.time()
        meta = {"train_rows": len(enc)}
        if a.method == "TabDDPM":
            n_iter = int(min(1000, max(100, 6000 // int(np.ceil(len(enc) / 1024)))))
            meta["epochs"] = n_iter
            m = Plugins().get("ddpm", is_classification=True, n_iter=n_iter, random_state=seed)
            m.fit(GenericDataLoader(enc, target_column=ds.label))
            syn = m.generate(count=a.n_syn).dataframe()
        else:
            plan = json.loads((Path("results") / a.dataset / "TRISTANA-Q" / f"plan_Q_seed{seed}.json").read_text())
            dag = [(p, c) for c, ps in plan["parents"].items() for p in ps if p in cols and c in cols]
            biased = {}
            for p, c in dag:
                if p in ds.protected:
                    biased.setdefault(p, []).append(c)
            meta.update({"dag_edges": len(dag), "removed_edges": sum(len(v) for v in biased.values())})
            # batch size at most a tenth of the training set, so that small sets get enough updates
            bs = int(min(500, max(64, len(enc) // 10)))
            meta["batch_size"] = bs
            m = Plugins().get("decaf", struct_learning_enabled=False, batch_size=bs, random_state=seed)
            m.fit(GenericDataLoader(enc), dag=dag)
            syn = m.generate(count=a.n_syn, biased_edges=biased).dataframe()
        syn = decode(syn[cols], codes, ds, train)
        meta["seconds"] = round(time.time() - t0, 1)
        out_f.parent.mkdir(parents=True, exist_ok=True)
        syn.to_csv(out_f, index=False)
        out_f.with_suffix(".meta.json").write_text(json.dumps(meta))
        print(f"[{a.method} {a.dataset} seed {seed}] {len(syn)} rows in {meta['seconds']:.0f}s", flush=True)
        evaluate(a, seed)


def evaluate(a, seed):
    import subprocess
    if a.eval_python and not (Path("results") / a.dataset / a.method / f"seed{seed}.json").exists():
        subprocess.run([a.eval_python, "scripts/eval_external.py", "--dataset", a.dataset, "--method", a.method,
                        "--dir", f"outputs/{a.dataset}/{a.method}", "--seeds", str(seed)], check=True)


if __name__ == "__main__":
    main()
