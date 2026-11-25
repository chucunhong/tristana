"""Baselines trained on exactly the TRISTANA training split of each seed and evaluated with the same code.

  python scripts/run_baseline.py --method CTGAN --dataset german --seeds 0 1 2
  methods: CTGAN, TabFairGAN, GReaT, CLLM, TabGen-ICL
  -> outputs/<dataset>/<method>/seed<s>.csv, results/<dataset>/<method>/seed<s>.json

All methods produce --n-syn records (default 3000, the size used for TRISTANA). Implementation notes, also stated
in the paper:
  CTGAN       ctgan package, 300 epochs (100 on training sets above 20,000 records, which are subsampled to
              40,000 records).
  TabFairGAN  tabfairgan package (Rajabi and Garibay 2022). It supports one binary protected attribute; we use
              the protected attribute with the largest gap in positive rates on the training data, binarised as
              its group with the lowest positive rate against all others, desired outcome Y = 1.
  GReaT       be_great with distilgpt2. Training is limited to 5,000 records and about 1,000 steps of 16 rows (GTX 1650 GPU).
  CLLM        our reimplementation of Seedat et al. (2024) with the TRISTANA client and backbone: whole records
              generated from 20 random real exemplars per call, then data-centric curation that removes records
              whose label an XGBoost model trained on real data finds hard (mean confidence in the generated
              label below 0.2 over the boosting checkpoints).
  TabGen-ICL  our reimplementation of Fang et al. (2025): whole records generated in rounds, where the
              exemplars of the next round are drawn among the real records that the current synthetic set
              covers worst (largest distance to their nearest synthetic record).
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tristana.data import load_config, load_dataset, norm_cat, split  # noqa: E402
from tristana.pipeline import evaluate_run, save_json  # noqa: E402

ROW_PROMPT = """Dataset: {description}

Columns, with descriptions and allowed values:
{columns}

### EXAMPLES
Real records of this table:
{examples}

### TASK
Generate {n} new records of this table. They must follow the same relations between the columns, including the
relation between the label and the other columns, and be realistic and diverse. Do not copy the examples.
Answer with JSON only: {{"rows": [{{"<column>": <value>, ...}}, ...]}} with every column in every record."""


def all_cols(ds):
    return ds.protected + ds.resolving + ds.features + [ds.label] + ds.outcome


def finish(ds, syn):
    syn = syn[all_cols(ds)].copy()
    for c in all_cols(ds):
        if c == ds.label:
            syn[c] = pd.to_numeric(syn[c], errors="coerce").fillna(0).round().clip(0, 1).astype(int)
        elif c in ds.numeric:
            syn[c] = pd.to_numeric(syn[c], errors="coerce")
        else:
            syn[c] = norm_cat(syn[c])
    return syn.dropna().reset_index(drop=True)


# ------------------------------------------------------------------------------------------------- deep models
def run_ctgan(ds, train, n, seed):
    import torch
    from ctgan import CTGAN
    torch.manual_seed(seed)
    data = train[all_cols(ds)].copy()
    epochs = 300
    if len(data) > 20000:
        data, epochs = data.sample(min(len(data), 40000), random_state=seed), 100
    disc = [c for c in data.columns if c not in ds.numeric or c == ds.label]
    for c in disc:
        data[c] = data[c].astype(str)
    m = CTGAN(epochs=epochs, verbose=False)
    m.fit(data, discrete_columns=disc)
    return m.sample(n), {"epochs": epochs, "train_rows": len(data)}


def fairest_attribute(ds, train):
    best = None
    for a in ds.protected:
        rates = train.groupby(train[a].astype(str))[ds.label].mean()
        gap = rates.max() - rates.min()
        if best is None or gap > best[0]:
            best = (gap, a, rates.idxmin())
    return best[1], best[2]


def run_tabfairgan(ds, train, n, seed):
    import torch
    from tabfairgan import TFG
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = train[all_cols(ds)].copy()
    if len(data) > 20000:
        data = data.sample(40000 if len(data) > 40000 else len(data), random_state=seed)
    a, under = fairest_attribute(ds, data)
    data["_S"] = np.where(data[a].astype(str) == under, "under", "other")
    data[ds.label] = data[ds.label].astype(int).astype(str)
    for c in data.columns:
        if c not in ds.numeric or c == ds.label:
            data[c] = data[c].astype(str)
    epochs = 200 if len(data) <= 20000 else 60
    fair = {"fair_epochs": max(1, epochs // 7), "lamda": 0.5, "S": "_S", "Y": ds.label,
            "S_under": "under", "Y_desire": "1"}
    tfg = TFG(df=data, epochs=epochs, batch_size=256, device="cpu", fairness_config=fair)
    tfg.train()
    syn = tfg.generate_fake_df(num_rows=n).drop(columns=["_S"], errors="ignore")
    return syn, {"attribute": a, "underprivileged": under, "epochs": epochs, "train_rows": len(data)}


def run_great(ds, train, n, seed):
    from be_great import GReaT
    data = train[all_cols(ds)].copy()
    if len(data) > 5000:
        data = data.sample(5000, random_state=seed)
    epochs = int(max(3, min(50, round(1000 * 16 / len(data)))))  # about 1,000 steps of 16 rows
    import torch
    # effective batch 16 as batch 4 x 4 accumulation steps, so that long rows fit a 4 GB GPU
    # checkpoints every 100 steps and a saved final model let a run resume after a GPU reset of the driver
    exp = Path(f"cache/great/{ds.name}_seed{seed}")
    final = exp / "final"
    if (final / "config.json").exists():
        m = GReaT.load_from_dir(str(final))
    else:
        m = GReaT(llm="distilgpt2", batch_size=4, epochs=epochs, save_steps=100, save_total_limit=1,
                  logging_steps=10 ** 9, experiment_dir=str(exp), gradient_accumulation_steps=4,
                  fp16=torch.cuda.is_available())
        has_ckpt = exp.exists() and any(p.name.startswith("checkpoint-") for p in exp.iterdir())
        m.fit(data.reset_index(drop=True), resume_from_checkpoint=bool(has_ckpt))
        m.save(str(final))
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    # k is the number of sequences sampled per batch; 50 fits a 4 GB GPU
    syn = m.sample(n_samples=n, k=50, max_length=400, device="cuda" if torch.cuda.is_available() else "cpu")
    if len(syn) < n:
        raise RuntimeError(f"GReaT returned {len(syn)} of {n} records")
    return syn, {"epochs": epochs, "train_rows": len(data)}


# ------------------------------------------------------------------------------------------------- LLM baselines
class RowGen:
    """Whole-record ICL generation with the TRISTANA client (same backbone, cache and JSON mode)."""

    def __init__(self, ds, train, cfg, model_key, seed, tag):
        from tristana.pipeline import get_client
        from tristana.synth import ColumnSpec
        self.ds, self.cfg, self.seed, self.tag = ds, cfg, seed, tag
        self.client = get_client(model_key, cfg, False, seed)
        self.specs = {c: ColumnSpec(ds, train, c) for c in all_cols(ds)}
        self.columns = "\n".join(f"- {c}: {self.specs[c].info}" for c in all_cols(ds))
        self.train = train[all_cols(ds)].reset_index(drop=True)
        self.invalid = 0

    def call(self, ex_idx, n, key):
        ex = self.train.iloc[ex_idx]
        examples = "\n".join(json.dumps({c: (int(v) if c == self.ds.label else
                                             (float(v) if c in self.ds.numeric else str(v)))
                                         for c, v in r.items()}, ensure_ascii=False) for _, r in ex.iterrows())
        prompt = ROW_PROMPT.format(description=self.ds.description, columns=self.columns, examples=examples, n=n)
        msgs = [{"role": "system", "content": "You generate realistic records of a synthetic table. Answer with JSON only."},
                {"role": "user", "content": prompt}]
        from tristana.llm import extract_json
        try:
            txt = self.client.complete(msgs, self.cfg["llm"]["temperature_gen"], self.cfg["llm"].get("top_p_gen"),
                                       key=f"{self.tag}|{key}", max_tokens=8000)
            obj = extract_json(txt)
            rows = obj.get("rows", []) if isinstance(obj, dict) else obj
        except Exception:
            return []
        out = []
        for r in rows if isinstance(rows, list) else []:
            if not isinstance(r, dict):
                continue
            v = {c: self.specs[c].validate(r.get(c)) for c in all_cols(self.ds)}
            if any(x is None for x in v.values()):
                self.invalid += 1
                continue
            out.append(v)
        return out

    def batch(self, plans):
        with ThreadPoolExecutor(self.cfg["llm"].get("max_workers", 3)) as ex:
            res = list(ex.map(lambda p: self.call(*p), plans))
        return [r for rs in res for r in rs]


def curate_cllm(ds, train, syn, seed, thresh=0.2):
    """Data-centric curation: confidence of an XGBoost model trained on real data in the generated label,
    averaged over boosting checkpoints; records with mean confidence below thresh are removed."""
    from tristana.evaluate import encode_pair, make_classifier
    feats = ds.protected + ds.resolving + ds.features
    Xa, Xb = encode_pair(train, syn, feats, ds.numeric)
    m = make_classifier("xgb", seed).fit(Xa, train[ds.label].astype(int).to_numpy())
    n_trees = m.get_booster().num_boosted_rounds()
    y = syn[ds.label].astype(int).to_numpy()
    conf = []
    for k in np.linspace(max(1, n_trees // 10), n_trees, 10).astype(int):
        p = m.predict_proba(Xb, iteration_range=(0, int(k)))[:, 1]
        conf.append(np.where(y == 1, p, 1 - p))
    conf = np.mean(conf, axis=0)
    return syn[conf >= thresh].reset_index(drop=True), float((conf < thresh).mean())


def run_cllm(ds, train, n, seed, cfg, model_key):
    g = RowGen(ds, train, cfg, model_key, seed, f"CLLM|{ds.name}|seed{seed}")
    rng = np.random.default_rng(seed)
    rows, rnd, removed = [], 0, []
    while len(rows) < n and rnd < 6:
        need = int((n - len(rows)) * 1.3) + 20
        plans = [(rng.choice(len(g.train), 20, replace=False), 20, f"r{rnd}b{b}") for b in range(-(-need // 20))]
        new = pd.DataFrame(g.batch(plans))
        if len(new):
            new, frac = curate_cllm(ds, train, finish(ds, new), seed)
            removed.append(frac)
            rows += new.to_dict("records")
        rnd += 1
    syn = pd.DataFrame(rows).head(n)
    return syn, {"rounds": rnd, "curated_share": float(np.mean(removed)) if removed else None,
                 "invalid_rows": g.invalid, "usage": g.client.usage}


def run_tabgen(ds, train, n, seed, cfg, model_key, per_round=300):
    from sklearn.neighbors import NearestNeighbors
    from tristana.evaluate import encode_pair
    g = RowGen(ds, train, cfg, model_key, seed, f"TabGenICL|{ds.name}|seed{seed}")
    rng = np.random.default_rng(seed)
    feats = all_cols(ds)
    pool = g.train if len(g.train) <= 20000 else g.train.sample(20000, random_state=seed)
    pool_idx = np.asarray(pool.index)
    pool = pool.reset_index(drop=True)
    weights = np.full(len(pool), 1.0 / len(pool))
    rows, rnd = [], 0
    while len(rows) < n and rnd < 40:
        plans = [(pool_idx[rng.choice(len(pool), 20, replace=False, p=weights)], 20, f"r{rnd}b{b}")
                 for b in range(per_round // 20)]
        new = g.batch(plans)
        rows += new
        rnd += 1
        if len(rows) >= 20:  # residual: real records far from every synthetic record are shown next
            syn = finish(ds, pd.DataFrame(rows))
            Xa, Xb = encode_pair(pool.assign(**{ds.label: pool[ds.label].astype(int)}), syn, feats, ds.numeric)
            mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
            d = NearestNeighbors(n_neighbors=1).fit((Xb - mu) / sd).kneighbors((Xa - mu) / sd)[0][:, 0]
            w = d ** 2 + 1e-12
            weights = w / w.sum()
    syn = pd.DataFrame(rows).head(n)
    return syn, {"rounds": rnd, "invalid_rows": g.invalid, "usage": g.client.usage}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["CTGAN", "TabFairGAN", "GReaT", "CLLM", "TabGen-ICL"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--n-syn", type=int, default=3000)
    ap.add_argument("--model", default="Q", help="backbone of the LLM baselines")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    e = cfg["experiment"]
    ds = load_dataset(a.dataset, cfg)
    for seed in (a.seeds if a.seeds is not None else e["seeds"]):
        out = Path("outputs") / a.dataset / a.method / f"seed{seed}.csv"
        res_f = Path("results") / a.dataset / a.method / f"seed{seed}.json"
        if res_f.exists():
            continue
        train, test = split(ds, seed, e["test_size"])
        t0 = time.time()
        if a.method == "CTGAN":
            syn, meta = run_ctgan(ds, train, a.n_syn, seed)
        elif a.method == "TabFairGAN":
            syn, meta = run_tabfairgan(ds, train, a.n_syn, seed)
        elif a.method == "GReaT":
            syn, meta = run_great(ds, train, a.n_syn, seed)
        elif a.method == "CLLM":
            syn, meta = run_cllm(ds, train, a.n_syn, seed, cfg, a.model)
        else:
            syn, meta = run_tabgen(ds, train, a.n_syn, seed, cfg, a.model)
        syn = finish(ds, syn)
        meta.update({"seconds": round(time.time() - t0, 1), "rows": len(syn)})
        out.parent.mkdir(parents=True, exist_ok=True)
        syn.to_csv(out, index=False)
        res = evaluate_run(ds, train, test, syn, cfg, seed, extra=meta)
        save_json(res, res_f)
        x = res["classifiers"]["raw|xgb"]
        print(f"[{a.method} {a.dataset} seed {seed}] rows {len(syn)} AUC {x['AUC']:.3f} "
              f"SP-all {x['SP[' + 'x'.join(ds.protected) + ']']:.3f} ({meta['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
