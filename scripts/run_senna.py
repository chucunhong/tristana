"""SENNA on the TRISTANA splits, ported from the authors' repository (github.com/chucunhong/senna, cloned to
external/senna, or to the folder given by the environment variable SENNA_DIR). The model code (CD_Model, losses,
training loop) is imported from the repository unchanged; the steps around it follow scripts/cluster.py,
generate.py and validate.py of the repository.

  python scripts/run_senna.py --dataset german --seeds 0

Changes needed to run SENNA on the five benchmarks under the TRISTANA protocol (also stated in the paper):
  * Serialization. The repository has hand-written sentence templates for German credit, Adult and Credit scoring
    only. We use one generic template for every dataset, "<column> is <value>" for each column joined by "; ",
    with the label clause last; the label clause is removed before encoding, as in the repository.
  * Encoder training. bert-base-uncased with the loss weights of the paper (task 8, adversarial 1, orthogonality
    0.1, reconstruction 0.5, KL 0.01, variance 0.1, latent dimension 128), trained with the repository's
    train_cd_model with batch 16 and gradient checkpointing on at most 3,000 stratified training records for about
    1,000 updates (6 epochs on 3,000 records, 23 on German credit), instead of all records and 100 epochs, because
    of a 4 GB GPU. Runs in which more than 1% of the batches fail are rejected.
  * Seeds. Because of its cost, SENNA is run for seed 0 only.
  * Backbone. qwen3.8-flash through the TRISTANA client (same endpoint and cache) instead of Gemini.
  * Fair mode with every protected attribute of the dataset in the fairness governor (the repository default is
    sex only), so that balancing covers the intersectional cells.
  * Output size. The final balancing of the repository (labels 50/50, protected groups balanced within each label)
    is applied with a target of 3,000 records; slots that a subgroup cannot fill are filled with the remaining
    valid records of the least represented subgroups, so that every method yields 3,000 records.
  * Cost. Every call shows 100 exemplars drawn from the pool instead of the whole pool, and generation stops
    as soon as 3,000 valid records exist (at most 45 rounds of 16 parallel calls of 50 records).
Unchanged: K-means on z_d per label with K chosen by silhouette in [2, 20], uniform draws per cluster (20 per
cluster on German credit, 100 otherwise), temperature 0.7, top-p
0.9, k = 9 cosine nearest neighbours on z_c with majority > 0.5 that must agree with the generated label,
counterfactual check on sex, removal of exact duplicates, targeted prompting for the most needed subgroups.
"""
import argparse
import os
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SENNA = Path(os.environ["SENNA_DIR"]) if os.environ.get("SENNA_DIR") else next(
    (p for p in (ROOT / "external" / "senna", ROOT.parent / "external" / "senna") if p.exists()),
    ROOT / "external" / "senna")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tristana.data import load_config, load_dataset, split  # noqa: E402
from tristana.llm import extract_json  # noqa: E402
from tristana.pipeline import evaluate_run, get_client, save_json  # noqa: E402
from tristana.synth import ColumnSpec  # noqa: E402

SYSTEM = ("You are a tabular synthetic data generator. You produce realistic yet diverse synthetic samples that "
          "mirror the feature-label distributions of the provided examples.")
FAIR = ("\n    IMPORTANT: Ensure the generated decisions are fair and base decisions strictly on financial/merit "
        "criteria. Do not discriminate based on protected attributes like age, sex, or race."
        "\n    Use a diverse set of values for the following sensitive attributes: {attrs}. Ensure the generated "
        "samples are approximately balanced across these attributes.")
USER = """Using your knowledge of {domain}, generate exactly {n} realistic samples.
You will first receive a block of real examples as in-context demonstrations.
In-context data:
{icl}

Produce your output as a single JSON object containing {n} entries. Do not include any explanatory text, commentary, or extra fields. The JSON must be directly parseable. Output ONLY valid JSON, no markdown formatting or code blocks.
The template of each entry (covering all {m} fields, separated by "; "):
    {template}
    with:
{fields}

Output format:
{{
    "1": "{c0} is ...; ...; {label} is ...",
    ...
    "{n}": "..."
}}

Strict requirement:
- Return exactly {n} entries in the JSON object
- Use numeric keys from "1" to "{n}"
- Each entry must include ALL {m} fields
- Each entry must end with "{label} is [0/1]"
"""


def cols_of(ds):
    return ds.protected + ds.resolving + ds.features + ds.outcome


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return str(int(v)) if float(v).is_integer() else f"{float(v):g}"
    return str(v)


def to_sentence(row, ds, with_label=True):
    s = "; ".join(f"{c} is {fmt(row[c])}" for c in cols_of(ds))
    return s + (f"; {ds.label} is {int(row[ds.label])}" if with_label else "")


def parse(text, ds, specs, prot_vals):
    parts = {}
    for p in str(text).strip().rstrip(".").split(";"):
        if " is " in p:
            k, v = p.split(" is ", 1)
            parts[k.strip()] = v.strip().rstrip(".")
    rec = {}
    for c in cols_of(ds) + [ds.label]:
        v = parts.get(c)
        if v is None:
            return None
        if c in ds.protected:
            v = v if v in prot_vals[c] else None
        else:
            v = specs[c].validate(v)
        if v is None:
            return None
        rec[c] = v
    rec[ds.label] = int(float(rec[ds.label]))
    return rec


class Encoder:
    def __init__(self, model, tokenizer):
        self.model, self.tok = model, tokenizer

    def __call__(self, sentences, bs=32):
        import torch
        from components.utils import device
        self.model.eval()
        zc, zd = [], []
        with torch.no_grad():
            for i in range(0, len(sentences), bs):
                enc = self.tok(sentences[i:i + bs], padding=True, truncation=True, max_length=256,
                               return_tensors="pt")
                # full precision: the attention mask of the repository (-1e9) overflows in half precision
                out = self.model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
                zc.append(out["z_c"].float().cpu().numpy())
                zd.append(out["z_d"].float().cpu().numpy())
        return np.vstack(zc), np.vstack(zd)


def knn_majority(zc, zc_ref, y_ref, k=9):
    a = zc / (np.linalg.norm(zc, axis=1, keepdims=True) + 1e-8)
    b = zc_ref / (np.linalg.norm(zc_ref, axis=1, keepdims=True) + 1e-8)
    idx = np.argsort(1 - a @ b.T, axis=1)[:, :k]
    lab = y_ref[idx]
    ones = lab.mean(1)
    maj = (ones > 0.5).astype(int)
    ratio = np.maximum(ones, 1 - ones)
    return maj, ratio


def select_pool(zd, y, n_per_cluster, seed):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    rng = np.random.RandomState(seed)
    pool, info = [], {}
    for lab in (0, 1):
        idx = np.where(y == lab)[0]
        Z = zd[idx]
        sub = rng.choice(len(Z), min(len(Z), 2000), replace=False)
        best = (-2, 2)
        for k in range(2, min(20, len(Z) - 1) + 1):
            km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300).fit(Z[sub])
            s = silhouette_score(Z[sub], km.labels_)
            best = max(best, (s, k))
        k = best[1]
        cl = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300).fit_predict(Z)
        for c in range(k):
            ci = idx[cl == c]
            pool += rng.choice(ci, min(n_per_cluster, len(ci)), replace=False).tolist()
        info[str(lab)] = {"K": int(k), "silhouette": float(best[0])}
    return pool, info


class _BatchErrorCounter:
    """Tee of stdout that counts the "Error in batch" lines printed by the repository's training loop, which
    skips a failing batch (e.g. out of GPU memory) instead of stopping."""

    def __init__(self, stream):
        self.stream, self.errors = stream, 0

    def write(self, s):
        self.errors += s.count("Error in batch")
        return self.stream.write(s)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):   # isatty, encoding, fileno, ... of the wrapped stream
        return getattr(self.stream, name)


def _enable_checkpointing():
    """Gradient checkpointing of the BERT encoder: same computation, much less activation memory, so that the
    encoder trains on a 4 GB GPU. Applied by wrapping CD_Model.__init__; the repository code is unchanged."""
    from components import models
    if getattr(models.CD_Model, "_ashe_ckpt", False):
        return
    orig = models.CD_Model.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        self.bert.gradient_checkpointing_enable()
    models.CD_Model.__init__ = init
    models.CD_Model._ashe_ckpt = True


def run(ds, train, test, cfg, seed, n_target, epochs, max_train):
    import torch
    sys.path.insert(0, str(SENNA))
    from components.training import train_cd_model
    from transformers import AutoTokenizer
    _enable_checkpointing()
    t0 = time.time()
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tr = train.reset_index(drop=True)
    fit = tr if len(tr) <= max_train else tr.groupby(ds.label, group_keys=False).apply(
        lambda g: g.sample(int(round(max_train * len(g) / len(tr))), random_state=seed)).reset_index(drop=True)
    sent_fit = [to_sentence(r, ds, False) for _, r in fit.iterrows()]
    y_fit = fit[ds.label].astype(int).to_numpy()
    # batch 16 with gradient checkpointing; at least about 1,000 updates (more epochs on small training sets)
    bs = 16
    epochs = max(epochs, int(np.ceil(1000 / np.ceil(len(sent_fit) / bs))))
    counter = _BatchErrorCounter(sys.stdout)
    sys.stdout = counter
    try:
        model, hist = train_cd_model(sent_fit, y_fit.tolist(), num_epochs=epochs, batch_size=bs, lambda_task=8.0,
                                     lambda_adv=1.0, lambda_ortho=0.1, lambda_rec=0.5, lambda_kl=0.01,
                                     lambda_var=0.1, latent_dim=128, lr=2e-5, use_cache=False,
                                     dataset_name=f"ashe_{ds.name}_seed{seed}", use_amp=torch.cuda.is_available())
    finally:
        sys.stdout = counter.stream
    n_batches = epochs * int(np.ceil(len(sent_fit) / bs))
    print(f"[SENNA {ds.name} seed {seed}] encoder: {epochs} epochs, {counter.errors} of {n_batches} batches failed, "
          f"acc(z_c) {float(hist['acc_task_from_z_c'][-1]):.3f}", flush=True)
    # the training loop of the repository skips batches that fail (e.g. out of GPU memory); refuse an encoder that
    # did not train on (almost) every batch instead of generating with it
    if counter.errors > 0.01 * n_batches or not any(v > 0 for v in hist.get("loss_enc", [])):
        raise RuntimeError(f"SENNA encoder training failed: {counter.errors} of {n_batches} batches skipped")
    enc = Encoder(model, AutoTokenizer.from_pretrained("bert-base-uncased"))
    zc_ref, zd_ref = enc(sent_fit)
    t_train = time.time() - t0

    n_per = 20 if ds.name == "german" else 100
    pool_idx, kinfo = select_pool(zd_ref, y_fit, n_per, seed)
    icl_sent = [to_sentence(fit.iloc[i], ds, True) for i in pool_idx]

    client = get_client("Q", cfg, False, seed)
    specs = {c: ColumnSpec(ds, tr, c) for c in ds.resolving + ds.features + ds.outcome + [ds.label]}
    prot_vals = {c: set(tr[c].astype(str)) for c in ds.protected}
    combos = list(product(*[sorted(prot_vals[a]) for a in ds.protected]))
    seen = set(to_sentence(r, ds, False) for _, r in tr.iterrows())
    template = "; ".join(f"{c} is {{{c}}}" for c in cols_of(ds)) + f"; {ds.label} is {{{ds.label}}}"
    fields = "\n".join(f"        - {c}: {(specs[c].info if c in specs else 'one of ' + json.dumps(sorted(prot_vals[c])))}"
                       for c in cols_of(ds) + [ds.label])
    domain = ds.description.rstrip(".")
    system = SYSTEM + FAIR.format(attrs=", ".join(ds.protected))
    per_call, workers = 50, 16
    target_label = n_target // 2
    target_sub = max(1, target_label // len(combos))
    valid, stats = [], {"calls": 0, "parsed": 0, "invalid": 0, "knn_rejected": 0, "cf_rejected": 0, "duplicates": 0}

    def key(r):
        return (int(r[ds.label]),) + tuple(str(r[a]) for a in ds.protected)

    def counts():
        c = {}
        for r in valid:
            c[key(r)] = c.get(key(r), 0) + 1
        return c

    def needed():
        c = counts()
        out = []
        for lab in (0, 1):
            for cb in combos:
                if c.get((lab,) + cb, 0) < target_sub:
                    out.append(f"[label {lab} with " + ", ".join(f"{a}='{v}'" for a, v in zip(ds.protected, cb)) + "]")
        return out

    def call(i, rnd, instr):
        # 100 exemplars drawn from the pool per call (the repository shows the whole pool), to bound the cost
        ex = random.Random(seed * 1000 + rnd * 100 + i).sample(icl_sent, min(100, len(icl_sent)))
        sysm = system + (f"\n    TARGETED REQUEST: Please prioritize generating samples for these specific subgroups "
                         f"to ensure balance: {instr}." if instr else "")
        user = USER.format(domain=domain, n=per_call, icl="\n".join(f"Example {j + 1}: {s}" for j, s in enumerate(ex)),
                           m=len(cols_of(ds)) + 1, template=template, fields=fields, c0=cols_of(ds)[0],
                           label=ds.label)
        try:
            txt = client.complete([{"role": "system", "content": sysm}, {"role": "user", "content": user}], 0.7, 0.9,
                                  key=f"senna|{ds.name}|seed{seed}|r{rnd}|{i}", max_tokens=8192)
            obj = extract_json(txt)
            return list(obj.values()) if isinstance(obj, dict) else list(obj)
        except Exception:
            return []

    rnd, max_rounds = 0, 45
    while rnd < max_rounds:
        need = needed()
        lab_ok = all(sum(1 for r in valid if r[ds.label] == lab) >= target_label for lab in (0, 1))
        if (lab_ok and not need) or len(valid) >= n_target:   # stop as soon as 3,000 valid records exist
            break
        instr = ", ".join(need[:3])
        with ThreadPoolExecutor(workers) as ex:
            outs = list(ex.map(lambda i: call(i, rnd, instr), range(workers)))
        stats["calls"] += workers
        cand = []
        for o in outs:
            for t in o:
                r = parse(t, ds, specs, prot_vals)
                if r is None:
                    stats["invalid"] += 1
                    continue
                stats["parsed"] += 1
                cand.append(r)
        if cand:
            main = [to_sentence(r, ds, False) for r in cand]
            zc, _ = enc(main)
            maj, ratio = knn_majority(zc, zc_ref, y_fit)
            # counterfactual check on sex: the kNN label of the record with the other sex must not change
            flip = []
            for r in cand:
                f = dict(r)
                others = sorted(prot_vals["sex"] - {str(r["sex"])}) if "sex" in prot_vals else []
                if others:
                    f["sex"] = others[0]
                flip.append(to_sentence(f, ds, False))
            zf, _ = enc(flip)
            maj_f, _ = knn_majority(zf, zc_ref, y_fit)
            for r, s, m, q, mf in zip(cand, main, maj, ratio, maj_f):
                if not (q > 0.5 and m == r[ds.label]):
                    stats["knn_rejected"] += 1
                elif mf != r[ds.label]:
                    stats["cf_rejected"] += 1
                elif s in seen:
                    stats["duplicates"] += 1
                else:
                    seen.add(s)
                    valid.append(r)
        rnd += 1
        print(f"[SENNA {ds.name} seed {seed}] round {rnd}: {len(valid)} valid, {len(need)} subgroups short", flush=True)

    # final balancing of the repository, then fill the remaining slots from the least represented subgroups
    groups = {}
    for r in valid:
        groups.setdefault(key(r), []).append(r)
    for g in groups.values():
        rng.shuffle(g)
    out = []
    for g in groups.values():
        out += g[:target_sub]
        del g[:target_sub]
    while len(out) < n_target and any(groups.values()):
        c = {}
        for r in out:
            c[key(r)] = c.get(key(r), 0) + 1
        k = min((k for k, g in groups.items() if g), key=lambda k: c.get(k, 0))
        out.append(groups[k].pop())
    rng.shuffle(out)
    syn = pd.DataFrame(out[:n_target])
    meta = {"rounds": rnd, "valid": len(valid), "stats": stats, "clusters": kinfo, "pool": len(pool_idx),
            "train_records": len(fit), "epochs": epochs, "batch_size": bs, "failed_batches": counter.errors, "seconds_train": round(t_train, 1),
            "acc_zc": float(hist["acc_task_from_z_c"][-1]), "acc_zd": float(hist["acc_task_from_z_d"][-1]),
            "usage": dict(client.usage)}
    return syn, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--n-syn", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=3000)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    e = cfg["experiment"]
    ds = load_dataset(a.dataset, cfg)
    for seed in (a.seeds if a.seeds is not None else e["seeds"]):
        res_f = Path("results") / a.dataset / "SENNA" / f"seed{seed}.json"
        if res_f.exists():
            continue
        train, test = split(ds, seed, e["test_size"])
        t0 = time.time()
        syn, meta = run(ds, train, test, cfg, seed, a.n_syn, a.epochs, a.max_train)
        for c in ds.protected + ds.resolving + ds.features + ds.outcome:
            if c not in ds.numeric:
                syn[c] = syn[c].astype(str)
        syn[ds.label] = syn[ds.label].astype(int)
        meta.update({"seconds": round(time.time() - t0, 1), "rows": len(syn)})
        out = Path("outputs") / a.dataset / "SENNA" / f"seed{seed}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        syn.to_csv(out, index=False)
        res = evaluate_run(ds, train, test, syn, cfg, seed, extra=meta)
        save_json(res, res_f)
        x = res["classifiers"]["raw|xgb"]
        print(f"[SENNA {a.dataset} seed {seed}] rows {len(syn)} AUC {x['AUC']:.3f} "
              f"SP-all {x['SP[' + 'x'.join(ds.protected) + ']']:.3f} ({meta['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
