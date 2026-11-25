"""Run TRISTANA for one dataset and one backbone over all seeds and budgets.

Examples
  python scripts/run_tristana.py --dataset adult --model Q
  python scripts/run_tristana.py --dataset adult --model D --seeds 0 --budgets 0.0
  python scripts/run_tristana.py --dataset adult --model Q --mock      # offline pipeline test

Outputs
  outputs/<dataset>/TRISTANA-<model>/eps<e>/seed<s>.csv      synthetic data
  results/<dataset>/TRISTANA-<model>/eps<e>/seed<s>.json     metrics (raw and deployment protocols)
  results/<dataset>/TRISTANA-<model>/plan_*.json, repair_seed<s>.json, maps/seed<s>.pkl
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from tristana.data import load_config, load_dataset, split  # noqa: E402
from tristana.pipeline import (evaluate_run, fit_repairs, get_client, get_plan, load_pickle,  # noqa: E402
                               save_json, save_pickle)
from tristana.synth import FairSpaceSynthesizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True, choices=["Q", "D"])
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--budgets", type=float, nargs="*")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mock", action="store_true", help="offline test with a fake LLM")
    ap.add_argument("--n-syn", type=int)
    ap.add_argument("--allocation", default="optimal", choices=["optimal", "uniform", "random"],
                    help="budget allocation; uniform and random are controls for the trade-off figure")
    ap.add_argument("--variant", default="", help="suffix of the method name, e.g. L for the model label head")
    ap.add_argument("--label-mode", choices=["llm", "model", "llm_all"], help="override experiment.label_mode")
    ap.add_argument("--gate", action="store_true", help="repair only features whose disparity exceeds the null")
    args = ap.parse_args()

    cfg = load_config(args.config)
    e = cfg["experiment"]
    if args.label_mode:
        e["label_mode"] = args.label_mode
    if args.gate:
        e["gate"] = True
    seeds = args.seeds if args.seeds is not None else e["seeds"]
    budgets = args.budgets if args.budgets is not None else e["budgets"]
    n_syn = args.n_syn or e["n_syn"]
    ds = load_dataset(args.dataset, cfg)
    method = f"TRISTANA-{args.model}" + ("" if args.allocation == "optimal" else f"-{args.allocation}") \
        + (f"-{args.variant}" if args.variant else "") + ("-mock" if args.mock else "")
    res_root = Path("results") / args.dataset / method
    out_root = Path("outputs") / args.dataset / method
    res_root.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        if all((res_root / f"eps{eps}" / f"seed{seed}.json").exists() for eps in budgets):
            print(f"[seed {seed}] already done, skipped")
            continue
        train, test = split(ds, seed, e["test_size"])
        client = get_client(args.model, cfg, args.mock, seed)
        t0 = time.time()
        plan_dir = Path("results") / args.dataset / (f"TRISTANA-{args.model}" + ("-mock" if args.mock else ""))
        plan_dir.mkdir(parents=True, exist_ok=True)
        plan = get_plan(ds, train, client, cfg, plan_dir, args.model, seed)  # controls reuse the main plan
        print(f"[seed {seed}] plan: {len(plan['log']['kept'])} edges, label parents {plan['parents'][ds.label]}")
        # variants of the generator reuse the plan and maps of the main run with the same repair settings:
        # TRISTANA-<m> without the gate, TRISTANA-<m>-v5 with it (the label ablations change only the generator)
        main_root = Path("results") / args.dataset / (f"TRISTANA-{args.model}" + ("-v5" if args.gate else ""))
        reuse = (args.variant and args.variant != "v5" and args.allocation == "optimal"
                 and (main_root / "maps" / f"seed{seed}.pkl").exists()
                 and (main_root / f"repair_seed{seed}.json").exists())
        if reuse:  # same plan and same maps as the main run; only the generator changes
            maps = load_pickle(main_root / "maps" / f"seed{seed}.pkl")
            info = json.loads((main_root / f"repair_seed{seed}.json").read_text())
            reuse = all(eps in maps for eps in budgets)
        if not reuse:
            maps, info = fit_repairs(ds, train, plan, cfg, budgets, seed, allocation=args.allocation,
                                     gate=e.get("gate", False))
            mp = res_root / "maps" / f"seed{seed}.pkl"
            saved = load_pickle(mp) if mp.exists() else {}   # keep maps of budgets fitted by an earlier run
            saved.update(maps)
            save_pickle(saved, mp)
        rp = res_root / f"repair_seed{seed}.json"
        if rp.exists():  # keep the allocations of budgets fitted by an earlier run (e.g. the main eps 0 run)
            old_t = json.loads(rp.read_text()).get("t", {})
            info["t"] = {**old_t, **info["t"]}
        save_json(info, rp)
        t_fit = time.time() - t0
        print(f"[seed {seed}] repair fitted in {time.time() - t0:.0f}s; delta = "
              + ", ".join(f"{k}:{v:.2f}" for k, v in info["delta"].items()))
        for eps in budgets:
            out_csv = out_root / f"eps{eps}" / f"seed{seed}.csv"
            rmap = maps[eps]
            synth, gen_seconds = None, None
            if out_csv.exists():
                syn = pd.read_csv(out_csv)
                for c in ds.resolving + ds.features + ds.outcome:
                    if c not in ds.numeric:
                        syn[c] = syn[c].astype(str)
                for c in ds.protected:
                    syn[c] = syn[c].astype(str)
            else:
                t1 = time.time()
                synth = FairSpaceSynthesizer(ds, plan, client, e, cfg["llm"], rmap.train_rep, train,
                                             t=info["t"][str(eps)], seed=seed)
                syn = synth.generate(n_syn, tag=f"ashe|eps{eps}|seed{seed}")
                gen_seconds = time.time() - t1
                out_csv.parent.mkdir(parents=True, exist_ok=True)
                syn.to_csv(out_csv, index=False)
                print(f"[seed {seed} eps {eps}] generated {len(syn)} rows in {time.time() - t1:.0f}s, "
                      f"fallback {synth.stats['fallback']}/{synth.stats['values']}, "
                      f"copies dropped {synth.stats['copies_dropped']}, top-up rounds {synth.stats['topup_rounds']}")
            meta = {"usage": dict(getattr(client, "usage", {})), "eps": eps,
                    "seconds": {"plan_repair": round(t_fit, 1),
                                "generate": round(gen_seconds, 1) if gen_seconds is not None else None},
                    "gen_stats": {k: v for k, v in (synth.stats if synth is not None else {}).items() if k != "groups"}}
            res = evaluate_run(ds, train, test, syn, cfg, seed, repair_map=rmap, extra=meta)
            save_json(res, res_root / f"eps{eps}" / f"seed{seed}.json")
            x = res["classifiers"]
            print(f"[seed {seed} eps {eps}] XGB raw AUC {x['raw|xgb']['AUC']:.3f} SP-all "
                  f"{x['raw|xgb']['SP[' + 'x'.join(ds.protected) + ']']:.3f} | dep AUC {x['dep|xgb']['AUC']:.3f} "
                  f"SP-all {x['dep|xgb']['SP[' + 'x'.join(ds.protected) + ']']:.3f}")


if __name__ == "__main__":
    main()
