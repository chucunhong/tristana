"""Select the resolving columns of a dataset with the LLM (first step of plan induction).

The LLM receives the task, the protected attributes, the label and every other column with a description and
example values from the training records of the first seed, and names the columns on which the outcome may
justifiably depend. It is queried K times independently (experiment.roles_calls, temperature
llm.temperature_roles), and a column is resolving when more than half of the answers name it.

The selection is made once per dataset and written to roles/<dataset>.json. Every method and the evaluation read
it through load_dataset, so all generators are compared with the same resolving columns.

  python scripts/propose_roles.py --dataset adult              # backbone of experiment.roles_model (Q)
  python scripts/propose_roles.py --dataset toy --mock         # offline test with the fake LLM
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tristana.data import load_config, load_dataset, roles_path, split  # noqa: E402
from tristana.plan import propose_resolving  # noqa: E402


def get_client(model_key, cfg, mock, seed):
    if mock:
        from tristana.mock import MockClient
        return MockClient(seed)
    from tristana.llm import LLMClient
    return LLMClient(cfg["llm"]["models"][model_key], cfg["llm"], run_tag="roles")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", choices=["Q", "D"], help="backbone (default experiment.roles_model)")
    ap.add_argument("--mock", action="store_true", help="offline test with a fake LLM")
    ap.add_argument("--force", action="store_true", help="query the LLM again even if the file exists")
    args = ap.parse_args()

    cfg = load_config(args.config)
    e = cfg["experiment"]
    out = roles_path(args.dataset, cfg)
    if out.exists() and not args.force:
        print(f"{out} exists: {json.loads(out.read_text())['resolving']} (use --force to query again)")
        return
    model = args.model or e.get("roles_model", "Q")
    seed = e["seeds"][0]
    ds = load_dataset(args.dataset, cfg, resolving=[])   # no column is resolving before the LLM is asked
    train, _ = split(ds, seed, e["test_size"])           # the split does not depend on the roles
    client = get_client(model, cfg, args.mock, seed)
    K = e.get("roles_calls", 5)
    res = propose_resolving(ds, train, client, K=K, temperature=cfg["llm"]["temperature_roles"])
    rec = {"dataset": args.dataset, "model": cfg["llm"]["models"][model] if not args.mock else "mock",
           "calls": K, "rule": f"named by at least {K // 2 + 1} of {K} calls",
           "resolving": res["candidates"], "votes": res["votes"], "reasons": res["reasons"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2))
    print(f"{args.dataset}: resolving = {res['candidates']}  -> {out}")


if __name__ == "__main__":
    main()
