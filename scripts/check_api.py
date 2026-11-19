"""One call to each backbone to check the Model Studio endpoint, key and thinking switch.

  python scripts/check_api.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ashe_exp.data import load_config  # noqa: E402
from ashe_exp.llm import LLMClient, extract_json  # noqa: E402

cfg = load_config("config.yaml")
for key, model in cfg["llm"]["models"].items():
    c = LLMClient(model, cfg["llm"], run_tag="check")
    text = c.complete([{"role": "user", "content": 'Answer with JSON only: {"ok": true, "model": "<your name>"}'}],
                      0.0, key="check")
    print(key, model, "->", extract_json(text), c.usage)
