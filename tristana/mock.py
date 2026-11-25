"""Offline stand-in for the LLM, used only to test the pipeline end to end without API calls.

For a column call it answers each row with the target value of the reference record that matches
the row best on the shown columns (with random tie-breaking). For edge proposals it proposes every
candidate, for role proposals nothing. Results obtained with it are NOT experimental results.
"""
from __future__ import annotations

import json
import random
import re


class MockClient:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def complete(self, messages, temperature, top_p=None, key="", max_tokens=None):
        self.usage["calls"] += 1
        text = messages[-1]["content"]
        if "### EXEMPLARS" in text and "### ROWS" in text:
            return self._column(text)
        if "### EXEMPLARS" in text and "### TASK" in text:
            return self._rows(text)
        if "Candidate columns" in text:
            cands = re.findall(r"^- ([^:]+):", text, flags=re.M)
            return json.dumps({"parents": cands})
        return json.dumps({"resolving": []})

    @staticmethod
    def _block(text, start, end):
        part = text.split(start, 1)[1].split(end, 1)[0]
        return [json.loads(l) for l in part.splitlines() if l.strip().startswith("{")]

    def _column(self, text):
        head = text.split("### EXEMPLARS", 1)[0]
        cols = re.findall(r"^- ([^:]+):", head, flags=re.M)
        ex = self._block(text, "### EXEMPLARS", "### ROWS")
        rows = self._block(text, "### ROWS", "### OUTPUT")
        out = {}
        for r in rows:
            shown = {k: v for k, v in r.items() if k != "row_id"}
            best = max(ex, key=lambda e: sum(e.get(k) == v for k, v in shown.items()) + self.rng.random())
            out[str(r["row_id"])] = [best[c] for c in cols]
        return json.dumps({"values": out})

    def _rows(self, text):
        ex = self._block(text, "### EXEMPLARS", "### TASK")
        n = int(re.search(r"Generate (\d+) new", text).group(1))
        return json.dumps({"rows": [self.rng.choice(ex) for _ in range(n)]})
