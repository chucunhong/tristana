"""LLM client for Alibaba Cloud Model Studio (OpenAI-compatible) with caching and retries."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from pathlib import Path


class LLMClient:
    """Thin wrapper around the OpenAI SDK pointed at Model Studio.

    Every response is cached on disk by a hash of (model, messages, sampling parameters, key),
    so an interrupted run resumes without paying twice. Token usage is appended to usage.jsonl.
    """

    def __init__(self, model: str, llm_cfg: dict, run_tag: str = ""):
        load_env()
        if llm_cfg.get("provider") == "token_plan":     # subscription (token plan): own key and endpoint
            api_key = os.environ.get(llm_cfg.get("token_plan_key_env", "TOKEN_PLAN_API_KEY"))
            base_url = os.environ.get("TOKEN_PLAN_BASE_URL", "").strip() or llm_cfg["token_plan_base_url"]
        else:                                             # pay-as-you-go workspace endpoint
            api_key = os.environ.get(llm_cfg["api_key_env"])
            base_url = os.environ.get(llm_cfg["base_url_env"])
            ws = os.environ.get("ALIBABA_CLOUD_WORKSPACE_ID")
            if not base_url and ws:
                base_url = f"https://{ws}.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
        if not base_url or not api_key:
            raise RuntimeError("Set the API key and endpoint in .env (see .env.example).")
        self.client = _HTTPChat(base_url, api_key, llm_cfg.get("timeout", 180))
        self.model = model
        self.cfg = llm_cfg
        self.run_tag = run_tag
        self.cache = Path(llm_cfg.get("cache_dir", "cache/llm")) / model
        self.cache.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def complete(self, messages: list[dict], temperature: float, top_p: float | None = None,
                 key: str = "", max_tokens: int | None = None) -> str:
        payload = json.dumps([self.model, messages, temperature, top_p, key, self.run_tag], sort_keys=True)
        h = hashlib.sha256(payload.encode()).hexdigest()
        f = self.cache / f"{h}.json"
        if f.exists():
            with self._lock:
                self.usage["cached"] += 1
            return json.loads(f.read_text())["text"]

        kwargs = dict(model=self.model, messages=messages, temperature=temperature,
                      extra_body={"enable_thinking": bool(self.cfg.get("enable_thinking", False))})
        if top_p is not None:
            kwargs["top_p"] = top_p
        if max_tokens:
            kwargs["max_tokens"] = int(max_tokens)
        if self.cfg.get("json_mode"):
            kwargs["response_format"] = {"type": "json_object"}
        delay = 2.0
        for attempt in range(self.cfg.get("max_retries", 6)):
            try:
                r = self.client.create(**kwargs)
                text = r["choices"][0]["message"].get("content") or ""
                u = r.get("usage") or {}
                with self._lock:
                    self.usage["calls"] += 1
                    self.usage["prompt_tokens"] += u.get("prompt_tokens") or 0
                    self.usage["completion_tokens"] += u.get("completion_tokens") or 0
                f.write_text(json.dumps({"text": text}))
                return text
            except Exception as e:  # rate limit, timeout, transient server errors
                msg = str(e).lower()
                if "enable_thinking" in msg and "extra_body" in kwargs:   # model refuses the switch
                    kwargs.pop("extra_body")
                    continue
                if "response_format" in msg and "response_format" in kwargs:  # no JSON mode for this model
                    kwargs.pop("response_format")
                    continue
                if attempt == self.cfg.get("max_retries", 6) - 1:
                    raise
                time.sleep(delay + random.random())
                delay = min(delay * 2, 60)
                last = e  # noqa: F841
        return ""


class _HTTPChat:
    """Minimal OpenAI-compatible chat client on the standard library. It replaces the OpenAI SDK, whose
    compiled dependency (jiter) can be blocked by Windows application control. Same endpoint and payload."""

    def __init__(self, base_url: str, api_key: str, timeout: float):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = api_key
        self.timeout = timeout

    def create(self, **kwargs) -> dict:
        import urllib.error
        import urllib.request
        body = dict(kwargs)
        body.update(body.pop("extra_body", {}) or {})
        req = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"HTTP {e.code}: {detail}") from None


def load_env(path: str = ".env"):
    """Read KEY=VALUE lines of .env into the environment (existing variables win)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def extract_json(text: str):
    """Return the first JSON object or array found in a model answer."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        i = text.find(opener)
        j = text.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found")
