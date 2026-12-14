"""Metered OpenAI-compatible client with hard budget circuit breaker and zero secret leakage."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import httpx


# Conservative RMB prices per 1M tokens (aligned with project ledgers)
MODEL_PRICES_RMB: dict[str, tuple[float, float]] = {
    "deepseek-v4.1-flash": (2.0, 8.0),
    "qwen3.5-flash-2026-02-23": (0.2, 1.0),
    "glm-5": (4.0, 16.0),
}


def load_account(account_id: str = "default") -> tuple[str, str]:
    accounts_path = Path(os.environ["MEMNEXUS_ACCOUNTS"]).expanduser()
    data = json.loads(accounts_path.read_text(encoding="utf-8"))
    for entry in data:
        if entry.get("id") == account_id:
            return str(entry["base_url"]).rstrip("/"), str(entry["api_key"])
    raise KeyError(f"Account '{account_id}' not found in {accounts_path}")


def extract_json_payload(text: str) -> Any:
    raw = text.strip()
    if not raw:
        raise ValueError("Empty LLM response")
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if fence:
        raw = fence.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Fallback: locate outermost JSON object or array
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = raw.find(open_ch)
        end = raw.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not parse JSON from response: {raw[:240]}")


def salvage_memory_list(text: str) -> list[dict[str, Any]]:
    """Parse full JSON or deterministically salvage all complete memory objects before a mid-stream truncation."""
    try:
        parsed = extract_json_payload(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("memories"), list):
            return [x for x in parsed["memories"] if isinstance(x, dict)]
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    except Exception:
        pass

    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*)", raw)
    if fence:
        raw = fence.group(1).strip()

    arr_pos = raw.find("[")
    if arr_pos == -1:
        raise ValueError(f"No JSON array found to salvage: {raw[:200]}")

    decoder = json.JSONDecoder()
    salvaged: list[dict[str, Any]] = []
    idx = arr_pos + 1
    n = len(raw)
    while idx < n:
        while idx < n and raw[idx] in " \t\r\n,":
            idx += 1
        if idx >= n or raw[idx] == "]":
            break
        if raw[idx] != "{":
            next_brace = raw.find("{", idx)
            if next_brace == -1:
                break
            idx = next_brace
        try:
            obj, end_idx = decoder.raw_decode(raw, idx)
            if isinstance(obj, dict):
                salvaged.append(obj)
            idx = end_idx
        except json.JSONDecodeError:
            # Truncated inside the last object — stop cleanly and return all prior complete objects
            break

    if not salvaged:
        raise ValueError(f"Could not salvage any complete JSON objects: {raw[:200]}")
    return salvaged


class BudgetExceededError(RuntimeError):
    pass


class MeteredLLMClient:
    """Thread-safe OpenAI-compatible chat client with usage accounting."""

    def __init__(
        self,
        *,
        account_id: str = "default",
        budget_cap_rmb: float = 25.0,
        timeout: float = 90.0,
    ) -> None:
        self.account_id = account_id
        self.base_url, self._api_key = load_account(account_id)
        self.endpoint = f"{self.base_url}/chat/completions"
        self.budget_cap_rmb = budget_cap_rmb
        self.timeout = timeout
        self._lock = threading.Lock()
        self._client = httpx.Client(timeout=timeout, limits=httpx.Limits(max_connections=32, max_keepalive_connections=16))
        self.usage_by_stage: dict[str, dict[str, Any]] = {}
        self.total_rmb: float = 0.0
        self.total_calls: int = 0

    def close(self) -> None:
        self._client.close()

    def _record_usage(
        self,
        stage: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_s: float,
    ) -> float:
        in_p, out_p = MODEL_PRICES_RMB.get(model, (2.0, 8.0))
        cost = (prompt_tokens * in_p + completion_tokens * out_p) / 1_000_000.0
        with self._lock:
            self.total_rmb += cost
            self.total_calls += 1
            bucket = self.usage_by_stage.setdefault(
                f"{stage}:{model}",
                {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "rmb": 0.0, "latency_s": 0.0},
            )
            bucket["calls"] += 1
            bucket["prompt_tokens"] += prompt_tokens
            bucket["completion_tokens"] += completion_tokens
            bucket["rmb"] += cost
            bucket["latency_s"] += latency_s
        return cost

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        stage: str = "qa",
        max_tokens: int = 1200,
        temperature: float = 0.0,
        disable_thinking: bool = True,
        retries: int = 3,
    ) -> tuple[str, dict[str, Any]]:
        with self._lock:
            if self.total_rmb >= self.budget_cap_rmb:
                raise BudgetExceededError(f"Budget cap reached: {self.total_rmb:.4f} >= {self.budget_cap_rmb:.4f} RMB")

        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if disable_thinking:
            body["thinking"] = {"type": "disabled"}

        last_err: Exception | None = None
        for attempt in range(retries):
            t0 = time.perf_counter()
            try:
                resp = self._client.post(self.endpoint, headers=headers, json=body)
                if resp.status_code == 400 and "thinking" in body:
                    body.pop("thinking", None)
                    resp = self._client.post(self.endpoint, headers=headers, json=body)
                resp.raise_for_status()
                payload = resp.json()
                latency_s = time.perf_counter() - t0
                choice = payload["choices"][0]
                content = str(choice["message"].get("content") or "").strip()
                usage = payload.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                cost = self._record_usage(stage, model, pt, ct, latency_s)
                return content, {
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "latency_s": latency_s,
                    "rmb": cost,
                }
            except Exception as exc:
                last_err = exc
                if attempt < retries - 1:
                    time.sleep(min(2.0 * (attempt + 1), 6.0))
        raise RuntimeError(f"LLM call failed after {retries} attempts ({model}, {stage}): {last_err}")

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "account_id": self.account_id,
                "base_url": self.base_url,
                "total_calls": self.total_calls,
                "total_rmb": round(self.total_rmb, 6),
                "by_stage": {
                    k: {
                        "calls": v["calls"],
                        "prompt_tokens": v["prompt_tokens"],
                        "completion_tokens": v["completion_tokens"],
                        "rmb": round(v["rmb"], 6),
                        "avg_latency_s": round(v["latency_s"] / max(v["calls"], 1), 3),
                    }
                    for k, v in sorted(self.usage_by_stage.items())
                },
            }
