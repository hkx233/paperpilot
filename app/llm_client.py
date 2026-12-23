from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class LLMResult:
    content: str
    tool_calls: list[dict[str, Any]]
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_cost_usd: float


class OpenAICompatibleClient:
    """Minimal async OpenAI-compatible chat completions client with retries."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        price_input_per_m: float = 0.15,
        price_output_per_m: float = 0.60,
        timeout_s: float = 45.0,
        max_retries: int = 2,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.price_input_per_m = price_input_per_m
        self.price_output_per_m = price_output_per_m
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResult:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        last_err: Exception | None = None
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                        await asyncio.sleep(0.6 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    choice = data["choices"][0]["message"]
                    usage = data.get("usage") or {}
                    prompt_tokens = int(usage.get("prompt_tokens", 0))
                    completion_tokens = int(usage.get("completion_tokens", 0))
                    est_cost = (
                        (prompt_tokens / 1_000_000.0) * self.price_input_per_m
                        + (completion_tokens / 1_000_000.0) * self.price_output_per_m
                    )
                    return LLMResult(
                        content=(choice.get("content") or "").strip(),
                        tool_calls=choice.get("tool_calls") or [],
                        model=data.get("model") or self.model,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        latency_ms=latency_ms,
                        estimated_cost_usd=round(est_cost, 6),
                    )
                except Exception as exc:
                    last_err = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.6 * (attempt + 1))
                        continue
                    break
        raise RuntimeError(f"LLM API request failed after retries: {last_err}")
