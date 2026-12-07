import json
from typing import AsyncIterator

import httpx

from .base import Completion, Provider, ProviderError, estimate_tokens


class OpenAIProvider(Provider):
    """Works with OpenAI and any OpenAI-compatible server (vLLM, Ollama, etc.)
    by changing `base_url`."""

    name = "openai"
    default_model = "gpt-4o-mini"
    price_in_per_1k = 0.00015
    price_out_per_1k = 0.0006

    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1", timeout: float = 30.0):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"}

    def _payload(self, messages, model, max_tokens, stream: bool) -> dict:
        return {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": stream}

    async def complete(self, messages, model, max_tokens) -> Completion:
        model = model or self.default_model
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                r = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=self._payload(messages, model, max_tokens, False),
                )
        except httpx.HTTPError as e:
            raise ProviderError(f"openai network error: {e}") from e
        if r.status_code != 200:
            raise ProviderError(f"openai returned {r.status_code}")
        data = r.json()
        text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage", {})
        return Completion(
            text,
            usage.get("prompt_tokens", estimate_tokens(" ".join(m["content"] for m in messages))),
            usage.get("completion_tokens", estimate_tokens(text)),
            data.get("model", model),
            self.name,
        )

    async def stream(self, messages, model, max_tokens) -> AsyncIterator[str]:
        model = model or self.default_model
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=self._payload(messages, model, max_tokens, True),
                ) as r:
                    if r.status_code != 200:
                        raise ProviderError(f"openai returned {r.status_code}")
                    async for line in r.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        body = line[6:]
                        if body == "[DONE]":
                            return
                        delta = json.loads(body)["choices"][0].get("delta", {}).get("content")
                        if delta:
                            yield delta
        except httpx.HTTPError as e:
            raise ProviderError(f"openai network error: {e}") from e
