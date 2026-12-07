import json
from typing import AsyncIterator

import httpx

from .base import Completion, Provider, ProviderError, estimate_tokens

API_URL = "https://api.anthropic.com/v1/messages"


def _split_system(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """Anthropic takes the system prompt as a top-level field, not a message."""
    system = "\n".join(m["content"] for m in messages if m["role"] == "system") or None
    return system, [m for m in messages if m["role"] != "system"]


class AnthropicProvider(Provider):
    name = "anthropic"
    default_model = "claude-sonnet-5-5"
    price_in_per_1k = 0.003
    price_out_per_1k = 0.015

    def __init__(self, api_key: str, timeout: float = 60.0):
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self) -> dict:
        return {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}

    def _payload(self, messages, model, max_tokens, stream: bool) -> dict:
        system, msgs = _split_system(messages)
        payload = {"model": model, "max_tokens": max_tokens, "messages": msgs, "stream": stream}
        if system:
            payload["system"] = system
        return payload

    async def complete(self, messages, model, max_tokens) -> Completion:
        model = model or self.default_model
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                r = await client.post(
                    API_URL, headers=self._headers(), json=self._payload(messages, model, max_tokens, False)
                )
        except httpx.HTTPError as e:
            raise ProviderError(f"anthropic network error: {e}") from e
        if r.status_code != 200:
            raise ProviderError(f"anthropic returned {r.status_code}")
        data = r.json()
        text = "".join(b.get("text", "") for b in data.get("content", []))
        usage = data.get("usage", {})
        return Completion(
            text,
            usage.get("input_tokens", estimate_tokens(" ".join(m["content"] for m in messages))),
            usage.get("output_tokens", estimate_tokens(text)),
            data.get("model", model),
            self.name,
        )

    async def stream(self, messages, model, max_tokens) -> AsyncIterator[str]:
        model = model or self.default_model
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST", API_URL, headers=self._headers(), json=self._payload(messages, model, max_tokens, True)
                ) as r:
                    if r.status_code != 200:
                        raise ProviderError(f"anthropic returned {r.status_code}")
                    async for line in r.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        event = json.loads(line[6:])
                        if event.get("type") == "content_block_delta":
                            text = event.get("delta", {}).get("text")
                            if text:
                                yield text
        except httpx.HTTPError as e:
            raise ProviderError(f"anthropic network error: {e}") from e
