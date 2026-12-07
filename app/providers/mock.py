from typing import AsyncIterator

from .base import Completion, Provider, ProviderError, estimate_tokens


class MockProvider(Provider):
    """Offline provider for local dev and tests. `fail=True` simulates an outage."""

    default_model = "mock-1"
    price_in_per_1k = 0.001
    price_out_per_1k = 0.002

    def __init__(self, name: str = "mock", fail: bool = False):
        self.name = name
        self.fail = fail
        self.calls = 0

    def _reply(self, messages: list[dict]) -> str:
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        return f"[{self.name}] You said: {last_user[:300]}"

    async def complete(self, messages, model, max_tokens) -> Completion:
        self.calls += 1
        if self.fail:
            raise ProviderError(f"{self.name} is down")
        text = self._reply(messages)
        prompt = estimate_tokens(" ".join(m["content"] for m in messages))
        return Completion(text, prompt, estimate_tokens(text), model or self.default_model, self.name)

    async def stream(self, messages, model, max_tokens) -> AsyncIterator[str]:
        self.calls += 1
        if self.fail:
            raise ProviderError(f"{self.name} is down")
        for word in self._reply(messages).split(" "):
            yield word + " "
