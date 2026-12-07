import abc
from dataclasses import dataclass
from typing import AsyncIterator


class ProviderError(Exception):
    """A provider failure worth failing over on (network error, 429, 5xx...)."""


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    provider: str


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) used when a provider doesn't report usage."""
    return max(1, len(text) // 4)


class Provider(abc.ABC):
    name: str
    default_model: str
    # Illustrative USD prices per 1K tokens; override per deployment.
    price_in_per_1k: float = 0.0
    price_out_per_1k: float = 0.0

    @abc.abstractmethod
    async def complete(self, messages: list[dict], model: str, max_tokens: int) -> Completion: ...

    @abc.abstractmethod
    def stream(self, messages: list[dict], model: str, max_tokens: int) -> AsyncIterator[str]: ...

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens / 1000 * self.price_in_per_1k
            + completion_tokens / 1000 * self.price_out_per_1k
        )
