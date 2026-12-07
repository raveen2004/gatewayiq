import time
from typing import AsyncIterator, Callable

from .providers import Completion, Provider, ProviderError


class AllProvidersFailed(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors) or "no providers configured")
        self.errors = errors


class ProviderRouter:
    """Tries providers in priority order and fails over on ProviderError.

    A simple circuit breaker skips a provider for `cooldown_s` after
    `failure_threshold` consecutive failures, so a dead provider doesn't add
    latency to every request.

    Model selection: pass "provider/model" (e.g. "anthropic/claude-sonnet-5-5")
    to prefer a provider and model; plain/None uses each provider's default.
    """

    def __init__(
        self,
        providers: list[Provider],
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.providers = providers
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._failures: dict[str, int] = {}
        self._open_until: dict[str, float] = {}

    # --- circuit breaker -------------------------------------------------
    def _record_success(self, name: str) -> None:
        self._failures[name] = 0
        self._open_until.pop(name, None)

    def _record_failure(self, name: str) -> None:
        self._failures[name] = self._failures.get(name, 0) + 1
        if self._failures[name] >= self.failure_threshold:
            self._open_until[name] = self._clock() + self.cooldown_s
            self._failures[name] = 0

    def is_open(self, name: str) -> bool:
        return self._open_until.get(name, 0.0) > self._clock()

    # --- candidate ordering ---------------------------------------------
    def _candidates(self, model: str | None) -> list[tuple[Provider, str | None]]:
        pinned_name, pinned_model = None, None
        if model and "/" in model:
            pinned_name, pinned_model = model.split("/", 1)
        elif model:
            pinned_model = model

        ordered = list(self.providers)
        if pinned_name:
            ordered.sort(key=lambda p: p.name != pinned_name)  # stable: pinned first

        healthy = [p for p in ordered if not self.is_open(p.name)]
        # If every breaker is open, try everything rather than failing outright.
        chosen = healthy or ordered
        out = []
        for i, p in enumerate(chosen):
            use_model = pinned_model if (i == 0 and (pinned_name in (None, p.name))) else None
            out.append((p, use_model))
        return out

    # --- public API -----------------------------------------------------
    async def complete(self, messages: list[dict], model: str | None, max_tokens: int) -> Completion:
        errors: list[str] = []
        for provider, use_model in self._candidates(model):
            try:
                result = await provider.complete(messages, use_model or provider.default_model, max_tokens)
            except ProviderError as e:
                self._record_failure(provider.name)
                errors.append(f"{provider.name}: {e}")
                continue
            self._record_success(provider.name)
            return result
        raise AllProvidersFailed(errors)

    async def stream(
        self, messages: list[dict], model: str | None, max_tokens: int
    ) -> AsyncIterator[tuple[Provider, str]]:
        """Yields (provider, text_chunk). Fails over only before the first chunk;
        once tokens have reached the client we can't transparently switch."""
        errors: list[str] = []
        for provider, use_model in self._candidates(model):
            started = False
            try:
                async for chunk in provider.stream(messages, use_model or provider.default_model, max_tokens):
                    started = True
                    yield provider, chunk
            except ProviderError as e:
                self._record_failure(provider.name)
                errors.append(f"{provider.name}: {e}")
                if started:
                    raise
                continue
            self._record_success(provider.name)
            return
        raise AllProvidersFailed(errors)
