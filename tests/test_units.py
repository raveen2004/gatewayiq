import asyncio

import pytest

from app.providers import MockProvider
from app.rag.chunking import chunk_text
from app.rag.embeddings import HashEmbedder
from app.ratelimit import RateLimiter
from app.router import AllProvidersFailed, ProviderRouter

MSGS = [{"role": "user", "content": "hi"}]


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


# ---- rate limiter
def test_rate_limiter_blocks_then_recovers():
    clock = FakeClock()
    rl = RateLimiter(clock=clock)
    assert rl.check(1, 2) == (True, 0.0)
    assert rl.check(1, 2)[0] is True
    allowed, retry = rl.check(1, 2)
    assert allowed is False and 0 < retry <= 60
    clock.t = 61
    assert rl.check(1, 2)[0] is True


def test_rate_limiter_is_per_tenant():
    rl = RateLimiter(clock=FakeClock())
    assert rl.check(1, 1)[0] is True
    assert rl.check(1, 1)[0] is False
    assert rl.check(2, 1)[0] is True


# ---- chunking
def test_chunking_overlap_and_coverage():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_text(text, size=40, overlap=10)
    assert chunks[0].split()[0] == "w0"
    assert chunks[1].split()[0] == "w30"  # step = size - overlap
    assert chunks[-1].split()[-1] == "w99"


def test_chunking_edge_cases():
    assert chunk_text("") == []
    assert chunk_text("short text") == ["short text"]
    with pytest.raises(ValueError):
        chunk_text("x", size=5, overlap=5)


# ---- embeddings
def test_hash_embedder_similarity_ordering():
    e = HashEmbedder(256)
    q, near, far = e.embed(["refund policy for orders", "our refund policy covers orders", "quarterly revenue chart"])
    assert q @ near > q @ far


# ---- router / circuit breaker
def test_failover_to_second_provider():
    bad, good = MockProvider("bad", fail=True), MockProvider("good")
    router = ProviderRouter([bad, good])
    result = asyncio.run(router.complete(MSGS, None, 10))
    assert result.provider == "good" and bad.calls == 1


def test_all_providers_failed():
    router = ProviderRouter([MockProvider("a", fail=True), MockProvider("b", fail=True)])
    with pytest.raises(AllProvidersFailed) as exc:
        asyncio.run(router.complete(MSGS, None, 10))
    assert len(exc.value.errors) == 2


def test_circuit_breaker_skips_dead_provider_then_recovers():
    clock = FakeClock()
    bad, good = MockProvider("bad", fail=True), MockProvider("good")
    router = ProviderRouter([bad, good], failure_threshold=2, cooldown_s=30, clock=clock)
    for _ in range(2):
        asyncio.run(router.complete(MSGS, None, 10))
    assert bad.calls == 2 and router.is_open("bad")
    asyncio.run(router.complete(MSGS, None, 10))
    assert bad.calls == 2  # skipped while the breaker is open
    clock.t = 31
    bad.fail = False
    assert asyncio.run(router.complete(MSGS, None, 10)).provider == "bad"  # half-open retry succeeds


def test_pinned_provider_via_model_prefix():
    a, b = MockProvider("a"), MockProvider("b")
    router = ProviderRouter([a, b])
    result = asyncio.run(router.complete(MSGS, "b/custom-model", 10))
    assert result.provider == "b" and result.model == "custom-model"
