import threading
import time
from collections import defaultdict, deque
from typing import Callable


class RateLimiter:
    """Per-tenant sliding-window limiter (requests per 60s).

    In-memory, so it is per-process. To scale horizontally, swap this class
    for one backed by Redis (INCR + EXPIRE, or a sorted-set window); the
    `check` interface stays the same.
    """

    WINDOW_SECONDS = 60.0

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._hits: dict[int, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, tenant_id: int, limit: int) -> tuple[bool, float]:
        """Record a request if allowed. Returns (allowed, retry_after_seconds)."""
        now = self._clock()
        with self._lock:
            hits = self._hits[tenant_id]
            while hits and now - hits[0] >= self.WINDOW_SECONDS:
                hits.popleft()
            if len(hits) >= limit:
                return False, max(0.0, self.WINDOW_SECONDS - (now - hits[0]))
            hits.append(now)
            return True, 0.0
