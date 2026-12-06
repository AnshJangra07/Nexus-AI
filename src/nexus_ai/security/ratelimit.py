"""Fixed-window rate limiting on top of the cache backend."""

import time

from nexus_ai.cache.backend import CacheBackend
from nexus_ai.core.errors import RateLimited


def enforce(backend: CacheBackend, bucket: str, limit: int, window: int = 60) -> None:
    if limit <= 0:
        return
    now = int(time.time())
    count = backend.incr(f"nexus:rate:{bucket}:{now // window}", window + 1)
    if count > limit:
        raise RateLimited("Rate limit exceeded", retry_after=window - now % window)
