"""Namespaced, permission-aware cache layers.

Keys always include the tenant, the caller's authorization scope and the tenant's
corpus/ACL epochs. A document change or permission change bumps an epoch, which makes
every older entry unreachable; TTL then reclaims the space.
"""

import hashlib
import json
from typing import Any

from nexus_ai.cache.backend import CacheBackend
from nexus_ai.observability.metrics import CACHE_EVENTS


def digest(*parts: Any) -> str:
    raw = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


class Cache:
    def __init__(self, backend: CacheBackend, ttl: int, enabled: bool = True):
        self.backend = backend
        self.ttl = ttl
        self.enabled = enabled

    def get(self, layer: str, *key: Any) -> Any | None:
        if not self.enabled:
            return None
        raw = self.backend.get(f"nexus:{layer}:{digest(*key)}")
        CACHE_EVENTS.labels(layer, "miss" if raw is None else "hit").inc()
        return None if raw is None else json.loads(raw)

    def set(self, layer: str, value: Any, *key: Any, ttl: int | None = None) -> None:
        if self.enabled:
            self.backend.set(f"nexus:{layer}:{digest(*key)}", json.dumps(value), ttl or self.ttl)
