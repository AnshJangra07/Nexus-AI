"""Key/value cache backends. A cache outage must never become an application outage."""

import logging
import threading
import time
from collections import OrderedDict
from typing import Protocol

logger = logging.getLogger(__name__)


class CacheBackend(Protocol):
    name: str

    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str, ttl: int) -> None: ...
    def incr(self, key: str, ttl: int) -> int: ...
    def ping(self) -> bool: ...


class MemoryCache:
    """Thread-safe LRU with TTL, for single-process development."""

    name = "memory"

    def __init__(self, max_items: int = 5000):
        self._items: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._lock = threading.Lock()
        self.max_items = max_items

    def get(self, key: str) -> str | None:
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            if item[0] < time.monotonic():
                del self._items[key]
                return None
            self._items.move_to_end(key)
            return item[1]

    def _put(self, key: str, expires: float, value: str) -> None:
        self._items[key] = (expires, value)
        self._items.move_to_end(key)
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)

    def set(self, key: str, value: str, ttl: int) -> None:
        with self._lock:
            self._put(key, time.monotonic() + ttl, value)

    def incr(self, key: str, ttl: int) -> int:
        with self._lock:
            now = time.monotonic()
            expires, value = self._items.get(key, (0.0, "0"))
            if expires < now:
                expires, value = now + ttl, "0"
            count = int(value) + 1
            self._put(key, expires, str(count))
            return count

    def ping(self) -> bool:
        return True


class RedisCache:
    name = "redis"

    def __init__(self, url: str):
        import redis

        self._client = redis.Redis.from_url(
            url, decode_responses=True, socket_timeout=0.5, socket_connect_timeout=0.5
        )

    def get(self, key: str) -> str | None:
        return self._client.get(key)

    def set(self, key: str, value: str, ttl: int) -> None:
        self._client.set(key, value, ex=ttl)

    def incr(self, key: str, ttl: int) -> int:
        pipeline = self._client.pipeline()
        pipeline.set(key, 0, ex=ttl, nx=True)
        pipeline.incr(key)
        return int(pipeline.execute()[1])

    def ping(self) -> bool:
        return bool(self._client.ping())


class ResilientCache:
    """Degrades to a miss on errors; rate-limit counters fall back to local memory."""

    def __init__(self, primary: CacheBackend, cooldown: float = 5.0):
        self.primary = primary
        self.name = primary.name
        self.cooldown = cooldown
        self._down_until = 0.0
        self._fallback = MemoryCache()

    def _call(self, operation: str, default, *args):
        if time.monotonic() < self._down_until:
            return default
        try:
            return getattr(self.primary, operation)(*args)
        except Exception as exc:
            logger.warning("cache %s failed, bypassing: %s", operation, type(exc).__name__)
            self._down_until = time.monotonic() + self.cooldown
            return default

    def get(self, key: str) -> str | None:
        return self._call("get", None, key)

    def set(self, key: str, value: str, ttl: int) -> None:
        self._call("set", None, key, value, ttl)

    def incr(self, key: str, ttl: int) -> int:
        result = self._call("incr", None, key, ttl)
        return self._fallback.incr(key, ttl) if result is None else result

    def ping(self) -> bool:
        try:
            return self.primary.ping()
        except Exception:
            return False
