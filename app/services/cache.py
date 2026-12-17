"""Lightweight thread-safe in-memory TTL/LRU cache for VibeFinder (zero external dependencies)."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from threading import Lock
import time
from typing import Any, Optional


class BoundedTTLCache:
    """Thread-safe bounded LRU cache with per-entry TTL expiration."""

    def __init__(self, max_entries: int = 128, ttl_seconds: float = 300.0) -> None:
        self.max_entries = max(1, max_entries)
        self.ttl_seconds = max(1.0, ttl_seconds)
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = Lock()

    def get(self, key: str) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            expires_at, value = item
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: Any, ttl_seconds: Optional[float] = None) -> None:
        ttl = self.ttl_seconds if ttl_seconds is None else max(1.0, ttl_seconds)
        expires_at = time.monotonic() + ttl
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, value)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


def build_cache_key(*parts: Any) -> str:
    """Build a deterministic SHA-256 cache key from normalized query/filter/language parts."""
    normalized = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
