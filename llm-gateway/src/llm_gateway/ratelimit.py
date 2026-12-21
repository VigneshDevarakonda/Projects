"""Per-key rate limiting (token bucket) and per-provider circuit breaking.

Both take an injectable clock so tests are deterministic.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable


class TokenBucketLimiter:
    """Capacity = requests-per-minute, refilled continuously at rpm/60 per
    second. Allows short bursts up to the full minute's allowance."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_seen)

    def allow(self, key: str, rpm: int) -> tuple[bool, float]:
        """Returns (allowed, retry_after_seconds)."""
        if rpm <= 0:
            return False, 60.0
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (float(rpm), now))
            tokens = min(float(rpm), tokens + (now - last) * (rpm / 60.0))
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                return True, 0.0
            self._buckets[key] = (tokens, now)
            retry_after = (1.0 - tokens) / (rpm / 60.0)
            return False, retry_after


class CircuitBreaker:
    """After ``threshold`` consecutive failures a provider is skipped for
    ``cooldown_seconds``, so a dead upstream doesn't add latency to every
    request. A success resets the failure count."""

    def __init__(
        self, threshold: int = 3, cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: dict[str, int] = {}
        self._open_until: dict[str, float] = {}

    def allow(self, provider: str) -> bool:
        with self._lock:
            return self._clock() >= self._open_until.get(provider, 0.0)

    def record_success(self, provider: str) -> None:
        with self._lock:
            self._failures[provider] = 0
            self._open_until.pop(provider, None)

    def record_failure(self, provider: str) -> None:
        with self._lock:
            failures = self._failures.get(provider, 0) + 1
            self._failures[provider] = failures
            if failures >= self.threshold:
                self._open_until[provider] = self._clock() + self.cooldown_seconds

    def snapshot(self) -> dict:
        now = self._clock()
        with self._lock:
            return {
                provider: {
                    "consecutive_failures": self._failures.get(provider, 0),
                    "circuit_open": now < self._open_until.get(provider, 0.0),
                }
                for provider in set(self._failures) | set(self._open_until)
            }
