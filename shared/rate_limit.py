"""In-memory rate limiting, used to conserve model tokens and provider credits.

A `RateLimiter` holds one or more sliding windows ("10 per minute and 300 per
day"). A request is admitted only when every window has room, and an admitted
request is recorded in all of them.

State lives in the process. That is right for a single-process agent or web
server; replicas each keep their own count, so a shared deployment needs a
shared store (see deployment-strategy.txt).
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass

Clock = Callable[[], float]


@dataclass(frozen=True)
class Window:
    """At most `limit` requests in any `seconds`-long span."""

    limit: int
    seconds: float
    name: str = ""

    def __post_init__(self) -> None:
        if self.limit < 1:
            raise ValueError("limit must be >= 1")
        if self.seconds <= 0:
            raise ValueError("seconds must be positive")


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    # Seconds until the request would be admitted; 0 when allowed.
    retry_after_seconds: float = 0.0
    # The window that refused the request, when refused.
    window: Window | None = None

    @property
    def retry_after_header(self) -> str:
        """Whole seconds, rounded up, for an HTTP Retry-After header."""
        return str(max(1, math.ceil(self.retry_after_seconds)))


ALLOWED = RateDecision(allowed=True)


class RateLimiter:
    """Sliding-window limiter over one or more windows, keyed by caller."""

    def __init__(self, windows: Iterable[Window], *, clock: Clock = time.monotonic) -> None:
        self._windows = tuple(windows)
        self._clock = clock
        self._hits: dict[tuple[str, int], deque[float]] = {}

    @classmethod
    def from_limits(
        cls,
        *,
        per_minute: int = 0,
        per_hour: int = 0,
        per_day: int = 0,
        clock: Clock = time.monotonic,
    ) -> "RateLimiter | None":
        """Build a limiter from per-period limits; 0 means "no limit".

        Returns None when every limit is 0, so callers can skip limiting.
        """
        windows = [
            Window(limit, seconds, name)
            for limit, seconds, name in (
                (per_minute, 60.0, "minute"),
                (per_hour, 3_600.0, "hour"),
                (per_day, 86_400.0, "day"),
            )
            if limit > 0
        ]
        return cls(windows, clock=clock) if windows else None

    def check(self, key: str = "") -> RateDecision:
        """Admit and record one request for `key`, or say when to retry."""
        now = self._clock()
        refused: RateDecision | None = None
        queues: list[deque[float]] = []
        for index, window in enumerate(self._windows):
            hits = self._hits.setdefault((key, index), deque())
            while hits and hits[0] <= now - window.seconds:
                hits.popleft()
            queues.append(hits)
            if len(hits) >= window.limit:
                wait = hits[0] + window.seconds - now
                if refused is None or wait > refused.retry_after_seconds:
                    refused = RateDecision(False, wait, window)
        if refused is not None:
            return refused
        for hits in queues:
            hits.append(now)
        return ALLOWED

    def forget_idle(self) -> None:
        """Drop callers with no recent requests, to bound memory."""
        now = self._clock()
        for (key, index), hits in list(self._hits.items()):
            window = self._windows[index]
            while hits and hits[0] <= now - window.seconds:
                hits.popleft()
            if not hits:
                del self._hits[(key, index)]
