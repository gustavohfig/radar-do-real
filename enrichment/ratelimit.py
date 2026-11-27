"""Local rate limiter (requests per minute) and backoff helpers. Clock and sleep are injectable."""

from __future__ import annotations

import logging
import random
import time
from collections import deque
from typing import Callable

logger = logging.getLogger("enrichment.ratelimit")


class RateLimiter:
    """Sliding-window limiter: at most `rpm` calls in any 60 s window.

    `acquire()` blocks (via the injected `sleep`) until a slot is free, then records the call.
    """

    def __init__(self, rpm: int, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, window_s: float = 60.0) -> None:
        if rpm < 1:
            raise ValueError("rpm must be >= 1")
        self.rpm = rpm
        self.window_s = window_s
        self._clock = clock
        self._sleep = sleep
        self._calls: deque[float] = deque()

    def _prune(self, now: float) -> None:
        while self._calls and now - self._calls[0] >= self.window_s:
            self._calls.popleft()

    def wait_time(self) -> float:
        """Seconds until a call is allowed (0 if allowed now)."""
        now = self._clock()
        self._prune(now)
        if len(self._calls) < self.rpm:
            return 0.0
        return max(0.0, self.window_s - (now - self._calls[0]))

    def acquire(self) -> float:
        """Wait for a free slot and record the call; returns the seconds waited."""
        waited = 0.0
        while (delay := self.wait_time()) > 0:
            logger.info("Local rate limit (%d RPM): waiting %.1fs", self.rpm, delay)
            self._sleep(delay)
            waited += delay
        self._calls.append(self._clock())
        return waited


def backoff_delay(attempt: int, base_s: float, max_s: float, retry_after_s: float | None = None,
                  rng: Callable[[], float] = random.random) -> float:
    """Exponential backoff with jitter; a server-provided retry delay wins when larger.

    attempt starts at 1: base, 2*base, 4*base ... (+ up to 50% jitter), capped at max_s.
    """
    delay = min(max_s, base_s * (2 ** (attempt - 1)))
    delay = min(max_s, delay * (1.0 + 0.5 * rng()))
    if retry_after_s is not None:
        delay = max(delay, min(retry_after_s, max_s))
    return delay
