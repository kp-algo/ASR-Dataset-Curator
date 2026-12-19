"""Sliding-window rate limits that survive restarts."""

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

from .config import Limits

log = logging.getLogger(__name__)
DAY = 86_400


class QuotaExhausted(Exception):
    """The service's daily quota or credit is used up. Retrying now cannot help."""


class RateLimiter:
    def __init__(
        self,
        limits: Limits,
        state_path: Path,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.limits, self.state_path, self.clock, self.sleep = limits, state_path, clock, sleep
        self.events: list[list[float]] = []  # [timestamp, billed audio seconds]
        if state_path.exists():
            self.events = json.loads(state_path.read_text())

    def acquire(self, audio_s: float = 0) -> None:
        """Wait until a request is allowed. Raise QuotaExhausted if only tomorrow would do."""
        lim = self.limits
        cost = max(audio_s, lim.min_billed_s)
        while True:
            now = self.clock()
            self.events = [e for e in self.events if now - e[0] < DAY]
            if lim.rpd is not None and len(self.events) >= lim.rpd:
                raise QuotaExhausted(f"daily request limit of {lim.rpd} reached")
            if lim.audio_s_per_day is not None and self._audio(now, DAY) + cost > lim.audio_s_per_day:
                raise QuotaExhausted(f"daily audio limit of {lim.audio_s_per_day}s reached")
            if lim.audio_s_per_hour is not None and cost > lim.audio_s_per_hour:
                raise ValueError("one request exceeds the hourly audio limit")
            wait = self._wait(now, cost)
            if wait <= 0:
                break
            if wait > 60:
                log.info("rate limit: waiting %.0fs", wait)
            self.sleep(wait)
        self.events.append([now, cost])
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.events))

    def _audio(self, now: float, window: float) -> float:
        return sum(a for t, a in self.events if now - t < window)

    def _wait(self, now: float, cost: float) -> float:
        lim, waits = self.limits, [0.0]
        if lim.rps and self.events:
            waits.append(self.events[-1][0] + 1 / lim.rps - now)
        if lim.rpm:
            recent = [t for t, _ in self.events if now - t < 60]
            if len(recent) >= lim.rpm:
                waits.append(recent[-lim.rpm] + 60 - now + 0.01)
        if lim.audio_s_per_hour is not None:
            over = self._audio(now, 3600) + cost - lim.audio_s_per_hour
            for t, a in self.events:
                if over <= 0:
                    break
                if now - t < 3600:
                    over -= a
                    waits.append(t + 3600 - now + 0.01)
        return max(waits)
