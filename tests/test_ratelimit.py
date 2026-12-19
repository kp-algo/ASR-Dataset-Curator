import pytest

from curate.config import Limits
from curate.ratelimit import QuotaExhausted, RateLimiter


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def limiter(tmp_path, clock, **kw):
    return RateLimiter(Limits(**kw), tmp_path / "state.json", clock=clock.now, sleep=clock.sleep)


def test_waits_on_rpm(tmp_path):
    c = Clock()
    lim = limiter(tmp_path, c, rpm=2)
    start = c.t
    for _ in range(3):
        lim.acquire()
    assert 60 <= c.t - start < 62


def test_daily_quota_raises_and_survives_restart(tmp_path):
    c = Clock()
    lim = limiter(tmp_path, c, rpd=2)
    lim.acquire()
    lim.acquire()
    with pytest.raises(QuotaExhausted):
        limiter(tmp_path, c, rpd=2).acquire()
    c.t += 86_401
    limiter(tmp_path, c, rpd=2).acquire()


def test_audio_seconds_use_minimum_billing(tmp_path):
    c = Clock()
    lim = limiter(tmp_path, c, audio_s_per_day=25, min_billed_s=10)
    lim.acquire(2)
    lim.acquire(2)
    with pytest.raises(QuotaExhausted):
        lim.acquire(2)
