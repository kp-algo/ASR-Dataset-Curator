"""One wrapper for every hosted API: disk cache, rate limit, retries and call counts."""

import hashlib
import json
import logging
import os
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import httpx

from .ratelimit import QuotaExhausted, RateLimiter

__all__ = ["Api", "ApiFailure", "AuthError", "QuotaExhausted", "sha256_bytes", "sha256_file"]
log = logging.getLogger(__name__)
MAX_BACKOFF_S = 60


class ApiFailure(Exception):
    """The call failed for this input after retries. `status` is the HTTP status, if any."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class AuthError(Exception):
    """Bad or missing key. Deliberately not an ApiFailure: the run must stop."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _status(e: Exception) -> int | None:
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code
    return getattr(e, "status_code", None)


def _retry_after(e: Exception) -> float:
    headers = e.response.headers if isinstance(e, httpx.HTTPStatusError) else getattr(e, "headers", None)
    try:
        return float((headers or {}).get("retry-after", 0))
    except ValueError:
        return 0


def _detail(e: Exception) -> str:
    return e.response.text[:300] if isinstance(e, httpx.HTTPStatusError) else str(e)[:300]


class Api:
    def __init__(
        self,
        service: str,
        cache_root: Path,
        limiter: RateLimiter | None = None,
        sleep: Callable[[float], None] = time.sleep,
        attempts: int = 5,
    ):
        self.service, self.dir, self.limiter = service, Path(cache_root) / service, limiter
        self.sleep, self.attempts = sleep, attempts
        self.stats: Counter[str] = Counter()
        self.exhausted: str | None = None

    def path(self, input_sha: str, model: str, params: dict) -> Path:
        key = json.dumps([input_sha, model, params], sort_keys=True, ensure_ascii=False)
        return self.dir / f"{sha256_bytes(key.encode())}.json"

    def get(self, input_sha: str, model: str, params: dict) -> dict | None:
        p = self.path(input_sha, model, params)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def put(self, input_sha: str, model: str, params: dict, response: dict) -> None:
        p = self.path(input_sha, model, params)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)

    def call(
        self,
        input_sha: str,
        model: str,
        params: dict,
        fn: Callable[[], dict],
        audio_s: float = 0,
        validate: Callable[[dict], object] | None = None,
    ) -> dict:
        hit = self.get(input_sha, model, params)
        if hit is not None:
            self.stats["cache_hits"] += 1
            return hit
        response = self.run(fn, audio_s, validate)
        self.put(input_sha, model, params, response)
        return response

    def run(self, fn, audio_s: float = 0, validate=None):
        """Call `fn` with rate limiting and retries, without caching."""
        if self.exhausted:
            raise QuotaExhausted(self.exhausted)
        status, message = None, ""
        for attempt in range(self.attempts):
            if self.limiter:
                try:
                    self.limiter.acquire(audio_s)
                except QuotaExhausted as e:
                    self._exhaust(str(e))
            self.stats["calls"] += 1
            wait = 0.0
            try:
                response = fn()
                if validate:
                    try:
                        validate(response)
                    except (KeyError, TypeError, AttributeError) as e:
                        raise ValueError(f"unexpected shape: {e!r}") from e
                return response
            except ValueError as e:  # includes pydantic and JSON errors
                status, message = None, f"malformed response: {str(e)[:300]}"
            except Exception as e:
                status, message = _status(e), _detail(e)
                if status is None and not isinstance(e, (httpx.TransportError, TimeoutError, RuntimeError)):
                    raise
                if status in (401, 403) or (status == 400 and "api key" in message.lower()):
                    raise AuthError(f"{self.service}: {status} {message}") from e
                if status == 402:
                    self._exhaust(f"credit exhausted: {message}")
                if status is not None and status not in (408, 429) and status < 500:
                    self.stats["errors"] += 1
                    log.error("%s rejected the request: %s %s", self.service, status, message)
                    raise ApiFailure(f"{self.service}: {status} {message}", status) from e
                wait = _retry_after(e)
                if status == 429 and wait > MAX_BACKOFF_S * 2:
                    self._exhaust(f"asked to wait {wait:.0f}s")
            log.warning("%s attempt %d failed: %s %s", self.service, attempt + 1, status, message)
            if attempt + 1 < self.attempts:
                self.sleep(max(wait, min(2**attempt, MAX_BACKOFF_S)))
        self.stats["errors"] += 1
        if status == 429:
            self._exhaust("still rate limited after retries")
        raise ApiFailure(f"{self.service}: {message}", status)

    def _exhaust(self, reason: str) -> None:
        self.exhausted = reason
        log.warning("%s quota exhausted: %s", self.service, reason)
        raise QuotaExhausted(reason)
