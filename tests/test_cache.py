import pytest

from curate.cache import Api, ApiFailure, AuthError, QuotaExhausted


class HttpError(Exception):
    def __init__(self, status, headers=None):
        super().__init__(f"http {status}")
        self.status_code = status
        self.headers = headers or {}


def make(tmp_path, sleeps=None):
    sink = sleeps if sleeps is not None else []
    return Api("svc", tmp_path, sleep=sink.append)


def test_second_call_served_from_cache(tmp_path):
    api, calls = make(tmp_path), []
    fn = lambda: calls.append(1) or {"x": "é"}
    assert api.call("sha", "m", {"a": 1}, fn) == api.call("sha", "m", {"a": 1}, fn) == {"x": "é"}
    assert len(calls) == 1
    assert (api.stats["calls"], api.stats["cache_hits"]) == (1, 1)


def test_param_change_misses_cache(tmp_path):
    api, calls = make(tmp_path), []
    for a in (1, 2):
        api.call("sha", "m", {"a": a}, lambda: calls.append(1) or {})
    assert len(calls) == 2


def test_failed_call_not_cached(tmp_path):
    api = make(tmp_path)

    def boom():
        raise HttpError(400)

    with pytest.raises(ApiFailure):
        api.call("sha", "m", {}, boom)
    assert not list(tmp_path.rglob("*.json"))


def test_retry_then_success(tmp_path):
    sleeps, seq = [], [HttpError(429), HttpError(503), {"ok": 1}]

    def fn():
        r = seq.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    assert make(tmp_path, sleeps).call("s", "m", {}, fn) == {"ok": 1}
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0]


@pytest.mark.parametrize("status", [402, 429])
def test_quota_errors_stop_further_calls_but_not_cache(tmp_path, status):
    api, calls = make(tmp_path), []
    api.call("cached", "m", {}, lambda: {"ok": 1})

    def fn():
        calls.append(1)
        raise HttpError(status)

    with pytest.raises(QuotaExhausted):
        api.call("s", "m", {}, fn)
    n = len(calls)
    with pytest.raises(QuotaExhausted):
        api.call("s2", "m", {}, fn)
    assert len(calls) == n
    assert api.call("cached", "m", {}, fn) == {"ok": 1}


def test_auth_error_is_not_swallowed_as_api_failure(tmp_path):
    def fn():
        raise HttpError(401)

    with pytest.raises(AuthError):
        make(tmp_path).call("s", "m", {}, fn)
    assert not issubclass(AuthError, ApiFailure)


def test_invalid_response_retried_not_cached(tmp_path):
    api, seq = make(tmp_path), [{"bad": 1}, {"good": 1}]

    def check(r):
        if "good" not in r:
            raise ValueError("malformed")

    assert api.call("s", "m", {}, lambda: seq.pop(0), validate=check) == {"good": 1}
    assert len(list(tmp_path.rglob("*.json"))) == 1


def test_missing_field_is_malformed_not_a_crash(tmp_path):
    with pytest.raises(ApiFailure):
        make(tmp_path).call("s", "m", {}, lambda: {}, validate=lambda r: r["transcript"])


def test_invalid_key_reported_as_400_stops_the_run(tmp_path):
    def fn():
        e = HttpError(400)
        e.args = ("API key not valid. Please pass a valid API key.",)
        raise e

    with pytest.raises(AuthError):
        make(tmp_path).call("s", "m", {}, fn)
