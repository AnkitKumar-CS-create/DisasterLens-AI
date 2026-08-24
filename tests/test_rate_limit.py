"""Unit tests for api/rate_limit.py - pure Python, no model/API/network
involved, run against a fake Request object (same style as
test_uncertainty.py's synthetic-input tests). Uses stdlib asyncio.run()
directly rather than pytest-asyncio (not a project dependency) since
enforce_rate_limit's body has no real await, only async def for FastAPI's
dependency-injection contract."""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from api.config import settings
from api.rate_limit import _request_log, enforce_rate_limit


class FakeRequest:
    def __init__(self, ip: str):
        self.client = SimpleNamespace(host=ip)


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _isolated_limit(monkeypatch):
    """Every test gets its own unique fake IP (never reused across tests,
    so _request_log's global module-level state can never leak between
    tests) and its own override of the configured limit, restored after."""
    monkeypatch.setattr(settings, "rate_limit_per_minute", 3)


def test_requests_under_the_limit_all_pass():
    req = FakeRequest("10.0.0.1")
    for _ in range(3):
        _run(enforce_rate_limit(req))  # must not raise


def test_request_over_the_limit_raises_429_with_retry_after():
    req = FakeRequest("10.0.0.2")
    for _ in range(3):
        _run(enforce_rate_limit(req))

    with pytest.raises(HTTPException) as exc_info:
        _run(enforce_rate_limit(req))

    assert exc_info.value.status_code == 429
    assert "Retry-After" in exc_info.value.headers
    assert int(exc_info.value.headers["Retry-After"]) >= 1
    assert "3 requests/minute" in exc_info.value.detail


def test_different_clients_are_rate_limited_independently():
    req_a = FakeRequest("10.0.0.3")
    req_b = FakeRequest("10.0.0.4")
    for _ in range(3):
        _run(enforce_rate_limit(req_a))

    with pytest.raises(HTTPException):
        _run(enforce_rate_limit(req_a))

    _run(enforce_rate_limit(req_b))  # a fresh client - must not raise


def test_limit_of_zero_or_negative_disables_rate_limiting(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_per_minute", 0)
    req = FakeRequest("10.0.0.5")
    for _ in range(50):
        _run(enforce_rate_limit(req))  # must never raise regardless of volume


def test_old_requests_fall_outside_the_window_and_are_forgotten():
    req = FakeRequest("10.0.0.6")
    for _ in range(3):
        _run(enforce_rate_limit(req))

    # Simulate the window having fully elapsed by directly rewinding this
    # client's own logged timestamps (avoids a real 60s sleep in the test
    # suite) - this only touches the single, uniquely-keyed deque this
    # test itself created above, not any other test's state.
    log = _request_log["10.0.0.6"]
    for i in range(len(log)):
        log[i] -= 61.0

    _run(enforce_rate_limit(req))  # must not raise - the old entries expired
