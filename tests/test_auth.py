"""Unit tests for api/auth.py - pure Python, no model/network involved.
Uses stdlib asyncio.run() directly rather than pytest-asyncio (not a
project dependency), same as test_rate_limit.py, since
enforce_api_key's body has no real await, only async def for FastAPI's
dependency-injection contract."""

import asyncio

import pytest
from fastapi import HTTPException

from api.auth import enforce_api_key
from api.config import settings


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _isolated_key(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "")


def test_no_key_configured_disables_auth_entirely():
    _run(enforce_api_key(x_api_key=None))  # must not raise
    _run(enforce_api_key(x_api_key="anything"))  # must not raise either


def test_missing_header_rejected_when_key_configured(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "s3cr3t")
    with pytest.raises(HTTPException) as exc_info:
        _run(enforce_api_key(x_api_key=None))
    assert exc_info.value.status_code == 401


def test_wrong_key_rejected(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "s3cr3t")
    with pytest.raises(HTTPException) as exc_info:
        _run(enforce_api_key(x_api_key="wrong"))
    assert exc_info.value.status_code == 401


def test_correct_key_accepted(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "s3cr3t")
    _run(enforce_api_key(x_api_key="s3cr3t"))  # must not raise


def test_empty_string_header_rejected_when_key_configured(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "s3cr3t")
    with pytest.raises(HTTPException) as exc_info:
        _run(enforce_api_key(x_api_key=""))
    assert exc_info.value.status_code == 401
