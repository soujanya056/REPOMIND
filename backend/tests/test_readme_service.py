"""Unit tests for the README fetcher (no real network access)."""

import urllib.error
from unittest.mock import patch

import pytest

from app.core.config import settings
from app.services import readme_service
from app.services.readme_service import clear_readme_cache, fetch_readme


class _FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self, n=-1):
        return self._body if n < 0 else self._body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_404(url):
    return urllib.error.HTTPError(url, 404, "Not Found", {}, None)


@pytest.fixture(autouse=True)
def _clean_cache():
    clear_readme_cache()
    yield
    clear_readme_cache()


@pytest.mark.anyio
async def test_falls_through_404_candidates_and_returns_first_match():
    calls = []

    def fake_urlopen(request, timeout=None):
        calls.append(request.full_url)
        if request.full_url.endswith("/README.md"):
            raise _http_404(request.full_url)
        if request.full_url.endswith("/readme.md"):
            return _FakeResponse(b"# Hello\nfrom readme")
        raise _http_404(request.full_url)

    with patch.object(readme_service.urllib.request, "urlopen", fake_urlopen):
        result = await fetch_readme("acme", "widgets", "main")

    assert result == {"filename": "readme.md", "text": "# Hello\nfrom readme", "truncated": False}
    assert calls[0] == "https://raw.githubusercontent.com/acme/widgets/main/README.md"


@pytest.mark.anyio
async def test_result_is_cached():
    count = {"n": 0}

    def fake_urlopen(request, timeout=None):
        count["n"] += 1
        return _FakeResponse(b"cached readme")

    with patch.object(readme_service.urllib.request, "urlopen", fake_urlopen):
        first = await fetch_readme("acme", "widgets", "main")
        second = await fetch_readme("acme", "widgets", "main")
    assert first == second and count["n"] == 1


@pytest.mark.anyio
async def test_network_error_returns_none_and_is_negatively_cached():
    count = {"n": 0}

    def fake_urlopen(request, timeout=None):
        count["n"] += 1
        raise urllib.error.URLError("network unreachable")

    with patch.object(readme_service.urllib.request, "urlopen", fake_urlopen):
        assert await fetch_readme("acme", "widgets", "main") is None
        assert await fetch_readme("acme", "widgets", "main") is None
    assert count["n"] == 1  # stops at the first network failure, then served from cache


@pytest.mark.anyio
async def test_no_readme_anywhere_returns_none():
    def fake_urlopen(request, timeout=None):
        raise _http_404(request.full_url)

    with patch.object(readme_service.urllib.request, "urlopen", fake_urlopen):
        assert await fetch_readme("acme", "empty", "main") is None


@pytest.mark.anyio
async def test_large_readme_is_marked_truncated():
    body = b"A" * (readme_service.MAX_README_BYTES + 500)
    with patch.object(readme_service.urllib.request, "urlopen", lambda r, timeout=None: _FakeResponse(body)):
        result = await fetch_readme("acme", "big", "main")
    assert result["truncated"] is True
    assert len(result["text"]) == readme_service.MAX_README_BYTES


@pytest.mark.anyio
async def test_unsafe_coordinates_are_rejected_without_network_access():
    def boom(*a, **k):
        raise AssertionError("network must not be touched")

    with patch.object(readme_service.urllib.request, "urlopen", boom):
        assert await fetch_readme("ac me", "widgets", "main") is None
        assert await fetch_readme("acme", "wid/gets", "main") is None
        assert await fetch_readme("acme", "widgets", "main; rm -rf /") is None


@pytest.mark.anyio
async def test_can_be_disabled_by_setting():
    def boom(*a, **k):
        raise AssertionError("network must not be touched")

    with patch.object(settings, "RAG_README_FETCH_ENABLED", False), \
            patch.object(readme_service.urllib.request, "urlopen", boom):
        assert await fetch_readme("acme", "widgets", "main") is None
