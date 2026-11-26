"""
RepoMind README Fetcher (Phase 7 fixes)

README files are not stored in the database (only Python/JS/TS files are chunked),
so broad repository questions fetch the README of the repository's recorded branch
from raw.githubusercontent.com at query time. RepoMind only imports public GitHub
repositories, so no credentials are used or sent.

Failures are never fatal: the caller simply proceeds without a README and tells the
LLM that none was available. Results (including misses) are cached briefly.
"""

import asyncio
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional, Tuple

from app.core.config import settings

logger = logging.getLogger("repomind.readme")

README_CANDIDATES = ("README.md", "readme.md", "Readme.md", "README.rst", "README.txt", "README")
POSITIVE_TTL_SECONDS = 600.0
NEGATIVE_TTL_SECONDS = 60.0
MAX_README_BYTES = 200_000

_SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9_.\-]+$")
_SAFE_BRANCH = re.compile(r"^[A-Za-z0-9_.\-/]+$")

# (owner, name, branch) -> (expires_at_monotonic, result_or_None)
_CACHE: Dict[Tuple[str, str, str], Tuple[float, Optional[Dict[str, Any]]]] = {}


def clear_readme_cache() -> None:
    _CACHE.clear()


def _fetch_sync(owner: str, name: str, branch: str, timeout: float) -> Optional[Dict[str, Any]]:
    """Blocking fetch; tries each README candidate name until one returns HTTP 200."""
    for filename in README_CANDIDATES:
        url = "https://raw.githubusercontent.com/{}/{}/{}/{}".format(
            urllib.parse.quote(owner, safe=""),
            urllib.parse.quote(name, safe=""),
            urllib.parse.quote(branch, safe="/"),
            urllib.parse.quote(filename, safe=""),
        )
        request = urllib.request.Request(url, headers={"User-Agent": "RepoMind/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:  # noqa: S310 (fixed https host)
                raw = resp.read(MAX_README_BYTES + 1)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            logger.warning("README fetch for %s/%s failed with HTTP %s", owner, name, exc.code)
            return None
        except Exception as exc:  # network down, timeout, DNS, TLS...
            logger.warning("README fetch for %s/%s failed: %s", owner, name, exc)
            return None

        truncated = len(raw) > MAX_README_BYTES
        text = raw[:MAX_README_BYTES].decode("utf-8", errors="replace").strip()
        if not text:
            continue
        return {"filename": filename, "text": text, "truncated": truncated}
    return None


async def fetch_readme(owner: str, name: str, branch: str) -> Optional[Dict[str, Any]]:
    """
    Return {"filename", "text", "truncated"} for the repository README, or None.
    Never raises.
    """
    if not settings.RAG_README_FETCH_ENABLED:
        return None
    if not (_SAFE_SEGMENT.match(owner or "") and _SAFE_SEGMENT.match(name or "")
            and _SAFE_BRANCH.match(branch or "")):
        logger.warning("Skipping README fetch: unsafe repository coordinates")
        return None

    key = (owner, name, branch)
    cached = _CACHE.get(key)
    now = time.monotonic()
    if cached and cached[0] > now:
        logger.debug("README cache hit for %s/%s@%s (found=%s)", owner, name, branch, cached[1] is not None)
        return cached[1]

    started = time.perf_counter()
    try:
        result = await asyncio.to_thread(
            _fetch_sync, owner, name, branch, settings.RAG_README_TIMEOUT_SECONDS
        )
    except Exception as exc:  # defensive: never let README issues break chat
        logger.warning("README fetch crashed for %s/%s: %s", owner, name, exc)
        result = None

    ttl = POSITIVE_TTL_SECONDS if result else NEGATIVE_TTL_SECONDS
    _CACHE[key] = (now + ttl, result)
    logger.info(
        "README fetch for %s/%s@%s: %s (%.0fms)",
        owner, name, branch,
        f"found {result['filename']} ({len(result['text'])} chars)" if result else "not found",
        (time.perf_counter() - started) * 1000,
    )
    return result
