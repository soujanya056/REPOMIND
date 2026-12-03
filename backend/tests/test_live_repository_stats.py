"""
Read-only check of a running backend against the four audited repositories.

Sends GET requests only. Skipped unless REPOMIND_LIVE_API_URL is set, because
the expected figures describe one particular database.

PowerShell, with the backend running:
    cd backend
    $env:REPOMIND_LIVE_API_URL = "http://localhost:8000"
    pytest tests/test_live_repository_stats.py -v
"""

import json
import os
from urllib.request import urlopen

import pytest

BASE_URL = os.environ.get("REPOMIND_LIVE_API_URL", "").rstrip("/")

pytestmark = pytest.mark.skipif(not BASE_URL, reason="REPOMIND_LIVE_API_URL is not set")

FIELDS = ("file_count", "files_supported", "files_parsed", "files_indexed", "chunk_count", "active_embedding_count")
EXPECTED = {
    "spoon-knife": (3, 0, 0, 0, 0, 0),
    "ransomware-simulation": (7, 2, 2, 2, 15, 15),
    "macroeconomic-forecasting-ml": (2, 0, 0, 0, 0, 0),
    "scholarpath-ai": (28, 23, 23, 23, 85, 85),
}
TOTALS = (40, 25, 25, 25, 100, 100)


@pytest.fixture(scope="module")
def repositories():
    with urlopen(f"{BASE_URL}/api/repositories", timeout=30) as response:
        return json.load(response)


def test_exactly_the_four_repositories(repositories):
    assert sorted(r["name"].lower() for r in repositories) == sorted(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_repository_counts(repositories, name):
    repository = next(r for r in repositories if r["name"].lower() == name)
    assert tuple(repository.get(field) for field in FIELDS) == EXPECTED[name]


def test_totals(repositories):
    assert tuple(sum(r[field] for r in repositories) for field in FIELDS) == TOTALS
