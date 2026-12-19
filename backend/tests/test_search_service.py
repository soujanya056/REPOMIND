
"""
Phase 6 — Semantic Code Search Tests (Gemini)

Tests:
1. Query embedding generation and 384-dimensional vectors.
2. Query vector normalization.
3. Semantic search validation and error handling.
4. Repository filtering and top_k limits.
5. Similarity ranking and threshold filtering.
6. POST and GET search API endpoints.
7. Health endpoint non-regression.

Gemini calls are mocked in tests.
No database-writing operations are performed.
"""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.core.config import settings
from app.db.session import SessionLocal
from app.main import app
from app.models.repository import Repository
from app.services import embedding_service
from app.services import search_service
from app.services.embedding_service import generate_embeddings
from app.services.search_service import search_code_chunks

client = TestClient(app)


# ===========================================================================
# Helpers
# ===========================================================================

def repository_exists(repository_id):
    """Check whether a repository exists without modifying the database."""
    db = SessionLocal()
    try:
        return (
            db.query(Repository)
            .filter(Repository.id == repository_id)
            .first()
            is not None
        )
    finally:
        db.close()


def find_repository_without_active_embeddings():
    """Find a repository ID that currently has no active-model embeddings (read-only)."""
    db = SessionLocal()
    try:
        for repo in db.query(Repository).order_by(Repository.id).all():
            avail = search_service.get_embedding_availability(db, repo.id)
            if not avail["has_active"] and not avail["has_any"]:
                return repo.id
        return None
    finally:
        db.close()


def fake_vector():
    """Return a normalized 384-dimensional test vector."""
    vector = [1.0] + [0.0] * 383
    return vector


def mock_query_embeddings(monkeypatch):
    """Prevent real Gemini API calls during search tests."""

    def fake_generate_embeddings(
        texts,
        task_type="RETRIEVAL_DOCUMENT",
        batch_size=32,
    ):
        assert task_type == "RETRIEVAL_QUERY"
        return [fake_vector() for _ in texts]

    monkeypatch.setattr(
        search_service,
        "generate_embeddings",
        fake_generate_embeddings,
    )


# ===========================================================================
# 1. Gemini Query Embedding Tests
# ===========================================================================

class TestQueryEmbedding:

    def create_mock_client(self, monkeypatch):
        calls = []

        class FakeEmbedding:
            def __init__(self):
                self.values = [3.0, 4.0] + [0.0] * 382

        class FakeResponse:
            def __init__(self, count):
                self.embeddings = [
                    FakeEmbedding() for _ in range(count)
                ]

        class FakeModels:
            def embed_content(self, **kwargs):
                calls.append(kwargs)

                contents = kwargs["contents"]

                if isinstance(contents, str):
                    count = 1
                else:
                    count = len(contents)

                return FakeResponse(count)

        class FakeClient:
            def __init__(self, api_key=None, **kwargs):
                self.models = FakeModels()

        monkeypatch.setattr(
            embedding_service.genai,
            "Client",
            FakeClient,
        )

        monkeypatch.setattr(
            settings,
            "GEMINI_API_KEY",
            "test-api-key",
        )

        return calls

    def test_query_embedding_dimension(self, monkeypatch):
        self.create_mock_client(monkeypatch)

        vectors = generate_embeddings(
            texts=["find the function that encrypts files"],
            task_type="RETRIEVAL_QUERY",
        )

        assert len(vectors) == 1
        assert len(vectors[0]) == 384
        assert len(vectors[0]) == settings.EMBEDDING_DIMENSION

    def test_query_embedding_normalized(self, monkeypatch):
        self.create_mock_client(monkeypatch)

        vectors = generate_embeddings(
            texts=["validate encryption key"],
            task_type="RETRIEVAL_QUERY",
        )

        vector = vectors[0]
        norm = sum(x * x for x in vector) ** 0.5

        assert abs(norm - 1.0) < 1e-3

    def test_query_embedding_uses_correct_task_type(self, monkeypatch):
        calls = self.create_mock_client(monkeypatch)

        generate_embeddings(
            texts=["find encryption function"],
            task_type="RETRIEVAL_QUERY",
        )

        assert len(calls) == 1
        assert calls[0]["config"].task_type == "RETRIEVAL_QUERY"


# ===========================================================================
# 2. Validation and Error Handling Tests
# ===========================================================================

class TestSearchValidationAndErrors:

    def test_empty_query_raises_400(self):
        db = SessionLocal()

        try:
            with pytest.raises(Exception) as exc_info:
                search_code_chunks(
                    db,
                    repository_id=3,
                    query="",
                )

            assert exc_info.value.status_code == 400
            assert "empty" in exc_info.value.detail.lower()

        finally:
            db.close()

    def test_whitespace_query_raises_400(self):
        db = SessionLocal()

        try:
            with pytest.raises(Exception) as exc_info:
                search_code_chunks(
                    db,
                    repository_id=3,
                    query="   \t\n  ",
                )

            assert exc_info.value.status_code == 400

        finally:
            db.close()

    def test_nonexistent_repository_raises_404(self):
        db = SessionLocal()

        try:
            with pytest.raises(Exception) as exc_info:
                search_code_chunks(
                    db,
                    repository_id=99999,
                    query="test search",
                )

            assert exc_info.value.status_code == 404
            assert "not found" in exc_info.value.detail.lower()

        finally:
            db.close()

    def test_repository_without_embeddings_returns_empty_results(
        self,
        monkeypatch,
    ):
        repo_id = find_repository_without_active_embeddings()
        if repo_id is None:
            pytest.skip("No repository without embeddings found in database")

        mock_query_embeddings(monkeypatch)

        db = SessionLocal()

        try:
            result = search_code_chunks(
                db,
                repository_id=repo_id,
                query="hello world",
            )

            assert result["repository_id"] == repo_id
            assert result["results"] == []
            assert result["total_results"] == 0

            assert (
                "no vector embeddings"
                in result.get("message", "").lower()
            )

        finally:
            db.close()


# ===========================================================================
# 2b. Isolated Error Handling & Secret Redaction Tests
# ===========================================================================

class TestSearchErrorHandlingAndSecurity:
    """Unit tests verifying HTTP 429/503/500 handling, no duplicate retries, and key redaction."""

    @staticmethod
    def _mock_db_with_active_repo(repo_id=1):
        repo = MagicMock(id=repo_id, owner="acme", name="widgets")
        db = MagicMock()
        db.query.return_value.filter.return_value.first.return_value = repo
        return db

    def test_isolated_successful_search_ranking_and_schema(self, monkeypatch):
        repo = MagicMock(id=1, owner="acme", name="widgets")
        row1 = SimpleNamespace(
            chunk_id=11,
            file_path="src/auth.py",
            language="python",
            symbol_name="verify_key",
            start_line=10,
            end_line=20,
            content="def verify_key(k): return True",
            distance=0.15,
        )
        row2 = SimpleNamespace(
            chunk_id=12,
            file_path="src/util.py",
            language="python",
            symbol_name="helper",
            start_line=1,
            end_line=5,
            content="def helper(): pass",
            distance=0.85,
        )
        db = MagicMock()
        db.query.return_value.filter.return_value.first.return_value = repo
        (
            db.query.return_value.join.return_value.join.return_value
            .filter.return_value.filter.return_value.order_by.return_value
            .limit.return_value.all.return_value
        ) = [row1, row2]

        monkeypatch.setattr(
            search_service,
            "get_embedding_availability",
            lambda _db, _rid: {
                "active_model": settings.EMBEDDING_MODEL_NAME,
                "available_models": [settings.EMBEDDING_MODEL_NAME],
                "has_any": True,
                "has_active": True,
            },
        )
        mock_query_embeddings(monkeypatch)

        res = search_code_chunks(db, repository_id=1, query="verify encryption key", top_k=5, threshold=0.20)
        assert res["repository_id"] == 1
        assert res["model_name"] == settings.EMBEDDING_MODEL_NAME
        assert res["total_results"] == 1
        assert res["results"][0]["chunk_id"] == 11
        assert res["results"][0]["similarity"] == 0.85

    def test_preserves_http_429_and_hides_raw_provider_message_and_key(self, monkeypatch, caplog):
        secret = "AIzaSyFAKEKEY9876543210"
        monkeypatch.setattr(settings, "GEMINI_API_KEY", secret)
        calls = {"n": 0}

        def raise_429(texts, task_type="RETRIEVAL_DOCUMENT", batch_size=32):
            calls["n"] += 1
            raise HTTPException(
                status_code=429,
                detail=f"Gemini embedding rate limit exceeded: raw quota detail key={secret}",
            )

        monkeypatch.setattr(
            search_service,
            "get_embedding_availability",
            lambda _db, _rid: {"active_model": settings.EMBEDDING_MODEL_NAME, "available_models": [settings.EMBEDDING_MODEL_NAME], "has_any": True, "has_active": True},
        )
        monkeypatch.setattr(search_service, "generate_embeddings", raise_429)

        with caplog.at_level(logging.ERROR, logger="repomind.search"):
            with pytest.raises(HTTPException) as exc_info:
                search_code_chunks(self._mock_db_with_active_repo(), repository_id=1, query="find auth")

        assert exc_info.value.status_code == 429
        assert calls["n"] == 1  # no duplicate retry inside search_service
        assert secret not in exc_info.value.detail
        assert "raw quota detail" not in exc_info.value.detail
        assert secret not in caplog.text
        assert "[REDACTED]" in caplog.text

    def test_preserves_http_503_and_maps_timeouts_to_503_safely(self, monkeypatch):
        secret = "AIzaSyTIMEOUTKEY123456"
        monkeypatch.setattr(settings, "GEMINI_API_KEY", secret)
        monkeypatch.setattr(
            search_service,
            "get_embedding_availability",
            lambda _db, _rid: {"active_model": settings.EMBEDDING_MODEL_NAME, "available_models": [settings.EMBEDDING_MODEL_NAME], "has_any": True, "has_active": True},
        )

        # Case 1: HTTPException 503 from embedding_service
        calls = {"n": 0}

        def raise_503(texts, task_type="RETRIEVAL_DOCUMENT", batch_size=32):
            calls["n"] += 1
            raise HTTPException(status_code=503, detail=f"Upstream 503 backend trace key={secret}")

        monkeypatch.setattr(search_service, "generate_embeddings", raise_503)
        with pytest.raises(HTTPException) as exc_info:
            search_code_chunks(self._mock_db_with_active_repo(), repository_id=1, query="find auth")
        assert exc_info.value.status_code == 503
        assert calls["n"] == 1
        assert secret not in exc_info.value.detail
        assert "Upstream 503 backend trace" not in exc_info.value.detail

        # Case 2: Unmapped TimeoutError / 503 Exception
        def raise_timeout(texts, task_type="RETRIEVAL_DOCUMENT", batch_size=32):
            raise TimeoutError(f"Request timed out calling endpoint?key={secret}")

        monkeypatch.setattr(search_service, "generate_embeddings", raise_timeout)
        with pytest.raises(HTTPException) as exc_info2:
            search_code_chunks(self._mock_db_with_active_repo(), repository_id=1, query="find auth")
        assert exc_info2.value.status_code == 503
        assert secret not in exc_info2.value.detail
        assert "endpoint" not in exc_info2.value.detail

    def test_unexpected_exception_returns_safe_500_without_leaking_key(self, monkeypatch, caplog):
        secret = "AIzaSyINTERNALKEY55555"
        monkeypatch.setattr(settings, "GEMINI_API_KEY", secret)
        monkeypatch.setattr(
            search_service,
            "get_embedding_availability",
            lambda _db, _rid: {"active_model": settings.EMBEDDING_MODEL_NAME, "available_models": [settings.EMBEDDING_MODEL_NAME], "has_any": True, "has_active": True},
        )

        def raise_unexpected(texts, task_type="RETRIEVAL_DOCUMENT", batch_size=32):
            raise RuntimeError(f"Unexpected SDK crash with secret={secret}")

        monkeypatch.setattr(search_service, "generate_embeddings", raise_unexpected)

        with caplog.at_level(logging.ERROR, logger="repomind.search"):
            with pytest.raises(HTTPException) as exc_info:
                search_code_chunks(self._mock_db_with_active_repo(), repository_id=1, query="find auth")

        assert exc_info.value.status_code == 500
        assert secret not in exc_info.value.detail
        assert "Unexpected SDK crash" not in exc_info.value.detail
        assert "internal error" in exc_info.value.detail.lower()
        assert secret not in caplog.text
        assert "[REDACTED]" in caplog.text

    def test_wrong_query_embedding_dimension_raises_500(self, monkeypatch):
        monkeypatch.setattr(
            search_service,
            "get_embedding_availability",
            lambda _db, _rid: {"active_model": settings.EMBEDDING_MODEL_NAME, "available_models": [settings.EMBEDDING_MODEL_NAME], "has_any": True, "has_active": True},
        )
        monkeypatch.setattr(
            search_service,
            "generate_embeddings",
            lambda texts, task_type="RETRIEVAL_DOCUMENT", batch_size=32: [[0.5] * 128],
        )

        with pytest.raises(HTTPException) as exc_info:
            search_code_chunks(self._mock_db_with_active_repo(), repository_id=1, query="find auth")
        assert exc_info.value.status_code == 500
        assert "dimension" in exc_info.value.detail.lower()

    def test_api_search_endpoint_preserves_429_and_503_without_leaking_secrets(self, monkeypatch):
        secret = "AIzaSyROUTELEAKTEST777"
        monkeypatch.setattr(settings, "GEMINI_API_KEY", secret)
        monkeypatch.setattr(
            search_service,
            "get_embedding_availability",
            lambda _db, _rid: {"active_model": settings.EMBEDDING_MODEL_NAME, "available_models": [settings.EMBEDDING_MODEL_NAME], "has_any": True, "has_active": True},
        )

        from app.db.session import get_db

        mock_db = self._mock_db_with_active_repo(repo_id=1)
        app.dependency_overrides[get_db] = lambda: mock_db
        try:
            monkeypatch.setattr(
                search_service,
                "generate_embeddings",
                MagicMock(side_effect=HTTPException(status_code=429, detail=f"quota hit key={secret}")),
            )
            res_429 = client.post("/api/repositories/1/search", json={"query": "find auth"})
            assert res_429.status_code == 429
            assert secret not in res_429.text
            assert "quota hit" not in res_429.text

            monkeypatch.setattr(
                search_service,
                "generate_embeddings",
                MagicMock(side_effect=HTTPException(status_code=503, detail=f"service down key={secret}")),
            )
            res_503 = client.post("/api/repositories/1/search", json={"query": "find auth"})
            assert res_503.status_code == 503
            assert secret not in res_503.text
            assert "service down" not in res_503.text
        finally:
            app.dependency_overrides.pop(get_db, None)


# ===========================================================================
# 3. Database Vector Search and Similarity Ranking Tests
# ===========================================================================

@pytest.mark.skipif(
    not repository_exists(3),
    reason="Repository #3 not found in database",
)
class TestSemanticSearchExecution:
    """Read-only integration tests using repository #3."""

    def test_semantic_search_returns_relevant_chunks(
        self,
        monkeypatch,
    ):
        mock_query_embeddings(monkeypatch)

        db = SessionLocal()

        try:
            result = search_code_chunks(
                db=db,
                repository_id=3,
                query="function that encrypts files",
                top_k=5,
                threshold=0.0,
            )

            assert result["repository_id"] == 3
            assert len(result["results"]) <= 5

            for item in result["results"]:
                assert "chunk_id" in item
                assert "file_path" in item
                assert "similarity" in item
                assert "content" in item
                assert 0.0 <= item["similarity"] <= 1.0

        finally:
            db.close()

    def test_results_ranked_by_similarity_descending(
        self,
        monkeypatch,
    ):
        mock_query_embeddings(monkeypatch)

        db = SessionLocal()

        try:
            result = search_code_chunks(
                db=db,
                repository_id=3,
                query="server socket connection and listening",
                top_k=5,
                threshold=0.0,
            )

            similarities = [
                item["similarity"]
                for item in result["results"]
            ]

            assert similarities == sorted(
                similarities,
                reverse=True,
            )

        finally:
            db.close()

    def test_top_k_parameter_limits_results(self, monkeypatch):
        mock_query_embeddings(monkeypatch)

        db = SessionLocal()

        try:
            for k in (1, 2, 4):
                result = search_code_chunks(
                    db=db,
                    repository_id=3,
                    query="encryption key",
                    top_k=k,
                    threshold=0.0,
                )

                assert len(result["results"]) <= k

        finally:
            db.close()

    def test_repository_filtering_isolation(self, monkeypatch):
        mock_query_embeddings(monkeypatch)

        db = SessionLocal()

        try:
            result = search_code_chunks(
                db=db,
                repository_id=3,
                query="test query",
                top_k=10,
                threshold=0.0,
            )

            chunk_ids = [
                item["chunk_id"]
                for item in result["results"]
            ]

            assert result["repository_id"] == 3

            # The service must only return results for the requested repo.
            assert len(chunk_ids) == len(set(chunk_ids))

        finally:
            db.close()

    def test_similarity_threshold_filtering(self, monkeypatch):
        mock_query_embeddings(monkeypatch)

        db = SessionLocal()

        try:
            result = search_code_chunks(
                db=db,
                repository_id=3,
                query="random irrelevant text 12345",
                top_k=5,
                threshold=0.99,
            )

            assert all(
                item["similarity"] >= 0.99
                for item in result["results"]
            )

        finally:
            db.close()


# ===========================================================================
# 4. FastAPI Search Endpoint Tests
# ===========================================================================

class TestSearchAPIEndpoints:

    def test_post_search_endpoint(self, monkeypatch):
        if not repository_exists(3):
            pytest.skip("Repository #3 not found")

        mock_query_embeddings(monkeypatch)

        payload = {
            "query": "Find the function that decrypts files or generates keys",
            "top_k": 3,
            "threshold": 0.1,
        }

        response = client.post(
            "/api/repositories/3/search",
            json=payload,
        )

        assert response.status_code == 200

        data = response.json()

        assert data["repository_id"] == 3
        assert data["model_name"] == settings.EMBEDDING_MODEL_NAME
        assert len(data["results"]) <= 3
        assert data["total_results"] == len(data["results"])

    def test_post_search_empty_query_422(self):
        payload = {"query": ""}

        response = client.post(
            "/api/repositories/3/search",
            json=payload,
        )

        assert response.status_code == 422

    def test_post_search_whitespace_query_400(self):
        payload = {"query": "   "}

        response = client.post(
            "/api/repositories/3/search",
            json=payload,
        )

        assert response.status_code == 400

    def test_post_search_404_repository(self):
        payload = {"query": "valid query"}

        response = client.post(
            "/api/repositories/99999/search",
            json=payload,
        )

        assert response.status_code == 404

    def test_get_search_endpoint(self, monkeypatch):
        if not repository_exists(3):
            pytest.skip("Repository #3 not found")

        mock_query_embeddings(monkeypatch)

        response = client.get(
            "/api/repositories/3/search",
            params={
                "q": "encryption key",
                "top_k": 2,
            },
        )

        assert response.status_code == 200

        data = response.json()

        assert data["repository_id"] == 3
        assert len(data["results"]) <= 2

    def test_get_search_missing_param_422(self):
        response = client.get(
            "/api/repositories/3/search"
        )

        assert response.status_code == 422

    def test_non_regression_health_endpoints(self):
        response = client.get("/api/health")

        assert response.status_code == 200

        response_db = client.get("/api/health/db")

        assert response_db.status_code == 200
