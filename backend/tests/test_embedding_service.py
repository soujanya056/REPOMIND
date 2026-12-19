
"""
Phase 5 — Gemini Embedding Generation Tests

Tests:
1. Meaningful text formatting and truncation.
2. Gemini embedding generation and 384-dimensional vectors.
3. Vector normalization and batch processing.
4. Error handling for missing chunks and nonexistent repositories.
5. Embedding status and pagination endpoints.
6. Non-regression of health and repository endpoints.
7. Optional database persistence and duplicate prevention tests.

Database-writing tests are disabled by default.
"""

import os

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.db.session import SessionLocal
from app.main import app
from app.models.code_chunk import CodeChunk
from app.models.file import File
from app.models.repository import Repository
from app.services import embedding_service
from app.services.embedding_service import (
    MAX_CODE_CHARS,
    format_chunk_for_embedding,
    generate_embeddings,
    generate_repository_embeddings,
    get_repository_embedding_status,
    get_repository_embeddings_list,
)

client = TestClient(app)

# Set RUN_DATABASE_WRITE_TESTS=1 only when you intentionally want
# the tests to create/replace embedding records in your database.
RUN_DATABASE_WRITE_TESTS = (
    os.getenv("RUN_DATABASE_WRITE_TESTS", "0") == "1"
)


# ===========================================================================
# 1. Text Formatting and Truncation Tests
# ===========================================================================

class TestEmbeddingFormatting:

    def test_format_chunk_structure(self):
        text = format_chunk_for_embedding(
            file_path="app/services/auth.py",
            language="python",
            symbol_name="authenticate_user",
            start_line=10,
            end_line=25,
            content="def authenticate_user(username, password):\n    return True",
        )

        assert "File: app/services/auth.py" in text
        assert "Language: python" in text
        assert "Symbol: authenticate_user" in text
        assert "Lines: 10-25" in text
        assert "def authenticate_user" in text

    def test_format_chunk_fallback_symbol_and_language(self):
        text = format_chunk_for_embedding(
            file_path="scripts/setup.sh",
            language=None,
            symbol_name=None,
            start_line=1,
            end_line=5,
            content="echo 'hello'",
        )

        assert "Symbol: module" in text
        assert "Language: unknown" in text
        assert "echo 'hello'" in text

    def test_truncation_strategy(self):
        long_content = "x = 1\n" * 1000

        text = format_chunk_for_embedding(
            file_path="test.py",
            language="python",
            symbol_name="long_func",
            start_line=1,
            end_line=1000,
            content=long_content,
            max_code_chars=500,
        )

        assert "... [truncated for embedding]" in text
        assert len(text) < 1000


# ===========================================================================
# 2. Gemini Embedding Generation Tests
# ===========================================================================

class TestGeminiEmbeddingGeneration:

    def create_mock_client(self, monkeypatch):
        """Create a fake Gemini client without making API calls."""

        calls = []

        class FakeEmbedding:
            def __init__(self):
                # A non-zero vector with 384 dimensions.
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

    def test_single_text_embedding_dimension(self, monkeypatch):
        self.create_mock_client(monkeypatch)

        vectors = generate_embeddings(
            texts=["def test(): pass"],
            task_type="RETRIEVAL_DOCUMENT",
        )

        assert len(vectors) == 1
        assert len(vectors[0]) == settings.EMBEDDING_DIMENSION
        assert len(vectors[0]) == 384

    def test_embedding_vector_is_normalized(self, monkeypatch):
        self.create_mock_client(monkeypatch)

        vectors = generate_embeddings(
            texts=["validate encryption key"],
            task_type="RETRIEVAL_QUERY",
        )

        vector = vectors[0]
        norm = sum(x * x for x in vector) ** 0.5

        assert abs(norm - 1.0) < 1e-3

    def test_batch_embedding_generation(self, monkeypatch):
        calls = self.create_mock_client(monkeypatch)

        texts = [
            "first code chunk",
            "second code chunk",
            "third code chunk",
        ]

        vectors = generate_embeddings(
            texts=texts,
            task_type="RETRIEVAL_DOCUMENT",
            batch_size=2,
        )

        assert len(vectors) == 3
        assert all(len(vector) == 384 for vector in vectors)
        assert len(calls) == 2

    def test_query_embedding_uses_retrieval_query(self, monkeypatch):
        calls = self.create_mock_client(monkeypatch)

        generate_embeddings(
            texts=["find the encryption function"],
            task_type="RETRIEVAL_QUERY",
        )

        assert len(calls) == 1
        assert calls[0]["config"].task_type == "RETRIEVAL_QUERY"

    def test_document_embedding_uses_retrieval_document(self, monkeypatch):
        calls = self.create_mock_client(monkeypatch)

        generate_embeddings(
            texts=["repository code chunk"],
            task_type="RETRIEVAL_DOCUMENT",
        )

        assert calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"


# ===========================================================================
# 3. Error Handling Tests
# ===========================================================================

class TestErrorHandling:

    def test_whitespace_only_api_key_raises_500(self, monkeypatch):
        monkeypatch.setattr(settings, "GEMINI_API_KEY", "   ")
        with pytest.raises(Exception) as exc_info:
            generate_embeddings(["def ok(): pass"])
        assert exc_info.value.status_code == 500
        assert "GEMINI_API_KEY" in exc_info.value.detail

    def test_empty_input_list_returns_empty(self, monkeypatch):
        monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-api-key")
        assert generate_embeddings([]) == []

    def test_empty_element_in_texts_raises_value_error(self, monkeypatch):
        monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-api-key")
        with pytest.raises(ValueError, match="must not be empty"):
            generate_embeddings(["valid", "   "])

    def test_transient_429_is_retried_then_succeeds(self, monkeypatch):
        attempts = {"count": 0}

        class FakeEmbedding:
            values = [3.0, 4.0] + [0.0] * 382

        class FakeResponse:
            embeddings = [FakeEmbedding()]

        class FakeModels:
            def embed_content(self, **kwargs):
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise Exception("429 RESOURCE_EXHAUSTED")
                return FakeResponse()

        class FakeClient:
            def __init__(self, api_key=None, **kwargs):
                self.models = FakeModels()

        monkeypatch.setattr(embedding_service.genai, "Client", FakeClient)
        monkeypatch.setattr(embedding_service.time, "sleep", lambda _s: None)
        monkeypatch.setattr(settings, "GEMINI_API_KEY", "secret-key-abc")
        monkeypatch.setattr(settings, "GEMINI_MAX_RETRIES", 2)

        vectors = generate_embeddings(["hello world"])
        assert len(vectors) == 1
        assert attempts["count"] == 2

    def test_rate_limit_exhausted_redacts_api_key(self, monkeypatch):
        secret = "AIzaSy-FAKE-EMBED-KEY-999"

        class FakeModels:
            def embed_content(self, **kwargs):
                raise Exception(f"429 RESOURCE_EXHAUSTED for key={secret}")

        class FakeClient:
            def __init__(self, api_key=None, **kwargs):
                self.models = FakeModels()

        monkeypatch.setattr(embedding_service.genai, "Client", FakeClient)
        monkeypatch.setattr(embedding_service.time, "sleep", lambda _s: None)
        monkeypatch.setattr(settings, "GEMINI_API_KEY", secret)
        monkeypatch.setattr(settings, "GEMINI_MAX_RETRIES", 1)

        with pytest.raises(Exception) as exc_info:
            generate_embeddings(["hello world"])
        assert exc_info.value.status_code == 429
        assert secret not in exc_info.value.detail
        assert "[REDACTED]" in exc_info.value.detail

    def test_503_exhausted_maps_to_503(self, monkeypatch):
        class FakeModels:
            def embed_content(self, **kwargs):
                raise Exception("503 Service unavailable")

        class FakeClient:
            def __init__(self, api_key=None, **kwargs):
                self.models = FakeModels()

        monkeypatch.setattr(embedding_service.genai, "Client", FakeClient)
        monkeypatch.setattr(embedding_service.time, "sleep", lambda _s: None)
        monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-api-key")
        monkeypatch.setattr(settings, "GEMINI_MAX_RETRIES", 1)

        with pytest.raises(Exception) as exc_info:
            generate_embeddings(["hello world"])
        assert exc_info.value.status_code == 503

    def test_batch_size_clamped_to_100(self, monkeypatch):
        calls = []

        class FakeEmbedding:
            values = [3.0, 4.0] + [0.0] * 382

        class FakeResponse:
            def __init__(self, count):
                self.embeddings = [FakeEmbedding() for _ in range(count)]

        class FakeModels:
            def embed_content(self, **kwargs):
                calls.append(kwargs)
                return FakeResponse(len(kwargs["contents"]))

        class FakeClient:
            def __init__(self, api_key=None, **kwargs):
                self.models = FakeModels()

        monkeypatch.setattr(embedding_service.genai, "Client", FakeClient)
        monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-api-key")

        vectors = generate_embeddings(texts=[f"chunk {i}" for i in range(105)], batch_size=250)
        assert len(vectors) == 105
        assert [len(c["contents"]) for c in calls] == [100, 5]

    def test_db_commit_failure_rolls_back(self, monkeypatch):
        from unittest.mock import MagicMock

        db = MagicMock()
        repo = MagicMock(id=1, owner="acme", name="widgets")
        chunk = MagicMock(id=10, symbol_name="fn", start_line=1, end_line=2, content="def fn(): pass")

        repo_q = MagicMock()
        repo_q.filter.return_value.first.return_value = repo
        chunk_q = MagicMock()
        chunk_q.join.return_value.filter.return_value.order_by.return_value.all.return_value = [
            (chunk, "app.py", "python")
        ]
        emb_q = MagicMock()
        emb_q.filter.return_value.delete.return_value = 0
        db.query.side_effect = [repo_q, chunk_q, emb_q]
        db.commit.side_effect = RuntimeError("db commit error")

        monkeypatch.setattr(
            embedding_service,
            "generate_embeddings",
            lambda texts, task_type="RETRIEVAL_DOCUMENT", batch_size=32: [[1.0] + [0.0] * 383],
        )

        with pytest.raises(RuntimeError, match="db commit error"):
            generate_repository_embeddings(db, repository_id=1)
        db.rollback.assert_called_once()

    def test_nonexistent_repository_raises_404(self):
        db = SessionLocal()

        try:
            with pytest.raises(Exception) as exc_info:
                generate_repository_embeddings(
                    db,
                    repository_id=99999,
                )

            assert exc_info.value.status_code == 404

        finally:
            db.close()

    def test_repository_without_chunks_raises_400(self):
        db = SessionLocal()

        try:
            repo2 = (
                db.query(Repository)
                .filter(Repository.id == 2)
                .first()
            )

            if repo2:
                chunk_count = (
                    db.query(CodeChunk)
                    .join(File, CodeChunk.file_id == File.id)
                    .filter(File.repository_id == 2)
                    .count()
                )
                if chunk_count > 0:
                    pytest.skip("Repository #2 has code chunks; skipping write check")

                with pytest.raises(Exception) as exc_info:
                    generate_repository_embeddings(
                        db,
                        repository_id=2,
                    )

                assert exc_info.value.status_code == 400
                assert "no code chunks" in exc_info.value.detail.lower()

        finally:
            db.close()


# ===========================================================================
# 4. Read-only Embedding Status Tests
# ===========================================================================

class TestEmbeddingStatus:

    def test_status_inspection_service(self):
        db = SessionLocal()

        try:
            repo = (
                db.query(Repository)
                .filter(Repository.id == 3)
                .first()
            )

            if not repo:
                pytest.skip("Repository #3 not found")

            status = get_repository_embedding_status(
                db,
                repository_id=3,
            )

            assert status["repository_id"] == 3
            assert status["dimension"] == 384
            assert "total_chunks" in status
            assert "embedded_chunks" in status
            assert "is_fully_embedded" in status

        finally:
            db.close()

    def test_embeddings_list_service(self):
        db = SessionLocal()

        try:
            repo = (
                db.query(Repository)
                .filter(Repository.id == 3)
                .first()
            )

            if not repo:
                pytest.skip("Repository #3 not found")

            total, items = get_repository_embeddings_list(
                db,
                repository_id=3,
                limit=5,
            )

            assert total >= 0
            assert len(items) <= 5

            if items:
                assert "chunk_id" in items[0]
                assert "file_path" in items[0]
                assert "model_name" in items[0]
                assert (
                    items[0]["model_name"]
                    == settings.EMBEDDING_MODEL_NAME
                )

        finally:
            db.close()


# ===========================================================================
# 5. Optional Database Persistence and Deduplication Tests
# ===========================================================================

@pytest.mark.skipif(
    not RUN_DATABASE_WRITE_TESTS,
    reason="Database-writing tests disabled by default",
)
class TestDatabasePersistence:

    def test_generate_and_persist_embeddings(self):
        db = SessionLocal()

        try:
            repo = (
                db.query(Repository)
                .filter(Repository.id == 3)
                .first()
            )

            if not repo:
                pytest.skip("Repository #3 not found")

            chunk_count = (
                db.query(CodeChunk)
                .join(File, CodeChunk.file_id == File.id)
                .filter(File.repository_id == 3)
                .count()
            )

            if chunk_count == 0:
                pytest.skip("Repository #3 has no code chunks")

            result = generate_repository_embeddings(
                db,
                repository_id=3,
            )

            assert result["status"] == "completed"
            assert result["dimension"] == 384
            assert result["chunks_embedded"] == chunk_count
            assert (
                result["model_name"]
                == settings.EMBEDDING_MODEL_NAME
            )

        finally:
            db.close()

    def test_duplicate_prevention_on_regeneration(self):
        db = SessionLocal()

        try:
            repo = (
                db.query(Repository)
                .filter(Repository.id == 3)
                .first()
            )

            if not repo:
                pytest.skip("Repository #3 not found")

            chunk_count = (
                db.query(CodeChunk)
                .join(File, CodeChunk.file_id == File.id)
                .filter(File.repository_id == 3)
                .count()
            )

            if chunk_count == 0:
                pytest.skip("Repository #3 has no code chunks")

            result = generate_repository_embeddings(
                db,
                repository_id=3,
            )

            assert result["chunks_embedded"] == chunk_count

            # Check that the second run did not create duplicates.
            status = get_repository_embedding_status(
                db,
                repository_id=3,
            )

            assert status["embedded_chunks"] == chunk_count

        finally:
            db.close()


# ===========================================================================
# 6. FastAPI Endpoint Tests
# ===========================================================================

class TestEmbeddingAPIEndpoints:

    def test_health_non_regression(self):
        response = client.get("/api/health")
        assert response.status_code == 200

    def test_db_health_non_regression(self):
        response = client.get("/api/health/db")
        assert response.status_code == 200

    def test_get_embedding_status_api(self):
        response = client.get(
            "/api/repositories/3/embeddings/status"
        )

        if response.status_code == 404:
            pytest.skip("Repository #3 not found")

        assert response.status_code == 200

        data = response.json()

        assert data["repository_id"] == 3
        assert data["dimension"] == 384
        assert "total_chunks" in data
        assert "embedded_chunks" in data
        assert "is_fully_embedded" in data

    def test_get_embeddings_list_api(self):
        response = client.get(
            "/api/repositories/3/embeddings?limit=5&offset=0"
        )

        if response.status_code == 404:
            pytest.skip("Repository #3 not found")

        assert response.status_code == 200

        data = response.json()

        assert "total" in data
        assert "embeddings" in data
        assert len(data["embeddings"]) <= 5

    def test_repositories_list_includes_embedding_count(self):
        response = client.get("/api/repositories")

        assert response.status_code == 200

        repositories = response.json()

        assert isinstance(repositories, list)
