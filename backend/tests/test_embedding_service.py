"""
Phase 5 — Embedding Generation Unit and Integration Tests

Tests:
1. Meaningful text formatting and truncation strategy.
2. Model loading, singleton caching, and 384-dimensional vector verification.
3. Database persistence with pgvector and relationship to CodeChunk.
4. Duplicate prevention & idempotency (re-embedding replaces old vectors without uq_chunk_model violations).
5. Graceful error handling for missing chunks and non-existent repositories.
6. Embedding status and pagination endpoints.
7. Non-regression of existing health and repository endpoints.

Run with:
    cd backend
    .\\venv\\Scripts\\Activate.ps1
    pytest tests/test_embedding_service.py -v
"""

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.db.session import SessionLocal
from app.main import app
from app.models.code_chunk import CodeChunk
from app.models.embedding import Embedding
from app.models.file import File
from app.models.repository import Repository
from app.services.embedding_service import (
    MAX_CODE_CHARS,
    format_chunk_for_embedding,
    generate_repository_embeddings,
    get_embedding_model,
    get_repository_embedding_status,
    get_repository_embeddings_list,
)

client = TestClient(app)


# ===========================================================================
# 1. Text Formatting & Truncation Strategy Tests
# ===========================================================================

class TestEmbeddingFormatting:
    """Tests for structured text input formatting and truncation."""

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
        long_content = "x = 1\n" * 1000  # 6000 chars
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
        # Code section should be capped around 500 chars + suffix + header
        assert len(text) < 1000


# ===========================================================================
# 2. Model Loading & Vector Dimension Tests
# ===========================================================================

class TestModelLoading:
    """Tests for SentenceTransformer model loading and caching."""

    def test_model_dimension(self):
        model = get_embedding_model("all-MiniLM-L6-v2")
        dim = model.get_sentence_embedding_dimension()
        assert dim == 384, f"Expected 384 dimensions, got {dim}"
        assert dim == settings.EMBEDDING_DIMENSION

    def test_model_singleton_caching(self):
        m1 = get_embedding_model("all-MiniLM-L6-v2")
        m2 = get_embedding_model("all-MiniLM-L6-v2")
        assert m1 is m2, "get_embedding_model should return cached singleton"

    def test_single_text_embedding_vector(self):
        model = get_embedding_model("all-MiniLM-L6-v2")
        vec = model.encode("def test(): pass", normalize_embeddings=True)
        assert len(vec) == 384
        # Verify vector is normalized (unit length approximately 1.0)
        norm = sum(x * x for x in vec) ** 0.5
        assert abs(norm - 1.0) < 1e-3


# ===========================================================================
# 3. Error Handling Tests (Missing Chunks & Not Found)
# ===========================================================================

class TestErrorHandling:
    """Tests for error conditions."""

    def test_nonexistent_repository_raises_404(self):
        db = SessionLocal()
        try:
            with pytest.raises(Exception) as exc_info:
                generate_repository_embeddings(db, repository_id=99999)
            assert exc_info.value.status_code == 404
        finally:
            db.close()

    def test_repository_without_chunks_raises_400(self):
        db = SessionLocal()
        try:
            # Repo 2 (octocat/Spoon-Knife) has 0 code chunks
            repo2 = db.query(Repository).filter(Repository.id == 2).first()
            if repo2:
                with pytest.raises(Exception) as exc_info:
                    generate_repository_embeddings(db, repository_id=2)
                assert exc_info.value.status_code == 400
                assert "no code chunks" in exc_info.value.detail.lower()
        finally:
            db.close()


# ===========================================================================
# 4. Database Persistence, pgvector & Deduplication Tests
# ===========================================================================

class TestDatabasePersistenceAndDeduplication:
    """Integration tests on database using real repository chunks."""

    def test_generate_and_persist_embeddings(self):
        db = SessionLocal()
        try:
            # Use repository 3 (soujanya056/Ransomware-Simulation) which has 15 chunks
            repo = db.query(Repository).filter(Repository.id == 3).first()
            if not repo:
                pytest.skip("Repository #3 not found in DB")

            chunk_count = (
                db.query(CodeChunk)
                .join(File, CodeChunk.file_id == File.id)
                .filter(File.repository_id == 3)
                .count()
            )
            assert chunk_count > 0, "Repo #3 must have code chunks to test"

            # Generate embeddings
            result = generate_repository_embeddings(db, repository_id=3)
            assert result["status"] == "completed"
            assert result["dimension"] == 384
            assert result["chunks_embedded"] == chunk_count
            assert result["total_chunks"] == chunk_count
            assert result["model_name"] == "all-MiniLM-L6-v2"

            # Verify persisted records in pgvector embeddings table
            chunk_ids = [
                row[0]
                for row in db.query(CodeChunk.id)
                .join(File, CodeChunk.file_id == File.id)
                .filter(File.repository_id == 3)
                .all()
            ]
            embeddings = (
                db.query(Embedding)
                .filter(Embedding.chunk_id.in_(chunk_ids))
                .all()
            )
            assert len(embeddings) == chunk_count

            # Verify vector dimension and pgvector storage
            first_emb = embeddings[0]
            assert len(first_emb.vector) == 384
            assert first_emb.model_name == "all-MiniLM-L6-v2"
            assert first_emb.chunk_id in chunk_ids

            # Verify relationship back to CodeChunk
            assert first_emb.chunk is not None
            assert first_emb.chunk.id == first_emb.chunk_id
        finally:
            db.close()

    def test_duplicate_prevention_on_regeneration(self):
        """Calling embed again must replace old vectors and NOT create duplicates."""
        db = SessionLocal()
        try:
            repo = db.query(Repository).filter(Repository.id == 3).first()
            if not repo:
                pytest.skip("Repository #3 not found in DB")

            chunk_count = (
                db.query(CodeChunk)
                .join(File, CodeChunk.file_id == File.id)
                .filter(File.repository_id == 3)
                .count()
            )

            # Re-generate embeddings (second run)
            result = generate_repository_embeddings(db, repository_id=3)
            assert result["chunks_embedded"] == chunk_count

            # Query database again: count must still be exactly chunk_count, NOT 2x
            chunk_ids = [
                row[0]
                for row in db.query(CodeChunk.id)
                .join(File, CodeChunk.file_id == File.id)
                .filter(File.repository_id == 3)
                .all()
            ]
            total_embeddings = (
                db.query(Embedding)
                .filter(
                    Embedding.chunk_id.in_(chunk_ids),
                    Embedding.model_name == "all-MiniLM-L6-v2",
                )
                .count()
            )
            assert total_embeddings == chunk_count, (
                f"Expected exactly {chunk_count} embeddings after re-run, got {total_embeddings}"
            )
        finally:
            db.close()

    def test_status_inspection_service(self):
        db = SessionLocal()
        try:
            status = get_repository_embedding_status(db, repository_id=3)
            assert status["repository_id"] == 3
            assert status["dimension"] == 384
            assert status["total_chunks"] == 15
            assert status["embedded_chunks"] == 15
            assert status["is_fully_embedded"] is True
        finally:
            db.close()

    def test_embeddings_list_service(self):
        db = SessionLocal()
        try:
            total, items = get_repository_embeddings_list(db, repository_id=3, limit=5)
            assert total == 15
            assert len(items) == 5
            first = items[0]
            assert "chunk_id" in first
            assert "file_path" in first
            assert "model_name" in first
            assert first["model_name"] == "all-MiniLM-L6-v2"
        finally:
            db.close()


# ===========================================================================
# 5. FastAPI Endpoints Integration Tests
# ===========================================================================

class TestEmbeddingAPIEndpoints:
    """End-to-end integration tests using FastAPI TestClient."""

    def test_health_non_regression(self):
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.json()["status"] == "healthy"

    def test_db_health_non_regression(self):
        res = client.get("/api/health/db")
        assert res.status_code == 200
        assert res.json()["database"] == "connected"

    def test_get_embedding_status_api(self):
        res = client.get("/api/repositories/3/embeddings/status")
        assert res.status_code == 200
        data = res.json()
        assert data["repository_id"] == 3
        assert data["dimension"] == 384
        assert data["total_chunks"] == 15
        assert data["embedded_chunks"] == 15
        assert data["is_fully_embedded"] is True

    def test_get_embeddings_list_api(self):
        res = client.get("/api/repositories/3/embeddings?limit=5&offset=0")
        assert res.status_code == 200
        data = res.json()
        assert data["total"] == 15
        assert len(data["embeddings"]) == 5
        assert data["embeddings"][0]["model_name"] == "all-MiniLM-L6-v2"

    def test_post_embed_api(self):
        res = client.post("/api/repositories/3/embed", json={})
        assert res.status_code == 200
        data = res.json()
        assert data["repository_id"] == 3
        assert data["dimension"] == 384
        assert data["chunks_embedded"] == 15
        assert data["status"] == "completed"

    def test_repositories_list_includes_embedding_count(self):
        res = client.get("/api/repositories")
        assert res.status_code == 200
        repos = res.json()
        repo3 = next((r for r in repos if r["id"] == 3), None)
        assert repo3 is not None
        assert repo3["chunk_count"] == 15
        assert repo3["embedding_count"] == 15
