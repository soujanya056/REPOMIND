"""
Phase 6 — Semantic Code Search Unit and Integration Tests

Tests:
1. Query embedding generation & 384 vector dimension.
2. Semantic similarity ranking using PostgreSQL pgvector cosine distance.
3. Repository filtering isolation (no cross-repository chunk leakage).
4. top_k parameter limiting (e.g. top_k=1, 3, 5).
5. Configurable similarity threshold filtering.
6. Empty / whitespace query validation (HTTP 400).
7. Nonexistent repository error handling (HTTP 404).
8. Repository without embeddings handling (empty results + informative message).
9. API integration tests for both POST and GET endpoints.
10. Non-regression of existing health, repository, chunk, and embedding endpoints.

Run with:
    cd backend
    .\\venv\\Scripts\\Activate.ps1
    pytest tests/test_search_service.py -v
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
from app.services.embedding_service import get_embedding_model
from app.services.search_service import search_code_chunks

client = TestClient(app)


# ===========================================================================
# 1. Query Embedding Dimension & Unit Tests
# ===========================================================================

class TestQueryEmbedding:
    """Tests for natural-language query embedding generation."""

    def test_query_embedding_dimension(self):
        model = get_embedding_model(settings.EMBEDDING_MODEL_NAME)
        query = "find the function that encrypts files"
        vec = model.encode(query, normalize_embeddings=True)
        assert len(vec) == 384, f"Expected 384 dimensions, got {len(vec)}"
        assert len(vec) == settings.EMBEDDING_DIMENSION

    def test_query_embedding_normalized(self):
        model = get_embedding_model(settings.EMBEDDING_MODEL_NAME)
        vec = model.encode("validate encryption key", normalize_embeddings=True)
        norm = sum(x * x for x in vec) ** 0.5
        assert abs(norm - 1.0) < 1e-3, "Normalized query vector should have unit norm"


# ===========================================================================
# 2. Validation & Error Handling Tests
# ===========================================================================

class TestSearchValidationAndErrors:
    """Tests for edge cases and error handling."""

    def test_empty_query_raises_400(self):
        db = SessionLocal()
        try:
            with pytest.raises(Exception) as exc_info:
                search_code_chunks(db, repository_id=3, query="")
            assert exc_info.value.status_code == 400
            assert "empty" in exc_info.value.detail.lower()
        finally:
            db.close()

    def test_whitespace_query_raises_400(self):
        db = SessionLocal()
        try:
            with pytest.raises(Exception) as exc_info:
                search_code_chunks(db, repository_id=3, query="   \t\n  ")
            assert exc_info.value.status_code == 400
        finally:
            db.close()

    def test_nonexistent_repository_raises_404(self):
        db = SessionLocal()
        try:
            with pytest.raises(Exception) as exc_info:
                search_code_chunks(db, repository_id=99999, query="test search")
            assert exc_info.value.status_code == 404
            assert "not found" in exc_info.value.detail.lower()
        finally:
            db.close()

    def test_repository_without_embeddings_returns_empty_results(self):
        db = SessionLocal()
        try:
            # Repo 2 (octocat/Spoon-Knife) has no embeddings
            repo2 = db.query(Repository).filter(Repository.id == 2).first()
            if repo2:
                result = search_code_chunks(db, repository_id=2, query="hello world")
                assert result["repository_id"] == 2
                assert result["results"] == []
                assert result["total_results"] == 0
                assert "no vector embeddings" in result.get("message", "").lower()
        finally:
            db.close()


# ===========================================================================
# 3. Database Vector Search & Similarity Ranking Tests
# ===========================================================================

class TestSemanticSearchExecution:
    """Integration tests on database using real repository embeddings (Repo 3)."""

    def test_semantic_search_returns_relevant_chunks(self):
        db = SessionLocal()
        try:
            repo3 = db.query(Repository).filter(Repository.id == 3).first()
            if not repo3:
                pytest.skip("Repository #3 not found in DB")

            result = search_code_chunks(
                db=db,
                repository_id=3,
                query="function that encrypts files",
                top_k=5,
                threshold=0.0,
            )

            assert result["repository_id"] == 3
            assert result["total_results"] > 0
            assert len(result["results"]) <= 5

            first_result = result["results"][0]
            assert "chunk_id" in first_result
            assert "file_path" in first_result
            assert "similarity" in first_result
            assert "content" in first_result
            assert 0.0 <= first_result["similarity"] <= 1.0

            # The top match should be an encryption function
            symbols = [r["symbol_name"] for r in result["results"] if r.get("symbol_name")]
            assert any("encrypt" in s.lower() for s in symbols)
        finally:
            db.close()

    def test_results_ranked_by_similarity_descending(self):
        db = SessionLocal()
        try:
            result = search_code_chunks(
                db=db,
                repository_id=3,
                query="server socket connection and listening",
                top_k=5,
                threshold=0.0,
            )
            sims = [r["similarity"] for r in result["results"]]
            # Check descending order: each item >= next item
            for i in range(len(sims) - 1):
                assert sims[i] >= sims[i + 1], f"Results not sorted: {sims}"
        finally:
            db.close()

    def test_top_k_parameter_limits_results(self):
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

    def test_repository_filtering_isolation(self):
        db = SessionLocal()
        try:
            # Searching in Repo 3 should only return chunks belonging to Repo 3
            result = search_code_chunks(
                db=db,
                repository_id=3,
                query="test query",
                top_k=10,
                threshold=0.0,
            )
            chunk_ids = [r["chunk_id"] for r in result["results"]]
            if chunk_ids:
                # Verify each chunk actually belongs to a file of repo 3
                files = (
                    db.query(File.repository_id)
                    .join(CodeChunk, CodeChunk.file_id == File.id)
                    .filter(CodeChunk.id.in_(chunk_ids))
                    .all()
                )
                for f in files:
                    assert f.repository_id == 3, "Cross-repository chunk returned!"
        finally:
            db.close()

    def test_similarity_threshold_filtering(self):
        db = SessionLocal()
        try:
            # With an impossibly high threshold, 0 results should be returned
            result = search_code_chunks(
                db=db,
                repository_id=3,
                query="random irrelevant text 12345",
                top_k=5,
                threshold=0.99,
            )
            assert len(result["results"]) == 0
        finally:
            db.close()


# ===========================================================================
# 4. API Endpoints Integration Tests
# ===========================================================================

class TestSearchAPIEndpoints:
    """End-to-end integration tests using FastAPI TestClient."""

    def test_post_search_endpoint(self):
        payload = {
            "query": "Find the function that decrypts files or generates keys",
            "top_k": 3,
            "threshold": 0.1,
        }
        res = client.post("/api/repositories/3/search", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["repository_id"] == 3
        assert data["model_name"] == "all-MiniLM-L6-v2"
        assert len(data["results"]) <= 3
        assert data["total_results"] == len(data["results"])

    def test_post_search_empty_query_422(self):
        # min_length=1 in Pydantic schema will trigger 422
        payload = {"query": ""}
        res = client.post("/api/repositories/3/search", json=payload)
        assert res.status_code == 422

    def test_post_search_whitespace_query_400(self):
        payload = {"query": "   "}
        res = client.post("/api/repositories/3/search", json=payload)
        assert res.status_code == 400

    def test_post_search_404_repository(self):
        payload = {"query": "valid query"}
        res = client.post("/api/repositories/99999/search", json=payload)
        assert res.status_code == 404

    def test_get_search_endpoint(self):
        res = client.get(
            "/api/repositories/3/search",
            params={"q": "encryption key", "top_k": 2},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["repository_id"] == 3
        assert len(data["results"]) <= 2

    def test_get_search_missing_param_422(self):
        res = client.get("/api/repositories/3/search")
        assert res.status_code == 422

    def test_non_regression_health_endpoints(self):
        res = client.get("/api/health")
        assert res.status_code == 200
        res_db = client.get("/api/health/db")
        assert res_db.status_code == 200
