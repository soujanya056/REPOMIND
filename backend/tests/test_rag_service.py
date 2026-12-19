"""
Unit and Integration Tests for RepoMind RAG Service & Code Assistant (Phase 7)
"""

import json
import math
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.db.session import get_db
from app.llm.base import BaseLLMProvider, LLMResponse, ProviderHealthStatus
from app.llm.exceptions import LLMAuthenticationError, LLMConfigurationError, LLMError
from app.llm.factory import _PROVIDER_INSTANCES
from app.main import app
from app.models.code_chunk import CodeChunk
from app.models.embedding import Embedding
from app.models.file import File
from app.models.repository import Repository
from app.services.rag_service import (
    ask_repository,
    build_rag_context,
    build_system_prompt,
    stream_repository_chat,
)

client = TestClient(app)


class MockTestProvider(BaseLLMProvider):
    """Mock provider for unit testing RAG workflows without live API calls."""

    def __init__(self, answer_text: str = "This is a verified answer based on [1]."):
        self._answer_text = answer_text
        self.last_prompt = None
        self.last_system_prompt = None
        self.last_conversation_history = None

    @property
    def provider_name(self) -> str:
        return "mock_provider"

    @property
    def model_name(self) -> str:
        return "mock-model-v1"

    @property
    def is_configured(self) -> bool:
        return True

    async def generate(self, prompt, system_prompt=None, conversation_history=None, temperature=None, max_output_tokens=None):
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt
        self.last_conversation_history = conversation_history
        return LLMResponse(
            content=self._answer_text,
            model_provider=self.provider_name,
            model_name=self.model_name,
        )

    async def generate_stream(self, prompt, system_prompt=None, conversation_history=None, temperature=None, max_output_tokens=None):
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt
        self.last_conversation_history = conversation_history
        tokens = ["This ", "is ", "a ", "streamed ", "answer ", "based ", "on ", "[1]."]
        for t in tokens:
            yield t

    async def health_check(self):
        return ProviderHealthStatus(
            provider=self.provider_name,
            model=self.model_name,
            configured=True,
            is_available=True,
        )


def _unit_vector(dim: int, weights_by_index: dict[int, float]) -> list[float]:
    """Build a normalized deterministic vector of length `dim` from sparse axis weights."""
    vec = [0.0] * dim
    for idx, weight in weights_by_index.items():
        vec[idx] = float(weight)
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 0.0:
        raise ValueError("Unit vector weights must have positive norm")
    return [x / norm for x in vec]


def _cosine_distance(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute exact pgvector-equivalent cosine distance `1 - cos_sim(a, b)`."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 1.0
    return 1.0 - (dot / (norm_a * norm_b))


_INDEXED_REPO_ID = 101
_EMPTY_REPO_ID = 102

_SYNTHETIC_REPOS = {
    _INDEXED_REPO_ID: SimpleNamespace(
        id=_INDEXED_REPO_ID,
        owner="acme",
        name="crypto-demo",
        github_url="https://github.com/acme/crypto-demo",
        default_branch="main",
        status="indexed",
    ),
    _EMPTY_REPO_ID: SimpleNamespace(
        id=_EMPTY_REPO_ID,
        owner="acme",
        name="empty-demo",
        github_url="https://github.com/acme/empty-demo",
        default_branch="main",
        status="imported",
    ),
}

_SYNTHETIC_FILES = {
    _INDEXED_REPO_ID: [
        SimpleNamespace(id=1, repository_id=_INDEXED_REPO_ID, file_path="src/cipher.py", language="python", file_size=512),
        SimpleNamespace(id=2, repository_id=_INDEXED_REPO_ID, file_path="src/key_utils.py", language="python", file_size=384),
        SimpleNamespace(id=3, repository_id=_INDEXED_REPO_ID, file_path="README.md", language="markdown", file_size=256),
    ],
    _EMPTY_REPO_ID: [],
}


def _synthetic_chunk_records() -> list[dict]:
    """Return deterministic code chunks with unit 384-d vectors aligned to settings."""
    dim = settings.EMBEDDING_DIMENSION
    return [
        {
            "chunk_id": 1,
            "repository_id": _INDEXED_REPO_ID,
            "file_path": "src/cipher.py",
            "language": "python",
            "symbol_name": "encrypt_file",
            "start_line": 10,
            "end_line": 28,
            "content": "def encrypt_file(data: bytes, key: bytes) -> bytes:\n    return aes_gcm_encrypt(data, key)",
            "model_name": settings.EMBEDDING_MODEL_NAME,
            "vector": _unit_vector(dim, {0: 1.0}),
        },
        {
            "chunk_id": 2,
            "repository_id": _INDEXED_REPO_ID,
            "file_path": "src/key_utils.py",
            "language": "python",
            "symbol_name": "verify_key",
            "start_line": 15,
            "end_line": 26,
            "content": "def verify_key(key: bytes) -> bool:\n    return len(key) == 32",
            "model_name": settings.EMBEDDING_MODEL_NAME,
            "vector": _unit_vector(dim, {0: 0.6, 1: 0.8}),
        },
        {
            "chunk_id": 3,
            "repository_id": _INDEXED_REPO_ID,
            "file_path": "src/key_utils.py",
            "language": "python",
            "symbol_name": "generate_key",
            "start_line": 1,
            "end_line": 12,
            "content": "def generate_key() -> bytes:\n    return os.urandom(32)",
            "model_name": settings.EMBEDDING_MODEL_NAME,
            "vector": _unit_vector(dim, {1: 1.0}),
        },
    ]


def _extract_filter_value(criterion) -> tuple[str | None, object]:
    """Read `(column_key, literal_value)` from a simple SQLAlchemy `==` criterion."""
    left = getattr(criterion, "left", None)
    right = getattr(criterion, "right", None)
    key = getattr(left, "key", None) or getattr(left, "name", None)
    value = getattr(right, "value", None)
    return key, value


class _FakeRAGQuery:
    """In-memory SQLAlchemy Query double supporting the read queries in rag/search tests."""

    def __init__(self, entities: tuple):
        self._entities = entities
        self._repo_id: int | None = None
        self._model_name: str | None = None
        self._limit: int | None = None

    def select_from(self, *_args):
        return self

    def join(self, *_args, **_kwargs):
        return self

    def filter(self, *criteria):
        for criterion in criteria:
            key, val = _extract_filter_value(criterion)
            if key in ("id", "repository_id") and val is not None:
                self._repo_id = int(val)
            elif key == "model_name" and val is not None:
                self._model_name = str(val)
        return self

    def order_by(self, *_args):
        return self

    def distinct(self):
        return self

    def limit(self, value: int):
        self._limit = value
        return self

    def first(self):
        if len(self._entities) == 1 and self._entities[0] is Repository and self._repo_id is not None:
            return _SYNTHETIC_REPOS.get(self._repo_id)
        rows = self.all()
        return rows[0] if rows else None

    def scalar(self):
        if self._repo_id == _INDEXED_REPO_ID:
            return len(_synthetic_chunk_records())
        return 0

    def all(self):
        if len(self._entities) == 1 and self._entities[0] is File:
            return list(_SYNTHETIC_FILES.get(self._repo_id, []))

        first_entity = self._entities[0]
        # `get_embedding_availability`: db.query(Embedding.model_name)...
        if getattr(first_entity, "key", None) == "model_name":
            if self._repo_id == _INDEXED_REPO_ID:
                models = sorted({c["model_name"] for c in _synthetic_chunk_records()})
                return [(m,) for m in models]
            return []

        # Vector similarity search: db.query(CodeChunk.id.label("chunk_id"), ..., distance_expr)
        distance_col = self._entities[-1]
        distance_expr = getattr(distance_col, "element", distance_col)
        query_vector = getattr(getattr(distance_expr, "right", None), "value", None)
        chunks = [
            c
            for c in _synthetic_chunk_records()
            if (self._repo_id is None or c["repository_id"] == self._repo_id)
            and (self._model_name is None or c["model_name"] == self._model_name)
        ]
        scored = []
        for c in chunks:
            dist = _cosine_distance(list(query_vector), c["vector"]) if query_vector else 1.0
            scored.append(
                SimpleNamespace(
                    chunk_id=c["chunk_id"],
                    file_path=c["file_path"],
                    language=c["language"],
                    symbol_name=c["symbol_name"],
                    start_line=c["start_line"],
                    end_line=c["end_line"],
                    content=c["content"],
                    distance=dist,
                )
            )
        scored.sort(key=lambda row: row.distance)
        if self._limit is not None:
            scored = scored[: self._limit]
        return scored


class _FakeExecuteResult:
    """Minimal result wrapper for `get_repository_counts` raw SQL calls."""

    def __init__(self, repository_ids):
        self._rows = []
        for rid in repository_ids:
            if rid == _INDEXED_REPO_ID:
                chunks = _synthetic_chunk_records()
                self._rows.append(
                    {
                        "repository_id": rid,
                        "file_count": len(_SYNTHETIC_FILES[_INDEXED_REPO_ID]),
                        "files_supported": 2,
                        "files_parsed": 2,
                        "files_indexed": 2,
                        "chunk_count": len(chunks),
                        "embedding_count": len(chunks),
                        "active_embedding_count": len(chunks),
                    }
                )

    def mappings(self):
        return self._rows


class _FakeRAGSession:
    """Self-contained read-only SQLAlchemy Session double (never touches Neon)."""

    def query(self, *entities):
        return _FakeRAGQuery(entities)

    def execute(self, _statement, params=None):
        repo_ids = (params or {}).get("repository_ids", [])
        return _FakeExecuteResult(repo_ids)

    def close(self):
        pass


@pytest.fixture
def db_session():
    """Self-contained in-memory session fixture (independent of live Neon data)."""
    session = _FakeRAGSession()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def indexed_repo_id():
    """Deterministic synthetic repository ID containing indexed 384-d embeddings."""
    return _INDEXED_REPO_ID


@pytest.fixture
def empty_repo_id():
    """Deterministic synthetic repository ID with 0 chunks and 0 embeddings."""
    return _EMPTY_REPO_ID


class TestRAGContextAndPrompts:
    """Test context formatting and prompt construction."""

    def test_build_rag_context_formatting(self):
        chunks = [
            {
                "file_path": "backend/auth.py",
                "symbol_name": "authenticate_user",
                "start_line": 20,
                "end_line": 45,
                "language": "python",
                "content": "def authenticate_user(token):\n    return verify(token)",
            },
            {
                "file_path": "backend/db.py",
                "symbol_name": "get_db",
                "start_line": 1,
                "end_line": 10,
                "language": "python",
                "content": "def get_db():\n    yield session",
            },
        ]
        context = build_rag_context(chunks)
        assert "[1] File: backend/auth.py | Symbol: authenticate_user | Lines: 20-45 | Language: python" in context
        assert "```python\ndef authenticate_user(token):" in context
        assert "[2] File: backend/db.py | Symbol: get_db | Lines: 1-10 | Language: python" in context

    def test_build_rag_context_empty(self):
        assert build_rag_context([]) == "No code chunks available."

    def test_build_system_prompt_rules(self):
        prompt = build_system_prompt()
        assert "RepoMind AI Assistant" in prompt
        assert "STRICTLY" in prompt
        assert "insufficient evidence" in prompt.lower()
        assert "[1]" in prompt


class TestRAGValidationAndEdgeCases:
    """Test validation errors, empty repos, and missing targets."""

    @pytest.mark.anyio
    async def test_empty_question_raises_400(self, db_session, indexed_repo_id):
        with pytest.raises(Exception) as exc:
            await ask_repository(db_session, indexed_repo_id, "")
        assert exc.value.status_code == 400

    @pytest.mark.anyio
    async def test_whitespace_question_raises_400(self, db_session, indexed_repo_id):
        with pytest.raises(Exception) as exc:
            await ask_repository(db_session, indexed_repo_id, "    ")
        assert exc.value.status_code == 400

    @pytest.mark.anyio
    async def test_nonexistent_repository_raises_404(self, db_session):
        with pytest.raises(Exception) as exc:
            await ask_repository(db_session, 999999, "How does auth work?")
        assert exc.value.status_code == 404

    @pytest.mark.anyio
    async def test_repository_without_embeddings_returns_insufficient_evidence(self, db_session, empty_repo_id):
        mock_provider = MockTestProvider()
        with patch("app.services.rag_service.get_llm_provider", return_value=mock_provider):
            res = await ask_repository(db_session, empty_repo_id, "Explain the architecture")
            assert "insufficient evidence" in res["answer"].lower()
            assert res["sources"] == []
            # Crucial: Provider generate should NOT be called when no chunks exist
            assert mock_provider.last_prompt is None


def _build_deterministic_query_vector() -> list[float]:
    """Return a normalized deterministic 384-d query vector independent of any live DB.

    Produces exact cosine similarities against `_synthetic_chunk_records()`:
      - encrypt_file: 0.60
      - verify_key:   0.36
      - generate_key: 0.00
    """
    return _unit_vector(settings.EMBEDDING_DIMENSION, {0: 0.6, 2: 0.8})


def _patch_rag_external_calls(monkeypatch) -> None:
    """Patch external Gemini embedding generation and GitHub README network calls."""
    from app.services import rag_service, search_service

    query_vector = _build_deterministic_query_vector()
    monkeypatch.setattr(
        search_service,
        "generate_embeddings",
        lambda texts, task_type="RETRIEVAL_DOCUMENT", batch_size=32: [
            list(query_vector) for _ in texts
        ],
    )
    monkeypatch.setattr(rag_service, "fetch_readme", AsyncMock(return_value=None))


class TestRAGExecutionWithMockProvider:
    """Test full RAG generation and citation grounding."""

    @pytest.fixture(autouse=True)
    def _mock_external_calls(self, monkeypatch):
        _patch_rag_external_calls(monkeypatch)

    @pytest.mark.anyio
    async def test_ask_repository_success(self, db_session, indexed_repo_id):
        mock_provider = MockTestProvider("Encryption uses AES-256 as seen in [1].")
        with patch("app.services.rag_service.get_llm_provider", return_value=mock_provider):
            res = await ask_repository(
                db=db_session,
                repository_id=indexed_repo_id,
                question="How does file encryption work?",
                top_k=3,
                threshold=0.10,
            )
            assert res["repository_id"] == indexed_repo_id
            assert res["answer"] == "Encryption uses AES-256 as seen in [1]."
            assert res["model_provider"] == "mock_provider"
            assert res["model_name"] == "mock-model-v1"
            assert len(res["sources"]) > 0

            # Verify prompt received the actual retrieved code context
            assert mock_provider.last_prompt is not None
            assert "Repository Context:" in mock_provider.last_prompt
            assert "### SOURCE CODE CHUNKS" in mock_provider.last_prompt
            assert "[1] File:" in mock_provider.last_prompt

            # Verify source citations contain valid fields
            first_src = res["sources"][0]
            assert first_src.chunk_id > 0
            assert first_src.file_path
            assert first_src.start_line >= 1
            assert first_src.end_line >= first_src.start_line

    @pytest.mark.anyio
    async def test_streaming_repository_chat(self, db_session, indexed_repo_id):
        mock_provider = MockTestProvider()
        with patch("app.services.rag_service.get_llm_provider", return_value=mock_provider):
            events = []
            async for sse_line in stream_repository_chat(
                db=db_session,
                repository_id=indexed_repo_id,
                question="Explain key generation",
                top_k=3,
                threshold=0.10,
            ):
                if sse_line.startswith("data: "):
                    events.append(json.loads(sse_line[6:].strip()))

            assert len(events) >= 3
            assert events[0]["type"] == "start"
            assert events[0]["model_provider"] == "mock_provider"

            token_events = [e for e in events if e["type"] == "token"]
            assert len(token_events) > 0

            done_events = [e for e in events if e["type"] == "done"]
            assert len(done_events) == 1
            assert "sources" in done_events[0]
            assert "metrics" in done_events[0]

    @pytest.mark.anyio
    async def test_multi_turn_conversation_forwarding(self, db_session, indexed_repo_id):
        mock_provider = MockTestProvider()
        with patch("app.services.rag_service.get_llm_provider", return_value=mock_provider):
            history = [
                {"role": "user", "content": "What is this repo?"},
                {"role": "assistant", "content": "It is a Python security tool."},
            ]
            await ask_repository(
                db=db_session,
                repository_id=indexed_repo_id,
                question="Can you explain the main module?",
                conversation_history=history,
                threshold=0.10,
            )
            assert mock_provider.last_conversation_history == history


class TestRAGChatEndpoint:
    """Test POST /api/repositories/{repo_id}/chat endpoint via TestClient."""

    @pytest.fixture(autouse=True)
    def _mock_external_calls(self, monkeypatch, db_session):
        _patch_rag_external_calls(monkeypatch)
        previous_override = app.dependency_overrides.get(get_db)
        app.dependency_overrides[get_db] = lambda: db_session
        try:
            yield
        finally:
            if previous_override is None:
                app.dependency_overrides.pop(get_db, None)
            else:
                app.dependency_overrides[get_db] = previous_override

    def test_post_chat_non_streaming(self, indexed_repo_id):
        mock_provider = MockTestProvider("Detailed grounded answer.")
        with patch("app.services.rag_service.get_llm_provider", return_value=mock_provider):
            payload = {
                "question": "scholarship filtering algorithm",
                "top_k": 3,
                "threshold": 0.05,
                "stream": False,
            }
            res = client.post(f"/api/repositories/{indexed_repo_id}/chat", json=payload)
            assert res.status_code == 200
            data = res.json()
            assert data["repository_id"] == indexed_repo_id
            assert data["answer"] == "Detailed grounded answer."
            assert "sources" in data
            assert "metrics" in data

    def test_post_chat_insufficient_evidence_on_weak_match(self, indexed_repo_id):
        mock_provider = MockTestProvider("Should not be called")
        with patch("app.services.rag_service.get_llm_provider", return_value=mock_provider):
            payload = {
                "question": "completely unrelated astronomy astrophysics telescope question",
                "top_k": 3,
                "threshold": 0.99,  # High threshold guarantees 0 matches
                "stream": False,
            }
            res = client.post(f"/api/repositories/{indexed_repo_id}/chat", json=payload)
            assert res.status_code == 200
            data = res.json()
            assert "insufficient evidence" in data["answer"].lower()
            assert data["sources"] == []

    def test_post_chat_streaming_sse(self, indexed_repo_id):
        mock_provider = MockTestProvider()
        with patch("app.services.rag_service.get_llm_provider", return_value=mock_provider):
            payload = {
                "question": "Explain architecture",
                "top_k": 3,
                "stream": True,
            }
            res = client.post(f"/api/repositories/{indexed_repo_id}/chat", json=payload)
            assert res.status_code == 200
            assert "text/event-stream" in res.headers["content-type"]
            body = res.text
            assert "data: " in body
            assert '"type": "start"' in body
            assert '"type": "done"' in body

    def test_post_chat_missing_question_422(self, indexed_repo_id):
        res = client.post(f"/api/repositories/{indexed_repo_id}/chat", json={"top_k": 3})
        assert res.status_code == 422

    def test_post_chat_whitespace_question_400(self, indexed_repo_id):
        res = client.post(f"/api/repositories/{indexed_repo_id}/chat", json={"question": "   ", "stream": False})
        assert res.status_code == 400

    def test_post_chat_nonexistent_repo_404(self):
        res = client.post("/api/repositories/999999/chat", json={"question": "Test?", "stream": False})
        assert res.status_code == 404
