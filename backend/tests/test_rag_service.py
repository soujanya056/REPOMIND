"""
Unit and Integration Tests for RepoMind RAG Service & Code Assistant (Phase 7)
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from app.db.session import SessionLocal
from app.llm.base import BaseLLMProvider, LLMResponse, ProviderHealthStatus
from app.llm.exceptions import LLMAuthenticationError, LLMConfigurationError, LLMError
from app.llm.factory import _PROVIDER_INSTANCES
from app.main import app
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


@pytest.fixture
def db_session():
    """Database session fixture."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def indexed_repo_id(db_session):
    """Find a repository that has indexed embeddings (Repo 3 or 5)."""
    from app.models.code_chunk import CodeChunk
    from app.models.embedding import Embedding
    from app.models.file import File
    emb = db_session.query(Embedding).join(CodeChunk).join(File).first()
    if emb and emb.chunk and emb.chunk.file:
        return emb.chunk.file.repository_id
    pytest.skip("No repository with embeddings found in database")


@pytest.fixture
def empty_repo_id(db_session):
    """Find a repository with 0 chunks/embeddings (e.g. Repo 2)."""
    repos = db_session.query(Repository).all()
    from app.models.code_chunk import CodeChunk
    from app.models.file import File
    for r in repos:
        count = db_session.query(CodeChunk).join(File).filter(File.repository_id == r.id).count()
        if count == 0:
            return r.id
    pytest.skip("No empty repository found in database")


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


class TestRAGExecutionWithMockProvider:
    """Test full RAG generation and citation grounding."""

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
