"""
Isolated tests for the Phase 7 RAG fixes. The database, vector search, README
fetch and LLM are all replaced with mocks, so these tests need no Postgres, no
network and no API key.
"""

import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from app.core.config import settings
from app.llm.base import BaseLLMProvider, LLMResponse, ProviderHealthStatus
from app.llm.exceptions import LLMGenerationError
from app.services import rag_service, search_service
from app.services.rag_context import INSUFFICIENT_EVIDENCE_SENTENCE
from app.services.rag_service import ask_repository, stream_repository_chat

REPO_INFO = {
    "owner": "acme", "name": "widgets", "github_url": "https://github.com/acme/widgets",
    "default_branch": "main", "status": "indexed",
}
FILES = [
    {"file_path": "README.md", "language": "markdown", "file_size": 1024},
    {"file_path": "app/main.py", "language": "python", "file_size": 2048},
]
CHUNK = {
    "chunk_id": 7, "file_path": "app/main.py", "symbol_name": "main", "language": "python",
    "start_line": 1, "end_line": 9, "similarity": 0.42, "content": "def main():\n    return 1",
}
AVAILABLE = {"active_model": "all-MiniLM-L6-v2", "available_models": ["all-MiniLM-L6-v2"],
             "has_any": True, "has_active": True}
MISMATCH = {"active_model": "all-MiniLM-L6-v2", "available_models": ["paraphrase-MiniLM-L6-v2"],
            "has_any": True, "has_active": False}
NONE_AT_ALL = {"active_model": "all-MiniLM-L6-v2", "available_models": [], "has_any": False, "has_active": False}


class FakeProvider(BaseLLMProvider):
    def __init__(self, answer="A grounded answer [1].", usage=None, stream_tokens=None):
        self.answer, self.usage = answer, usage
        self.stream_tokens = ["A ", "grounded ", "answer."] if stream_tokens is None else stream_tokens
        self.calls = 0
        self.last_prompt = self.last_system_prompt = self.last_history = None

    provider_name = property(lambda self: "fake")
    model_name = property(lambda self: "fake-model")
    is_configured = property(lambda self: True)

    async def generate(self, prompt, system_prompt=None, conversation_history=None, temperature=None, max_output_tokens=None):
        self.calls += 1
        self.last_prompt, self.last_system_prompt, self.last_history = prompt, system_prompt, conversation_history
        return LLMResponse(content=self.answer, model_provider="fake", model_name="fake-model", usage=self.usage)

    async def generate_stream(self, prompt, system_prompt=None, conversation_history=None, temperature=None, max_output_tokens=None):
        self.calls += 1
        self.last_prompt, self.last_system_prompt, self.last_history = prompt, system_prompt, conversation_history
        for t in self.stream_tokens:
            yield t

    async def health_check(self):
        return ProviderHealthStatus(provider="fake", model="fake-model", configured=True, is_available=True)


def _search_returning(results, fallback_results=None):
    """search_code_chunks stand-in: threshold 0.0 is the fallback probe."""
    calls = []

    def fake(db, repository_id, query, top_k=5, threshold=None):
        calls.append({"top_k": top_k, "threshold": threshold})
        data = fallback_results if (threshold == 0.0 and fallback_results is not None) else results
        return {"repository_name": "acme/widgets", "results": list(data)}

    fake.calls = calls
    return fake


def _patches(provider, search, availability=AVAILABLE, readme=None):
    return [
        patch.object(rag_service, "get_llm_provider", return_value=provider),
        patch.object(rag_service, "search_code_chunks", search),
        patch.object(rag_service, "get_embedding_availability", return_value=availability),
        patch.object(rag_service, "_load_overview_inputs", return_value=(REPO_INFO, FILES, 5)),
        patch.object(rag_service, "fetch_readme", AsyncMock(return_value=readme)),
    ]


class _Ctx:
    def __init__(self, patches):
        self.patches = patches

    def __enter__(self):
        self.mocks = [p.start() for p in self.patches]
        return self

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()
        return False


def _run_ctx(provider, search, availability=AVAILABLE, readme=None):
    return _Ctx(_patches(provider, search, availability, readme))


async def _collect(gen):
    events = []
    async for line in gen:
        if line.startswith("data: "):
            events.append(json.loads(line[6:].strip()))
    return events


# ---------------------------------------------------------------------------
# Fix 1: embedding model-name consistency between RAG and search
# ---------------------------------------------------------------------------

class TestEmbeddingModelConsistency:
    def test_rag_and_search_share_one_availability_helper(self):
        assert rag_service.get_embedding_availability is search_service.get_embedding_availability

    def test_availability_helper_reports_mismatch(self):
        db = MagicMock()
        chain = db.query.return_value.join.return_value.join.return_value.filter.return_value.distinct.return_value
        chain.all.return_value = [("paraphrase-MiniLM-L6-v2",), ("old-model",)]
        with patch.object(settings, "EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"):
            result = search_service.get_embedding_availability(db, 1)
        assert result["has_any"] is True and result["has_active"] is False
        assert result["available_models"] == ["old-model", "paraphrase-MiniLM-L6-v2"]

    def test_availability_helper_reports_active_model(self):
        db = MagicMock()
        chain = db.query.return_value.join.return_value.join.return_value.filter.return_value.distinct.return_value
        chain.all.return_value = [("all-MiniLM-L6-v2",)]
        with patch.object(settings, "EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"):
            result = search_service.get_embedding_availability(db, 1)
        assert result["has_active"] is True

    def test_search_explains_model_mismatch(self):
        db = MagicMock()
        repo = MagicMock(owner="acme")
        repo.name = "widgets"
        repo.id = 1
        db.query.return_value.filter.return_value.first.return_value = repo
        with patch.object(search_service, "get_embedding_availability", return_value=MISMATCH):
            result = search_service.search_code_chunks(db, 1, "how does it work")
        assert result["results"] == []
        assert "paraphrase-MiniLM-L6-v2" in result["message"]
        assert "EMBEDDING_MODEL_NAME" in result["message"]

    @pytest.mark.anyio
    async def test_rag_reports_mismatch_instead_of_misleading_no_match_message(self):
        provider = FakeProvider()
        with _run_ctx(provider, _search_returning([]), availability=MISMATCH):
            res = await ask_repository(MagicMock(), 1, "How does parsing work?")
        assert "Retrieval is unavailable" in res["answer"]
        assert "paraphrase-MiniLM-L6-v2" in res["answer"]
        assert "No code chunks matched" not in res["answer"]
        assert provider.calls == 0 and res["sources"] == []

    @pytest.mark.anyio
    async def test_rag_without_any_embeddings_keeps_insufficient_evidence_message(self):
        provider = FakeProvider()
        with _run_ctx(provider, _search_returning([]), availability=NONE_AT_ALL):
            res = await ask_repository(MagicMock(), 1, "Explain the architecture")
        assert "insufficient evidence" in res["answer"].lower()
        assert "no vector embeddings" in res["answer"].lower()
        assert provider.calls == 0

    @pytest.mark.anyio
    async def test_stream_reports_mismatch(self):
        provider = FakeProvider()
        with _run_ctx(provider, _search_returning([]), availability=MISMATCH):
            events = await _collect(stream_repository_chat(MagicMock(), 1, "How does parsing work?"))
        text = "".join(e.get("content", "") for e in events if e["type"] == "token")
        assert "Retrieval is unavailable" in text
        assert events[-1]["type"] == "done" and provider.calls == 0


# ---------------------------------------------------------------------------
# Fix 2: threshold configuration is honoured
# ---------------------------------------------------------------------------

class TestThresholdHandling:
    @pytest.mark.anyio
    async def test_specific_question_uses_rag_threshold_and_broad_uses_broad_threshold(self):
        provider = FakeProvider()
        search = _search_returning([CHUNK])
        with patch.object(settings, "RAG_SIMILARITY_THRESHOLD", 0.11), \
                patch.object(settings, "RAG_BROAD_QUERY_THRESHOLD", 0.03), \
                _run_ctx(provider, search):
            res = await ask_repository(MagicMock(), 1, "How does main() work?")
            assert search.calls[-1]["threshold"] == 0.11
            assert res["metrics"]["similarity_threshold"] == 0.11 and res["metrics"]["is_broad_query"] is False
            res = await ask_repository(MagicMock(), 1, "Give me an architecture overview")
            assert search.calls[-1]["threshold"] == 0.03
            assert res["metrics"]["similarity_threshold"] == 0.03 and res["metrics"]["is_broad_query"] is True

    @pytest.mark.anyio
    async def test_explicit_request_threshold_overrides_config(self):
        provider = FakeProvider()
        search = _search_returning([CHUNK])
        with _run_ctx(provider, search):
            await ask_repository(MagicMock(), 1, "How does main() work?", threshold=0.33)
        assert [c["threshold"] for c in search.calls] == [0.33]

    @pytest.mark.anyio
    async def test_fallback_floor_comes_from_settings(self):
        weak = dict(CHUNK, similarity=0.07)
        for floor, expect_calls in ((0.05, 1), (0.08, 0)):
            provider = FakeProvider()
            search = _search_returning([], fallback_results=[weak])
            with patch.object(settings, "RAG_FALLBACK_MIN_SIMILARITY", floor), _run_ctx(provider, search):
                res = await ask_repository(MagicMock(), 1, "How does main() work?")
            assert provider.calls == expect_calls
            assert bool(res["sources"]) == bool(expect_calls)
            if expect_calls:
                assert res["metrics"]["fallback_applied"] is True
            else:
                assert "insufficient evidence" in res["answer"].lower()

    @pytest.mark.anyio
    async def test_top_k_is_clamped_to_rag_max(self):
        provider = FakeProvider()
        search = _search_returning([CHUNK])
        with patch.object(settings, "RAG_MAX_TOP_K", 4), _run_ctx(provider, search):
            await ask_repository(MagicMock(), 1, "How does main() work?", top_k=50)
        assert search.calls[0]["top_k"] == 4


# ---------------------------------------------------------------------------
# Fix 3: broad question context; evidence checks stay in force
# ---------------------------------------------------------------------------

class TestBroadQuestionContext:
    @pytest.mark.anyio
    async def test_broad_question_prompt_contains_labelled_readme_metadata_and_structure(self):
        provider = FakeProvider("It is a widget service. According to the README, ...")
        readme = {"filename": "README.md", "text": "# Widgets\nWidget factory service.", "truncated": False}
        with _run_ctx(provider, _search_returning([CHUNK]), readme=readme):
            res = await ask_repository(MagicMock(), 1, "What is this repo about?")
        prompt = provider.last_prompt
        assert "### REPOSITORY METADATA" in prompt and "Repository: acme/widgets" in prompt
        assert "### KEY FILES" in prompt and "### FILE LIST" in prompt
        assert "### README (README.md" in prompt and "Widget factory service." in prompt
        assert "### SOURCE CODE CHUNKS" in prompt and "[1] File: app/main.py" in prompt
        assert res["metrics"]["readme_included"] is True
        assert [s.chunk_id for s in res["sources"]] == [7]  # only real chunks are cited as sources

    @pytest.mark.anyio
    async def test_broad_question_without_chunks_still_answers_but_states_no_code_evidence(self):
        provider = FakeProvider()
        with _run_ctx(provider, _search_returning([]), readme=None):
            res = await ask_repository(MagicMock(), 1, "Summarize this repository")
        assert provider.calls == 1
        assert "none were retrieved above the similarity threshold" in provider.last_prompt
        assert "No source code chunks were retrieved" in provider.last_prompt
        assert "### README: not available" in provider.last_prompt  # nothing invented
        assert res["sources"] == [] and res["metrics"]["readme_included"] is False

    @pytest.mark.anyio
    async def test_specific_question_without_chunks_is_refused_without_llm_or_readme_fetch(self):
        """The evidence check must not be bypassed by README/metadata for specific questions."""
        provider = FakeProvider()
        readme = {"filename": "README.md", "text": "Widgets do everything.", "truncated": False}
        with _run_ctx(provider, _search_returning([]), readme=readme) as ctx:
            res = await ask_repository(MagicMock(), 1, "How does the retry logic in sync_orders() work?")
            fetch_mock = ctx.mocks[4]
        assert provider.calls == 0
        assert "insufficient evidence" in res["answer"].lower()
        assert res["sources"] == []
        fetch_mock.assert_not_called()

    @pytest.mark.anyio
    async def test_specific_question_with_chunks_does_not_include_readme(self):
        provider = FakeProvider()
        with _run_ctx(provider, _search_returning([CHUNK])) as ctx:
            await ask_repository(MagicMock(), 1, "How does main() work?")
            fetch_mock = ctx.mocks[4]
        fetch_mock.assert_not_called()
        assert "### README" not in provider.last_prompt
        assert "[1] File: app/main.py" in provider.last_prompt

    @pytest.mark.anyio
    async def test_system_prompt_sent_to_llm_labels_evidence_types(self):
        provider = FakeProvider()
        with _run_ctx(provider, _search_returning([CHUNK])):
            await ask_repository(MagicMock(), 1, "How does main() work?")
        assert INSUFFICIENT_EVIDENCE_SENTENCE in provider.last_system_prompt
        assert "According to the README" in provider.last_system_prompt

    @pytest.mark.anyio
    async def test_stream_broad_question_uses_overview(self):
        provider = FakeProvider()
        readme = {"filename": "README.md", "text": "Streamed README text.", "truncated": False}
        with _run_ctx(provider, _search_returning([]), readme=readme):
            events = await _collect(stream_repository_chat(MagicMock(), 1, "What is this project?"))
        assert "Streamed README text." in provider.last_prompt
        assert events[-1]["type"] == "done" and events[-1]["metrics"]["readme_included"] is True


# ---------------------------------------------------------------------------
# Fix 5: refusals never reach the LLM as history
# ---------------------------------------------------------------------------

class TestHistorySanitizingIntegration:
    HISTORY = [
        {"role": "user", "content": "How does auth work?"},
        {"role": "assistant", "content": "Auth uses tokens, see [1]."},
        {"role": "user", "content": "How does billing work?"},
        {"role": "assistant", "content": INSUFFICIENT_EVIDENCE_SENTENCE},
        {"role": "user", "content": "And the scheduler?"},
        {"role": "assistant", "content": "Error: HTTP 502: Bad Gateway"},
    ]

    @pytest.mark.anyio
    async def test_refusals_and_errors_removed_before_generation(self):
        provider = FakeProvider()
        with _run_ctx(provider, _search_returning([CHUNK])):
            res = await ask_repository(MagicMock(), 1, "How does main() work?", conversation_history=self.HISTORY)
        assert provider.last_history == self.HISTORY[:2]
        assert res["metrics"]["history_messages_dropped"] == 4

    @pytest.mark.anyio
    async def test_stream_removes_refusals_too(self):
        provider = FakeProvider()
        with _run_ctx(provider, _search_returning([CHUNK])):
            await _collect(stream_repository_chat(
                MagicMock(), 1, "How does main() work?", conversation_history=self.HISTORY))
        assert provider.last_history == self.HISTORY[:2]

    @pytest.mark.anyio
    async def test_history_with_only_refusals_becomes_none(self):
        provider = FakeProvider()
        history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": INSUFFICIENT_EVIDENCE_SENTENCE}]
        with _run_ctx(provider, _search_returning([CHUNK])):
            await ask_repository(MagicMock(), 1, "How does main() work?", conversation_history=history)
        assert provider.last_history is None


# ---------------------------------------------------------------------------
# Fix 4: output validation in the RAG layer
# ---------------------------------------------------------------------------

class TestOutputValidation:
    @pytest.mark.anyio
    async def test_truncated_answer_is_flagged_to_the_user(self):
        provider = FakeProvider("Partial answer [1]", usage={"truncated": True})
        with _run_ctx(provider, _search_returning([CHUNK])):
            res = await ask_repository(MagicMock(), 1, "How does main() work?")
        assert res["answer"].startswith("Partial answer [1]")
        assert "Response truncated" in res["answer"]

    @pytest.mark.anyio
    async def test_empty_answer_is_an_error_not_a_blank_reply(self):
        provider = FakeProvider("   ")
        with _run_ctx(provider, _search_returning([CHUNK])):
            with pytest.raises(HTTPException) as exc:
                await ask_repository(MagicMock(), 1, "How does main() work?")
        assert exc.value.status_code == 502 and "empty answer" in exc.value.detail

    @pytest.mark.anyio
    async def test_provider_error_message_maps_to_502(self):
        provider = FakeProvider()
        provider.generate = AsyncMock(side_effect=LLMGenerationError("blocked", provider="fake"))
        with _run_ctx(provider, _search_returning([CHUNK])):
            with pytest.raises(HTTPException) as exc:
                await ask_repository(MagicMock(), 1, "How does main() work?")
        assert exc.value.status_code == 502 and "blocked" in exc.value.detail

    @pytest.mark.anyio
    async def test_stream_with_no_tokens_emits_error_event_and_no_done(self):
        provider = FakeProvider(stream_tokens=[])
        with _run_ctx(provider, _search_returning([CHUNK])):
            events = await _collect(stream_repository_chat(MagicMock(), 1, "How does main() work?"))
        types = [e["type"] for e in events]
        assert "error" in types and "done" not in types
        assert "empty answer" in [e for e in events if e["type"] == "error"][0]["message"]


# ---------------------------------------------------------------------------
# Fix 6: debug logging
# ---------------------------------------------------------------------------

class TestDebugLogging:
    @pytest.mark.anyio
    async def test_retrieval_scores_and_chunks_are_logged_without_content(self, caplog):
        provider = FakeProvider()
        with caplog.at_level(logging.DEBUG, logger="repomind"), _run_ctx(provider, _search_returning([CHUNK])):
            await ask_repository(MagicMock(), 1, "How does main() work?")
        text = caplog.text
        assert "RAG retrieval for repo 1" in text and "threshold=" in text and "top_similarity=0.42" in text
        assert "RAG chunk [1] chunk_id=7 file=app/main.py symbol=main lines=1-9 similarity=0.4200" in text
        assert "RAG prompt for repo 1" in text and "context_chars=" in text
        assert "return 1" not in text  # chunk source code is never logged

    @pytest.mark.anyio
    async def test_fallback_rejection_is_logged(self, caplog):
        provider = FakeProvider()
        search = _search_returning([], fallback_results=[dict(CHUNK, similarity=0.01)])
        with caplog.at_level(logging.INFO, logger="repomind"), _run_ctx(provider, search):
            await ask_repository(MagicMock(), 1, "How does main() work?")
        assert "Adaptive RAG fallback rejected" in caplog.text and "0.0100" in caplog.text


class TestProductionHardening:
    def test_build_rag_context_deduplicates_identical_chunks_and_bounds_size(self):
        dup1 = dict(CHUNK)
        dup2 = dict(CHUNK, chunk_id=99)
        other = dict(CHUNK, chunk_id=8, file_path="app/big.py", symbol_name="big", content="x = 1\n" * 500)
        ctx = rag_service.build_rag_context([dup1, dup2, other], max_context_chars=150)
        assert ctx.count("[1] File: app/main.py") == 1
        assert "app/big.py" not in ctx

    @pytest.mark.anyio
    async def test_invalid_provider_returns_400(self):
        with pytest.raises(HTTPException) as exc:
            await ask_repository(MagicMock(), 1, "How does main() work?", provider_name="does_not_exist")
        assert exc.value.status_code == 400

    @pytest.mark.anyio
    async def test_stream_missing_repository_emits_not_found_error(self):
        db = MagicMock()
        db.query.return_value.filter.return_value.first.return_value = None
        events = await _collect(stream_repository_chat(db, 99999, "Explain this repo", provider_name="gemini"))
        assert any(e["type"] == "error" and "not found" in e["message"].lower() for e in events)

    @pytest.mark.anyio
    async def test_unconfigured_provider_fails_upfront_without_search(self):
        class UnconfiguredProvider(FakeProvider):
            is_configured = property(lambda self: False)

        search = _search_returning([CHUNK])
        with _run_ctx(UnconfiguredProvider(), search):
            with pytest.raises(HTTPException) as exc:
                await ask_repository(MagicMock(), 1, "How does main() work?")
        assert exc.value.status_code == 400
        assert search.calls == []

        with _run_ctx(UnconfiguredProvider(), search):
            events = await _collect(stream_repository_chat(MagicMock(), 1, "How does main() work?"))
        assert any(e["type"] == "error" and "not configured" in e["message"].lower() for e in events)
        assert search.calls == []

    @pytest.mark.anyio
    async def test_sources_match_selected_chunks_when_context_budget_truncates(self):
        provider = FakeProvider()
        second = dict(CHUNK, chunk_id=8, file_path="app/big.py", symbol_name="big", content="x = 1\n" * 500)
        search = _search_returning([CHUNK, second])
        with patch.object(rag_service, "MAX_RAG_CONTEXT_CHARS", 180), _run_ctx(provider, search):
            res = await ask_repository(MagicMock(), 1, "How does main() work?")
        assert [s.chunk_id for s in res["sources"]] == [7]
        assert "app/big.py" not in provider.last_prompt
