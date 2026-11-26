"""
Tests for the hardened Gemini provider. The google-genai client is replaced by
fakes; NO live Gemini API call is made by this file.
"""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.config import settings
from app.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMGenerationError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
)
from app.llm.providers import gemini as gemini_module
from app.llm.providers.gemini import GeminiProvider

API_KEY = "AIzaSy-FAKE-TEST-KEY-1234567890"


def _resp(text="", finish=None, block=None, usage=None):
    candidates = [SimpleNamespace(finish_reason=SimpleNamespace(name=finish))] if finish else []
    feedback = SimpleNamespace(block_reason=SimpleNamespace(name=block)) if block else None
    meta = SimpleNamespace(**usage) if usage else None
    return SimpleNamespace(text=text, candidates=candidates, prompt_feedback=feedback, usage_metadata=meta)


def _provider(generate=None, stream=None):
    provider = GeminiProvider(api_key=API_KEY, model_name="gemini-2.5-flash")
    models = MagicMock()
    if generate is not None:
        models.generate_content = generate
    if stream is not None:
        models.generate_content_stream = stream
    client = MagicMock()
    client.aio.models = models
    provider._client = client
    return provider


@pytest.fixture(autouse=True)
def _no_sdk_no_sleep():
    """Avoid the real SDK types and real backoff sleeps (yields the sleep mock)."""
    with patch.object(GeminiProvider, "_build_contents_and_config", return_value=(["prompt"], object())), \
            patch.object(gemini_module, "asyncio", SimpleNamespace(sleep=AsyncMock())), \
            patch.object(settings, "GEMINI_MAX_RETRIES", 2):
        yield gemini_module.asyncio.sleep


async def _drain(agen):
    return [t async for t in agen]


# ---------------------------------------------------------------------------
# Output validation (non-streaming)
# ---------------------------------------------------------------------------

class TestOutputValidation:
    @pytest.mark.anyio
    async def test_successful_response_includes_usage_and_no_truncation_flag(self):
        usage = dict(prompt_token_count=100, candidates_token_count=40, thoughts_token_count=7)
        p = _provider(generate=AsyncMock(return_value=_resp("Hello", finish="STOP", usage=usage)))
        res = await p.generate("q")
        assert res.content == "Hello"
        assert res.usage == {"finish_reason": "STOP", "prompt_tokens": 100, "output_tokens": 40, "thinking_tokens": 7}

    @pytest.mark.anyio
    async def test_empty_text_with_safety_finish_raises_descriptive_error(self):
        p = _provider(generate=AsyncMock(return_value=_resp("", finish="SAFETY")))
        with pytest.raises(LLMGenerationError) as exc:
            await p.generate("q")
        assert "filtered" in exc.value.message and "SAFETY" in exc.value.message

    @pytest.mark.anyio
    async def test_blocked_prompt_raises_with_block_reason(self):
        p = _provider(generate=AsyncMock(return_value=_resp("", block="PROHIBITED_CONTENT")))
        with pytest.raises(LLMGenerationError) as exc:
            await p.generate("q")
        assert "blocked" in exc.value.message and "PROHIBITED_CONTENT" in exc.value.message

    @pytest.mark.anyio
    async def test_empty_text_at_token_limit_explains_thinking_tokens(self):
        usage = dict(thoughts_token_count=2040)
        p = _provider(generate=AsyncMock(return_value=_resp("", finish="MAX_TOKENS", usage=usage)))
        with pytest.raises(LLMGenerationError) as exc:
            await p.generate("q")
        msg = exc.value.message
        assert "output token limit" in msg and "thinking_tokens=2040" in msg
        assert "LLM_MAX_OUTPUT_TOKENS" in msg and "GEMINI_THINKING_BUDGET" in msg

    @pytest.mark.anyio
    async def test_plain_empty_response_raises(self):
        p = _provider(generate=AsyncMock(return_value=_resp("   ", finish="STOP")))
        with pytest.raises(LLMGenerationError) as exc:
            await p.generate("q")
        assert "empty response" in exc.value.message

    @pytest.mark.anyio
    async def test_text_with_max_tokens_is_returned_but_flagged_truncated(self):
        p = _provider(generate=AsyncMock(return_value=_resp("Partial", finish="MAX_TOKENS")))
        res = await p.generate("q")
        assert res.content == "Partial" and res.usage["truncated"] is True

    @pytest.mark.anyio
    async def test_text_accessor_raising_is_treated_as_empty(self):
        class Boom:
            candidates = []
            prompt_feedback = None
            usage_metadata = None

            @property
            def text(self):
                raise ValueError("no text parts")

        p = _provider(generate=AsyncMock(return_value=Boom()))
        with pytest.raises(LLMGenerationError):
            await p.generate("q")


# ---------------------------------------------------------------------------
# Retry and error mapping
# ---------------------------------------------------------------------------

class TestRetriesAndErrors:
    @pytest.mark.anyio
    async def test_transient_503_is_retried_then_succeeds(self, _no_sdk_no_sleep):
        gen = AsyncMock(side_effect=[Exception("503 Service unavailable"), _resp("ok", finish="STOP")])
        p = _provider(generate=gen)
        res = await p.generate("q")
        assert res.content == "ok" and gen.await_count == 2
        _no_sdk_no_sleep.assert_awaited_once()

    @pytest.mark.anyio
    async def test_rate_limit_is_retried_with_backoff(self, _no_sdk_no_sleep):
        gen = AsyncMock(side_effect=[Exception("429 RESOURCE_EXHAUSTED"), Exception("429 RESOURCE_EXHAUSTED"),
                                     _resp("ok", finish="STOP")])
        p = _provider(generate=gen)
        assert (await p.generate("q")).content == "ok"
        assert [c.args[0] for c in _no_sdk_no_sleep.await_args_list] == [1, 2]

    @pytest.mark.anyio
    async def test_retries_are_bounded(self):
        gen = AsyncMock(side_effect=Exception("503 unavailable"))
        p = _provider(generate=gen)
        with patch.object(settings, "GEMINI_MAX_RETRIES", 1):
            with pytest.raises(LLMProviderUnavailableError):
                await p.generate("q")
        assert gen.await_count == 2

    @pytest.mark.anyio
    async def test_retries_can_be_disabled(self):
        gen = AsyncMock(side_effect=Exception("503 unavailable"))
        p = _provider(generate=gen)
        with patch.object(settings, "GEMINI_MAX_RETRIES", 0):
            with pytest.raises(LLMProviderUnavailableError):
                await p.generate("q")
        assert gen.await_count == 1

    @pytest.mark.anyio
    async def test_auth_errors_are_not_retried(self):
        gen = AsyncMock(side_effect=Exception("API_KEY_INVALID: bad key"))
        p = _provider(generate=gen)
        with pytest.raises(LLMAuthenticationError):
            await p.generate("q")
        assert gen.await_count == 1

    def test_error_normalization_still_maps_known_cases(self):
        p = GeminiProvider(api_key=API_KEY)
        assert isinstance(p._normalize_exception(Exception("API_KEY_INVALID: x")), LLMAuthenticationError)
        assert isinstance(p._normalize_exception(Exception("RESOURCE_EXHAUSTED: x")), LLMRateLimitError)
        assert isinstance(p._normalize_exception(Exception("Service unavailable 503")), LLMProviderUnavailableError)
        assert isinstance(p._normalize_exception(Exception("something odd")), LLMGenerationError)

    def test_unknown_model_maps_to_configuration_error(self):
        p = GeminiProvider(api_key=API_KEY, model_name="gemini-does-not-exist")
        err = p._normalize_exception(Exception("404 NOT_FOUND: models/gemini-does-not-exist"))
        assert isinstance(err, LLMConfigurationError) and "gemini-does-not-exist" in err.message

    def test_api_key_is_redacted_from_error_messages(self):
        p = GeminiProvider(api_key=API_KEY)
        err = p._normalize_exception(Exception(f"request to https://x/?key={API_KEY} failed with 500"))
        assert API_KEY not in err.message and "[REDACTED]" in err.message
        assert API_KEY not in p._redact(f"prefix {API_KEY} suffix")

    @pytest.mark.anyio
    async def test_health_check_error_does_not_leak_key(self):
        p = _provider()
        p._client.aio.models.get = AsyncMock(side_effect=Exception(f"bad key {API_KEY}"))
        status = await p.health_check()
        assert not status.is_available and API_KEY not in (status.error or "")


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

def _stream_of(*chunks):
    async def agen():
        for c in chunks:
            yield c
    return agen


class TestStreaming:
    @pytest.mark.anyio
    async def test_stream_yields_text(self):
        p = _provider(stream=AsyncMock(return_value=_stream_of(_resp("Hel"), _resp("lo", finish="STOP"))()))
        assert "".join(await _drain(p.generate_stream("q"))) == "Hello"

    @pytest.mark.anyio
    async def test_empty_stream_raises_instead_of_yielding_nothing(self):
        p = _provider(stream=AsyncMock(return_value=_stream_of(_resp("", finish="SAFETY"))()))
        with pytest.raises(LLMGenerationError) as exc:
            await _drain(p.generate_stream("q"))
        assert "filtered" in exc.value.message

    @pytest.mark.anyio
    async def test_truncated_stream_appends_visible_note(self):
        p = _provider(stream=AsyncMock(return_value=_stream_of(_resp("Part"), _resp("ial", finish="MAX_TOKENS"))()))
        tokens = await _drain(p.generate_stream("q"))
        assert "".join(tokens).startswith("Partial") and "Response truncated" in tokens[-1]

    @pytest.mark.anyio
    async def test_failure_before_first_token_is_retried(self):
        calls = {"n": 0}

        async def fake_stream(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise Exception("503 unavailable")
            return _stream_of(_resp("fine", finish="STOP"))()

        p = _provider(stream=fake_stream)
        assert "".join(await _drain(p.generate_stream("q"))) == "fine" and calls["n"] == 2

    @pytest.mark.anyio
    async def test_failure_after_tokens_is_not_retried(self):
        calls = {"n": 0}

        async def fake_stream(**kwargs):
            calls["n"] += 1

            async def agen():
                yield _resp("partial ")
                raise Exception("503 unavailable")
            return agen()

        p = _provider(stream=fake_stream)
        got = []
        with pytest.raises(LLMProviderUnavailableError):
            async for t in p.generate_stream("q"):
                got.append(t)
        assert got == ["partial "] and calls["n"] == 1  # no duplicated text from a retry


# ---------------------------------------------------------------------------
# Logging and secrets
# ---------------------------------------------------------------------------

class TestLogging:
    @pytest.mark.anyio
    async def test_invocation_and_response_diagnostics_logged_without_prompt_or_key(self, caplog):
        usage = dict(prompt_token_count=11, candidates_token_count=5, thoughts_token_count=3)
        p = _provider(generate=AsyncMock(return_value=_resp("answer", finish="STOP", usage=usage)))
        secret_prompt = "TOP-SECRET-PROMPT-BODY"
        with caplog.at_level(logging.INFO, logger="repomind"):
            await p.generate(secret_prompt, system_prompt="sys", conversation_history=[{"role": "user", "content": "h"}])
        text = caplog.text
        assert "Invoking Gemini (gemini-2.5-flash) (non-streaming)" in text
        assert f"prompt_chars={len(secret_prompt)}" in text and "history_msgs=1" in text
        assert "finish_reason=STOP" in text and "prompt_tokens=11" in text and "thinking_tokens=3" in text
        assert "text_chars=6" in text
        assert secret_prompt not in text and API_KEY not in text

    @pytest.mark.anyio
    async def test_failures_are_logged_with_redacted_key(self, caplog):
        p = _provider(generate=AsyncMock(side_effect=Exception(f"API_KEY_INVALID {API_KEY}")))
        with caplog.at_level(logging.ERROR, logger="repomind"):
            with pytest.raises(LLMAuthenticationError):
                await p.generate("q")
        assert "Gemini generation failed" in caplog.text and API_KEY not in caplog.text


# ---------------------------------------------------------------------------
# Thinking budget (needs the real SDK types; skipped when google-genai is absent)
# ---------------------------------------------------------------------------

class TestThinkingBudgetConfig:
    def test_thinking_budget_only_set_when_configured(self):
        pytest.importorskip("google.genai")
        real = GeminiProvider(api_key=API_KEY)
        with patch.object(GeminiProvider, "_build_contents_and_config", new=_ORIGINAL_BUILD):
            with patch.object(settings, "GEMINI_THINKING_BUDGET", None):
                _, cfg = real._build_contents_and_config("p", "sys")
                assert cfg.thinking_config is None
            with patch.object(settings, "GEMINI_THINKING_BUDGET", 0):
                _, cfg = real._build_contents_and_config("p", "sys")
                assert cfg.thinking_config.thinking_budget == 0


_ORIGINAL_BUILD = GeminiProvider.__dict__["_build_contents_and_config"]
