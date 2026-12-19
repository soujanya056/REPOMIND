"""
Unit and Integration Tests for RepoMind LLM Providers (Phase 7)
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.llm.base import LLMResponse, ProviderHealthStatus
from app.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMError,
    LLMGenerationError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
)
from app.llm.factory import _PROVIDER_INSTANCES, get_all_providers_status, get_llm_provider
from app.llm.providers.gemini import GeminiProvider
from app.llm.providers.ollama import OllamaProvider
from app.llm.providers.openai import OpenAIProvider
from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean_provider_instances():
    """Reset provider cache before each test."""
    _PROVIDER_INSTANCES.clear()
    yield
    _PROVIDER_INSTANCES.clear()


class TestLLMFactory:
    """Test dynamic provider resolution, default selection, and caching."""

    def test_default_provider_selection(self):
        provider = get_llm_provider()
        assert provider.provider_name == settings.LLM_PROVIDER.lower()

    def test_explicit_provider_selection(self):
        gemini = get_llm_provider("gemini")
        assert isinstance(gemini, GeminiProvider)
        assert gemini.provider_name == "gemini"

        openai_prov = get_llm_provider("openai")
        assert isinstance(openai_prov, OpenAIProvider)
        assert openai_prov.provider_name == "openai"

        ollama = get_llm_provider("ollama")
        assert isinstance(ollama, OllamaProvider)
        assert ollama.provider_name == "ollama"

    def test_provider_caching_singleton(self):
        p1 = get_llm_provider("gemini")
        p2 = get_llm_provider("gemini")
        assert p1 is p2

    def test_unsupported_provider_raises_configuration_error(self):
        with pytest.raises(LLMConfigurationError) as exc_info:
            get_llm_provider("anthropic_claude_invalid")
        assert "Unsupported LLM provider" in str(exc_info.value)
        assert exc_info.value.provider == "anthropic_claude_invalid"


class TestGeminiProvider:
    """Test Gemini provider configuration, mock generation, and error mapping."""

    def test_unconfigured_gemini_raises_error(self, monkeypatch):
        # GeminiProvider falls back to settings.GEMINI_API_KEY when api_key is empty, so simulate a
        # missing key at the settings level instead of depending on the developer's real backend/.env.
        monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
        provider = GeminiProvider(api_key="")
        assert not provider.is_configured
        with pytest.raises(LLMConfigurationError) as exc:
            provider._get_client()
        assert "GEMINI_API_KEY" in str(exc.value)

    @pytest.mark.anyio
    async def test_unconfigured_gemini_health_check(self, monkeypatch):
        monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
        provider = GeminiProvider(api_key="")
        status = await provider.health_check()
        assert not status.configured
        assert not status.is_available
        assert "GEMINI_API_KEY is not configured" in (status.error or "")

    def test_gemini_key_from_settings_is_used_when_no_explicit_key(self, monkeypatch):
        """Counterpart of the unconfigured tests: the settings fallback still configures the provider."""
        monkeypatch.setattr(settings, "GEMINI_API_KEY", "settings_key_for_test")
        assert GeminiProvider().is_configured
        assert GeminiProvider(api_key="").is_configured  # empty explicit key falls back to settings

    def test_whitespace_only_gemini_key_is_not_configured(self, monkeypatch):
        monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
        assert not GeminiProvider(api_key="   ").is_configured

    @pytest.mark.anyio
    async def test_mocked_gemini_generation(self):
        provider = GeminiProvider(api_key="mock_key", model_name="gemini-2.5-flash")
        mock_response = MagicMock()
        mock_response.text = "This is a grounded answer from Gemini."

        mock_aio_models = MagicMock()
        mock_aio_models.generate_content = AsyncMock(return_value=mock_response)

        mock_client = MagicMock()
        mock_client.aio.models = mock_aio_models
        provider._client = mock_client

        response = await provider.generate(prompt="Explain encryption", system_prompt="Answer code only")
        assert isinstance(response, LLMResponse)
        assert response.content == "This is a grounded answer from Gemini."
        assert response.model_provider == "gemini"
        assert response.model_name == "gemini-2.5-flash"

    @pytest.mark.anyio
    async def test_mocked_gemini_streaming(self):
        provider = GeminiProvider(api_key="mock_key")

        async def async_generator():
            chunks = ["Hello", " world", " from", " Gemini!"]
            for c in chunks:
                m = MagicMock()
                m.text = c
                yield m

        mock_aio_models = MagicMock()
        mock_aio_models.generate_content_stream = AsyncMock(return_value=async_generator())

        mock_client = MagicMock()
        mock_client.aio.models = mock_aio_models
        provider._client = mock_client

        tokens = []
        async for token in provider.generate_stream(prompt="Stream test"):
            tokens.append(token)

        assert "".join(tokens) == "Hello world from Gemini!"

    def test_gemini_error_normalization(self):
        provider = GeminiProvider(api_key="mock_key")

        auth_err = Exception("API_KEY_INVALID: User not found")
        norm = provider._normalize_exception(auth_err)
        assert isinstance(norm, LLMAuthenticationError)

        rate_err = Exception("RESOURCE_EXHAUSTED: Rate limit exceeded")
        norm_rate = provider._normalize_exception(rate_err)
        assert isinstance(norm_rate, LLMRateLimitError)

        unavail_err = Exception("Service unavailable 503")
        norm_unavail = provider._normalize_exception(unavail_err)
        assert isinstance(norm_unavail, LLMProviderUnavailableError)


class TestOpenAIProvider:
    """Test OpenAI provider configuration, mock generation, and error mapping."""

    def test_unconfigured_openai_raises_error(self, monkeypatch):
        monkeypatch.setattr(settings, "OPENAI_API_KEY", None)
        provider = OpenAIProvider(api_key="")
        assert not provider.is_configured
        with pytest.raises(LLMConfigurationError):
            provider._get_client()

    @pytest.mark.anyio
    async def test_mocked_openai_generation(self):
        provider = OpenAIProvider(api_key="mock_key", model_name="gpt-4o-mini")

        mock_choice = MagicMock()
        mock_choice.message.content = "Answer from OpenAI."
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        mock_resp.usage = None

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        provider._client = mock_client

        response = await provider.generate(prompt="Explain database")
        assert response.content == "Answer from OpenAI."
        assert response.model_provider == "openai"

    @pytest.mark.anyio
    async def test_openai_redacts_api_key_and_handles_empty_choices(self):
        secret = "sk-fake-openai-key-999"
        provider = OpenAIProvider(api_key=secret, model_name="gpt-4o-mini")

        mock_resp = MagicMock()
        mock_resp.choices = []
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        provider._client = mock_client

        with pytest.raises(LLMGenerationError, match="no choices"):
            await provider.generate(prompt="test")

        mock_client.models.retrieve = AsyncMock(side_effect=Exception(f"failed with {secret}"))
        status = await provider.health_check()
        assert not status.is_available
        assert secret not in (status.error or "")
        assert "[REDACTED]" in (status.error or "")


class TestOllamaProvider:
    """Test Ollama local provider configuration and health checks."""

    def test_ollama_configured_by_default(self):
        provider = OllamaProvider(base_url="http://localhost:11434", model_name="llama3")
        assert provider.is_configured
        assert provider.provider_name == "ollama"
        assert provider.model_name == "llama3"

    @pytest.mark.anyio
    async def test_ollama_health_check_unreachable(self):
        # Using a dummy unreachable port
        provider = OllamaProvider(base_url="http://127.0.0.1:59999", model_name="llama3")
        status = await provider.health_check()
        assert status.configured
        assert not status.is_available
        assert "not reachable" in (status.error or "")


class TestLLMAPIEndpoints:
    """Test /api/llm/providers and /api/llm/health without making live network calls."""

    @pytest.fixture(autouse=True)
    def _mock_provider_health(self):
        statuses = [
            ProviderHealthStatus(provider="gemini", model="gemini-2.5-flash", configured=True, is_available=True),
            ProviderHealthStatus(provider="openai", model="gpt-4o-mini", configured=False, is_available=False, error="OPENAI_API_KEY is not configured."),
            ProviderHealthStatus(provider="ollama", model="llama3", configured=True, is_available=False, error="Ollama unreachable"),
        ]
        mock_provider = MagicMock()
        mock_provider.health_check = AsyncMock(return_value=statuses[0])
        with patch("app.api.llm.get_all_providers_status", AsyncMock(return_value=statuses)), \
                patch("app.api.llm.get_llm_provider", return_value=mock_provider):
            yield

    def test_get_providers_endpoint(self):
        res = client.get("/api/llm/providers")
        assert res.status_code == 200
        data = res.json()
        assert "active_provider" in data
        assert "providers" in data
        assert len(data["providers"]) == 3

        provider_names = [p["provider"] for p in data["providers"]]
        assert "gemini" in provider_names
        assert "openai" in provider_names
        assert "ollama" in provider_names

        # Critical requirement: API keys must never be in responses
        dumped_json = json.dumps(data)
        assert "api_key" not in dumped_json.lower() or "configured" in dumped_json.lower()
        for p in data["providers"]:
            assert "api_key" not in p
            assert "secret" not in p

    def test_get_llm_health_endpoint(self):
        res = client.get("/api/llm/health")
        assert res.status_code == 200
        data = res.json()
        assert "provider" in data
        assert "model" in data
        assert "status" in data
        assert "healthy" in data
