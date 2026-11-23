"""
Google Gemini LLM Provider (Phase 7: Configurable LLM-Based RAG Assistant)

Uses the official google-genai SDK with streaming and async client support.
"""

import logging
from typing import Any, AsyncIterator, Dict, List, Optional
from app.core.config import settings
from app.llm.base import BaseLLMProvider, LLMResponse, ProviderHealthStatus
from app.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMGenerationError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
)

logger = logging.getLogger("repomind.llm.gemini")


class GeminiProvider(BaseLLMProvider):
    """Google Gemini API Provider using google-genai."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self._api_key = api_key or settings.GEMINI_API_KEY
        self._model_name = model_name or settings.GEMINI_MODEL
        self._client = None

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self._api_key.strip())

    def _get_client(self):
        """Lazily initialize the google-genai client."""
        if not self.is_configured:
            raise LLMConfigurationError(
                "Gemini API key is not configured. Please set GEMINI_API_KEY in backend/.env.",
                provider=self.provider_name,
            )
        if self._client is None:
            try:
                from google import genai
                from google.genai import types
                self._client = genai.Client(
                    api_key=self._api_key,
                    http_options=types.HttpOptions(api_version="v1beta"),
                )
            except Exception as e:
                raise LLMConfigurationError(
                    f"Failed to initialize Gemini client: {e}",
                    provider=self.provider_name,
                )
        return self._client

    def _build_contents_and_config(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ):
        """Build contents and config for google-genai API call."""
        from google.genai import types

        contents: List[Any] = []
        if conversation_history:
            for msg in conversation_history:
                role = "user" if msg.get("role") == "user" else "model"
                text_content = msg.get("content", "")
                if text_content:
                    contents.append(
                        types.Content(
                            role=role,
                            parts=[types.Part.from_text(text=text_content)],
                        )
                    )
        contents.append(prompt)

        temp = temperature if temperature is not None else settings.LLM_TEMPERATURE
        max_tokens = max_output_tokens if max_output_tokens is not None else settings.LLM_MAX_OUTPUT_TOKENS

        config = types.GenerateContentConfig(
            system_instruction=system_prompt if system_prompt else None,
            temperature=temp,
            max_output_tokens=max_tokens,
        )
        return contents, config

    def _normalize_exception(self, exc: Exception) -> Exception:
        """Map SDK errors to normalized application exceptions."""
        exc_str = str(exc)
        # Check HTTP status or error codes
        status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if status_code in (401, 403) or "API_KEY_INVALID" in exc_str or "unauthorized" in exc_str.lower():
            return LLMAuthenticationError(f"Gemini authentication failed: {exc}", provider=self.provider_name)
        if status_code == 429 or "RESOURCE_EXHAUSTED" in exc_str or "quota" in exc_str.lower():
            return LLMRateLimitError(f"Gemini quota or rate limit exceeded: {exc}", provider=self.provider_name)
        if status_code in (500, 502, 503, 504) or "unavailable" in exc_str.lower():
            return LLMProviderUnavailableError(f"Gemini service unavailable: {exc}", provider=self.provider_name)
        return LLMGenerationError(f"Gemini generation error: {exc}", provider=self.provider_name)

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> LLMResponse:
        client = self._get_client()
        contents, config = self._build_contents_and_config(
            prompt, system_prompt, conversation_history, temperature, max_output_tokens
        )
        logger.info("Invoking Gemini (%s) for non-streaming answer (prompt length: %d chars)", self._model_name, len(prompt))
        try:
            response = await client.aio.models.generate_content(
                model=self._model_name,
                contents=contents,
                config=config,
            )
            content_text = getattr(response, "text", "") or ""
            logger.info("Gemini (%s) generated %d response characters", self._model_name, len(content_text))
            return LLMResponse(
                content=content_text,
                model_provider=self.provider_name,
                model_name=self._model_name,
            )
        except Exception as e:
            logger.error("Gemini generation failed (%s): %s", self._model_name, e)
            raise self._normalize_exception(e)

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> AsyncIterator[str]:
        client = self._get_client()
        contents, config = self._build_contents_and_config(
            prompt, system_prompt, conversation_history, temperature, max_output_tokens
        )
        logger.info("Invoking Gemini (%s) for SSE streaming answer (prompt length: %d chars)", self._model_name, len(prompt))
        token_count = 0
        try:
            stream = await client.aio.models.generate_content_stream(
                model=self._model_name,
                contents=contents,
                config=config,
            )
            async for chunk in stream:
                text = getattr(chunk, "text", None)
                if text:
                    token_count += 1
                    yield text
            logger.info("Gemini (%s) streaming complete (%d chunks yielded)", self._model_name, token_count)
        except Exception as e:
            logger.error("Gemini streaming failed (%s): %s", self._model_name, e)
            raise self._normalize_exception(e)

    async def health_check(self) -> ProviderHealthStatus:
        if not self.is_configured:
            return ProviderHealthStatus(
                provider=self.provider_name,
                model=self._model_name,
                configured=False,
                is_available=False,
                error="GEMINI_API_KEY is not configured.",
            )
        try:
            client = self._get_client()
            # Lightweight verification: retrieve model info without generating full response
            model_info = await client.aio.models.get(model=self._model_name)
            return ProviderHealthStatus(
                provider=self.provider_name,
                model=self._model_name,
                configured=True,
                is_available=True,
            )
        except Exception as e:
            return ProviderHealthStatus(
                provider=self.provider_name,
                model=self._model_name,
                configured=True,
                is_available=False,
                error=str(e),
            )
