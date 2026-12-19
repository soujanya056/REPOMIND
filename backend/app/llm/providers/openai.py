"""
OpenAI LLM Provider (Phase 7: Configurable LLM-Based RAG Assistant)

Uses AsyncOpenAI client with streaming and async completion support.
"""

from typing import Any, AsyncIterator, Dict, List, Optional
from app.core.config import settings
from app.llm.base import BaseLLMProvider, LLMResponse, ProviderHealthStatus
from app.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMError,
    LLMGenerationError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
)


class OpenAIProvider(BaseLLMProvider):
    """OpenAI API Provider using AsyncOpenAI."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self._api_key = api_key or settings.OPENAI_API_KEY
        self._model_name = model_name or settings.OPENAI_MODEL
        self._client = None

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self._api_key.strip())

    def _redact(self, text: str) -> str:
        """Remove API key from error strings before logging or returning to callers."""
        key = (self._api_key or "").strip()
        if key and key in text:
            return text.replace(key, "[REDACTED]")
        return text

    def _get_client(self):
        """Lazily initialize the OpenAI client."""
        if not self.is_configured:
            raise LLMConfigurationError(
                "OpenAI API key is not configured. Please set OPENAI_API_KEY in backend/.env.",
                provider=self.provider_name,
            )
        if self._client is None:
            try:
                import openai
                self._client = openai.AsyncOpenAI(api_key=self._api_key, timeout=60.0)
            except Exception as e:
                raise LLMConfigurationError(
                    self._redact(f"Failed to initialize OpenAI client: {e}"),
                    provider=self.provider_name,
                )
        return self._client

    def _build_messages(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if conversation_history:
            for msg in conversation_history:
                messages.append({
                    "role": msg.get("role", "user"),
                    "content": msg.get("content", ""),
                })
        messages.append({"role": "user", "content": prompt})
        return messages

    def _normalize_exception(self, exc: Exception) -> Exception:
        import openai
        msg = self._redact(str(exc))
        if isinstance(exc, openai.AuthenticationError):
            return LLMAuthenticationError(f"OpenAI authentication failed: {msg}", provider=self.provider_name)
        if isinstance(exc, openai.RateLimitError):
            return LLMRateLimitError(f"OpenAI quota or rate limit exceeded: {msg}", provider=self.provider_name)
        if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
            return LLMProviderUnavailableError(f"OpenAI connection error: {msg}", provider=self.provider_name)
        return LLMGenerationError(f"OpenAI generation error: {msg}", provider=self.provider_name)

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> LLMResponse:
        client = self._get_client()
        messages = self._build_messages(prompt, system_prompt, conversation_history)
        temp = temperature if temperature is not None else settings.LLM_TEMPERATURE
        max_tokens = max_output_tokens if max_output_tokens is not None else settings.LLM_MAX_OUTPUT_TOKENS

        try:
            response = await client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                temperature=temp,
                max_tokens=max_tokens,
                stream=False,
            )
            if not response.choices:
                raise LLMGenerationError("OpenAI returned no choices.", provider=self.provider_name)
            choice = response.choices[0]
            content = choice.message.content or ""
            usage_dict = None
            if hasattr(response, "usage") and response.usage:
                usage_dict = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
            if getattr(choice, "finish_reason", None) == "length":
                usage_dict = dict(usage_dict or {}, truncated=True)
            return LLMResponse(
                content=content,
                model_provider=self.provider_name,
                model_name=self._model_name,
                usage=usage_dict,
            )
        except LLMError:
            raise
        except Exception as e:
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
        messages = self._build_messages(prompt, system_prompt, conversation_history)
        temp = temperature if temperature is not None else settings.LLM_TEMPERATURE
        max_tokens = max_output_tokens if max_output_tokens is not None else settings.LLM_MAX_OUTPUT_TOKENS

        try:
            stream = await client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                temperature=temp,
                max_tokens=max_tokens,
                stream=True,
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except LLMError:
            raise
        except Exception as e:
            raise self._normalize_exception(e)

    async def health_check(self) -> ProviderHealthStatus:
        if not self.is_configured:
            return ProviderHealthStatus(
                provider=self.provider_name,
                model=self._model_name,
                configured=False,
                is_available=False,
                error="OPENAI_API_KEY is not configured.",
            )
        try:
            client = self._get_client()
            # Lightweight health check: inspect model without generation
            await client.models.retrieve(self._model_name)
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
                error=self._redact(str(e)),
            )
