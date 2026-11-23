"""
Ollama Local Model Provider (Phase 7: Configurable LLM-Based RAG Assistant)

Uses httpx.AsyncClient to communicate with the local Ollama REST API.
"""

import json
from typing import Any, AsyncIterator, Dict, List, Optional
import httpx
from app.core.config import settings
from app.llm.base import BaseLLMProvider, LLMResponse, ProviderHealthStatus
from app.llm.exceptions import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMProviderUnavailableError,
)


class OllamaProvider(BaseLLMProvider):
    """Ollama Local Model Provider."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self._base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self._model_name = model_name or settings.OLLAMA_MODEL

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_configured(self) -> bool:
        # Ollama is local, configuration requires a valid base_url and model_name
        return bool(self._base_url and self._model_name)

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

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> LLMResponse:
        messages = self._build_messages(prompt, system_prompt, conversation_history)
        temp = temperature if temperature is not None else settings.LLM_TEMPERATURE
        max_tokens = max_output_tokens if max_output_tokens is not None else settings.LLM_MAX_OUTPUT_TOKENS

        payload = {
            "model": self._model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temp,
                "num_predict": max_tokens,
            },
        }

        try:
            async with httpx.AsyncClient(base_url=self._base_url, timeout=90.0) as client:
                response = await client.post("/api/chat", json=payload)
                if response.status_code != 200:
                    raise LLMGenerationError(
                        f"Ollama returned HTTP {response.status_code}: {response.text}",
                        provider=self.provider_name,
                    )
                data = response.json()
                content = data.get("message", {}).get("content", "")
                return LLMResponse(
                    content=content,
                    model_provider=self.provider_name,
                    model_name=self._model_name,
                )
        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            raise LLMProviderUnavailableError(
                f"Could not connect to Ollama server at {self._base_url}: {exc}",
                provider=self.provider_name,
            )
        except Exception as e:
            if isinstance(e, (LLMProviderUnavailableError, LLMGenerationError)):
                raise
            raise LLMGenerationError(f"Ollama generation failed: {e}", provider=self.provider_name)

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> AsyncIterator[str]:
        messages = self._build_messages(prompt, system_prompt, conversation_history)
        temp = temperature if temperature is not None else settings.LLM_TEMPERATURE
        max_tokens = max_output_tokens if max_output_tokens is not None else settings.LLM_MAX_OUTPUT_TOKENS

        payload = {
            "model": self._model_name,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temp,
                "num_predict": max_tokens,
            },
        }

        try:
            async with httpx.AsyncClient(base_url=self._base_url, timeout=90.0) as client:
                async with client.stream("POST", "/api/chat", json=payload) as response:
                    if response.status_code != 200:
                        err_body = await response.aread()
                        raise LLMGenerationError(
                            f"Ollama stream error (HTTP {response.status_code}): {err_body.decode(errors='replace')}",
                            provider=self.provider_name,
                        )
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        try:
                            chunk_data = json.loads(line)
                            chunk_text = chunk_data.get("message", {}).get("content", "")
                            if chunk_text:
                                yield chunk_text
                            if chunk_data.get("done", False):
                                break
                        except json.JSONDecodeError:
                            continue
        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            raise LLMProviderUnavailableError(
                f"Could not connect to Ollama server at {self._base_url}: {exc}",
                provider=self.provider_name,
            )
        except Exception as e:
            if isinstance(e, (LLMProviderUnavailableError, LLMGenerationError)):
                raise
            raise LLMGenerationError(f"Ollama streaming failed: {e}", provider=self.provider_name)

    async def health_check(self) -> ProviderHealthStatus:
        try:
            async with httpx.AsyncClient(base_url=self._base_url, timeout=3.0) as client:
                response = await client.get("/api/version")
                if response.status_code == 200:
                    return ProviderHealthStatus(
                        provider=self.provider_name,
                        model=self._model_name,
                        configured=True,
                        is_available=True,
                    )
                return ProviderHealthStatus(
                    provider=self.provider_name,
                    model=self._model_name,
                    configured=True,
                    is_available=False,
                    error=f"Ollama returned HTTP {response.status_code}",
                )
        except Exception as exc:
            return ProviderHealthStatus(
                provider=self.provider_name,
                model=self._model_name,
                configured=True,
                is_available=False,
                error=f"Ollama server not reachable at {self._base_url}: {exc}",
            )
