"""
RepoMind LLM Base Abstractions (Phase 7)

Common interface and models for configurable LLM providers (Gemini, OpenAI, Ollama).
"""

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Dict, List, Optional
from pydantic import BaseModel, Field


class LLMResponse(BaseModel):
    """Normalized response payload from an LLM provider."""
    content: str
    model_provider: str
    model_name: str
    usage: Optional[Dict[str, Any]] = None


class ProviderHealthStatus(BaseModel):
    """Health & availability status of an LLM provider."""
    provider: str
    model: str
    configured: bool
    is_available: bool
    error: Optional[str] = None


class BaseLLMProvider(ABC):
    """
    Abstract Base Class for LLM providers.
    Every provider must implement generate, generate_stream, and health_check.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Name of the provider (e.g. 'gemini', 'openai', 'ollama')."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured model identifier."""
        pass

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        """Whether necessary API keys and configuration parameters are present."""
        pass

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """
        Generate a complete non-streaming completion for the given prompt and system instructions.
        """
        pass

    @abstractmethod
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> AsyncIterator[str]:
        """
        Generate streaming tokens as an asynchronous generator.
        """
        pass

    @abstractmethod
    async def health_check(self) -> ProviderHealthStatus:
        """
        Perform a lightweight connectivity or configuration check without full generation.
        """
        pass
