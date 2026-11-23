"""
RepoMind LLM Provider Factory (Phase 7: Configurable LLM-Based RAG Assistant)

Manages dynamic resolution, lazy instantiation, and health discovery of LLM providers.
"""

from typing import Dict, List, Optional
from app.core.config import settings
from app.llm.base import BaseLLMProvider, ProviderHealthStatus
from app.llm.exceptions import LLMConfigurationError

# In-memory registry of initialized provider singletons
_PROVIDER_INSTANCES: Dict[str, BaseLLMProvider] = {}


def get_llm_provider(provider_name: Optional[str] = None) -> BaseLLMProvider:
    """
    Get or lazily initialize the requested LLM provider instance.
    If provider_name is omitted, falls back to settings.LLM_PROVIDER.
    """
    name = (provider_name or settings.LLM_PROVIDER).strip().lower()

    if name in _PROVIDER_INSTANCES:
        return _PROVIDER_INSTANCES[name]

    if name == "gemini":
        from app.llm.providers.gemini import GeminiProvider
        instance = GeminiProvider()
    elif name == "openai":
        from app.llm.providers.openai import OpenAIProvider
        instance = OpenAIProvider()
    elif name == "ollama":
        from app.llm.providers.ollama import OllamaProvider
        instance = OllamaProvider()
    else:
        supported = ["gemini", "openai", "ollama"]
        raise LLMConfigurationError(
            f"Unsupported LLM provider '{name}'. Supported providers: {', '.join(supported)}.",
            provider=name,
        )

    _PROVIDER_INSTANCES[name] = instance
    return instance


async def get_all_providers_status() -> List[ProviderHealthStatus]:
    """
    Collect health and configuration status across all supported LLM providers.
    Does not expose API keys or secrets.
    """
    statuses: List[ProviderHealthStatus] = []
    supported = ["gemini", "openai", "ollama"]

    for name in supported:
        try:
            provider = get_llm_provider(name)
            status = await provider.health_check()
            statuses.append(status)
        except Exception as e:
            statuses.append(
                ProviderHealthStatus(
                    provider=name,
                    model="unknown",
                    configured=False,
                    is_available=False,
                    error=str(e),
                )
            )

    return statuses
