"""
RepoMind LLM Provider Management and Health API (Phase 7: Configurable LLM-Based RAG Assistant)
"""

from fastapi import APIRouter, HTTPException, status
from app.core.config import settings
from app.llm import get_all_providers_status, get_llm_provider
from app.schemas.rag import LLMHealthResponse, ProviderInfo, ProvidersListResponse

router = APIRouter(prefix="/llm", tags=["LLM Providers"])


@router.get(
    "/providers",
    response_model=ProvidersListResponse,
    status_code=status.HTTP_200_OK,
    summary="List Supported and Configured LLM Providers",
    description="Returns list of supported providers (Gemini, OpenAI, Ollama), active provider, and availability without exposing secrets.",
)
async def list_providers_endpoint() -> ProvidersListResponse:
    """List available LLM providers with configuration and availability status."""
    statuses = await get_all_providers_status()
    active = settings.LLM_PROVIDER.lower()

    provider_infos = [
        ProviderInfo(
            provider=st.provider,
            model=st.model,
            configured=st.configured,
            is_available=st.is_available,
            is_active=(st.provider == active),
            error=st.error,
        )
        for st in statuses
    ]

    return ProvidersListResponse(
        active_provider=active,
        providers=provider_infos,
    )


@router.get(
    "/health",
    response_model=LLMHealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Active LLM Provider Health Check",
    description="Executes a lightweight connectivity/availability check for the currently configured active provider.",
)
async def llm_health_endpoint() -> LLMHealthResponse:
    """Health check for active LLM provider."""
    active_name = settings.LLM_PROVIDER.lower()
    try:
        provider = get_llm_provider(active_name)
        status_info = await provider.health_check()
        return LLMHealthResponse(
            provider=status_info.provider,
            model=status_info.model,
            status="healthy" if status_info.is_available else "unhealthy",
            healthy=status_info.is_available,
            error=status_info.error,
        )
    except Exception as exc:
        return LLMHealthResponse(
            provider=active_name,
            model="unknown",
            status="unhealthy",
            healthy=False,
            error=str(exc),
        )
