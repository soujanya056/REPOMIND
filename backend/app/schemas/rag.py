"""
RepoMind RAG Schemas (Phase 7: Configurable LLM-Based RAG Assistant)
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """Single turn in conversational history."""
    role: str = Field(..., description="Role of the sender ('user' or 'assistant')")
    content: str = Field(..., description="Content of the message")


class RAGChatRequest(BaseModel):
    """Request payload for codebase Q&A chat endpoint."""
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Natural language question about the codebase",
        examples=["Explain how scholarship eligibility filtering works"],
    )
    top_k: Optional[int] = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of relevant code chunks to retrieve (1-10)",
    )
    threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Cosine similarity threshold override (defaults to adaptive RAG thresholding)",
    )
    stream: bool = Field(
        default=True,
        description="Whether to stream response tokens via Server-Sent Events (SSE)",
    )
    provider: Optional[str] = Field(
        default=None,
        description="Optional LLM provider override ('gemini', 'openai', 'ollama')",
    )
    conversation_history: Optional[List[ChatMessage]] = Field(
        default=None,
        description="Optional recent session conversation history for follow-up questions",
    )


class RAGSourceItem(BaseModel):
    """Source code citation for grounded answers."""
    chunk_id: int
    file_path: str
    symbol_name: Optional[str] = None
    start_line: int
    end_line: int
    language: Optional[str] = None
    similarity: float

    model_config = ConfigDict(from_attributes=True)


class RAGChatResponse(BaseModel):
    """Non-streaming response payload for repository chat."""
    repository_id: int
    repository_name: Optional[str] = None
    question: str
    answer: str
    model_provider: str
    model_name: str
    sources: List[RAGSourceItem]
    metrics: Optional[Dict[str, Any]] = None


class ProviderInfo(BaseModel):
    """Public metadata for an LLM provider (API keys are never exposed)."""
    provider: str
    model: str
    configured: bool
    is_available: bool
    is_active: bool
    error: Optional[str] = None


class ProvidersListResponse(BaseModel):
    """List of available LLM providers and the currently active default."""
    active_provider: str
    providers: List[ProviderInfo]


class LLMHealthResponse(BaseModel):
    """Health check response for the active LLM provider."""
    provider: str
    model: str
    status: str
    healthy: bool
    error: Optional[str] = None
