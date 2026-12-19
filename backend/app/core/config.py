from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Base backend directory: C:\Users\SOUJANYA\RepoMind\backend
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    PROJECT_NAME: str = "RepoMind API"
    VERSION: str = "1.0.0"
    DESCRIPTION: str = "AI-powered GitHub Repository Intelligence Platform"
    API_V1_STR: str = "/api"
    ENVIRONMENT: str = "development"
    # Log level for the "repomind.*" loggers. Use DEBUG to see per-chunk retrieval scores.
    LOG_LEVEL: str = "INFO"

    # CORS settings
    BACKEND_CORS_ORIGINS: List[str] = [
    "http://localhost:3000",
    "https://repomind-iota.vercel.app",
    "https://repomind-a13f0tmhh-soujanya056.vercel.app",
] 
    # Database settings (PostgreSQL with pgvector)
    POSTGRES_SERVER: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "repomind"
    POSTGRES_PASSWORD: str = "repomind_dev_password"
    POSTGRES_DB: str = "repomind"
    DATABASE_URL: Optional[str] = None

    # Embedding configuration (Gemini default: gemini-embedding-001, 384 dimensions)
    EMBEDDING_MODEL_NAME: str = "gemini-embedding-001"
    EMBEDDING_DIMENSION: int = 384

    # Semantic Search configuration
    SEARCH_DEFAULT_TOP_K: int = 5
    SEARCH_MAX_TOP_K: int = 20
    SEARCH_SIMILARITY_THRESHOLD: float = 0.20

    # LLM & RAG Configuration (Phase 7: Configurable LLM-Based RAG Assistant)
    LLM_PROVIDER: str = "gemini"  # "gemini" | "openai" | "ollama"

    # Google Gemini settings
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-2.5-flash"
    # Optional thinking-token budget for Gemini 2.5 models (0 disables thinking on Flash).
    # None leaves the SDK/model default. Thinking tokens may count toward LLM_MAX_OUTPUT_TOKENS.
    GEMINI_THINKING_BUDGET: Optional[int] = None
    GEMINI_TIMEOUT_SECONDS: int = 60
    GEMINI_MAX_RETRIES: int = 2  # retries for transient 429/5xx errors (0 disables)

    # OpenAI settings
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4o-mini"

    # Ollama local models settings
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3"

    # Common Generation Parameters
    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_OUTPUT_TOKENS: int = 2048
    LLM_STREAMING: bool = True

    # RAG Retrieval parameters
    RAG_DEFAULT_TOP_K: int = 5
    RAG_MAX_TOP_K: int = 10
    RAG_SIMILARITY_THRESHOLD: float = 0.10
    RAG_BROAD_QUERY_THRESHOLD: float = 0.04
    # Fallback for specific questions: if nothing passes RAG_SIMILARITY_THRESHOLD, accept
    # candidates at or above this similarity only when the best candidate reaches it.
    RAG_FALLBACK_MIN_SIMILARITY: float = 0.05
    # Broad-question context (README + repository metadata)
    RAG_README_FETCH_ENABLED: bool = True
    RAG_README_TIMEOUT_SECONDS: float = 5.0
    RAG_README_MAX_CHARS: int = 6000
    # Conversation history forwarded to the LLM (after refusals/errors are removed)
    RAG_HISTORY_MAX_MESSAGES: int = 6

    model_config = SettingsConfigDict(
        env_file=(str(BACKEND_DIR / ".env"), ".env"),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )

    @field_validator("BACKEND_CORS_ORIGINS", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> Any:
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                import json
                items = json.loads(raw)
            else:
                items = raw.split(",")
        elif isinstance(value, list):
            items = value
        else:
            return value

        normalized: List[str] = []
        seen = set()
        for item in items:
            origin = str(item).strip().rstrip("/")
            if origin and origin not in seen:
                seen.add(origin)
                normalized.append(origin)
        return normalized

    @model_validator(mode="after")
    def _validate_thresholds(self) -> "Settings":
        for name in (
            "SEARCH_SIMILARITY_THRESHOLD",
            "RAG_SIMILARITY_THRESHOLD",
            "RAG_BROAD_QUERY_THRESHOLD",
            "RAG_FALLBACK_MIN_SIMILARITY",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0 (got {value})")
        if self.RAG_DEFAULT_TOP_K > self.RAG_MAX_TOP_K:
            raise ValueError(
                f"RAG_DEFAULT_TOP_K ({self.RAG_DEFAULT_TOP_K}) must not exceed "
                f"RAG_MAX_TOP_K ({self.RAG_MAX_TOP_K})"
            )
        return self

    def describe_retrieval_config(self) -> Dict[str, Any]:
        """Effective retrieval/LLM settings for startup logging. Never includes secrets."""
        return {
            "embedding_model": self.EMBEDDING_MODEL_NAME,
            "embedding_dimension": self.EMBEDDING_DIMENSION,
            "search_threshold": self.SEARCH_SIMILARITY_THRESHOLD,
            "rag_threshold": self.RAG_SIMILARITY_THRESHOLD,
            "rag_broad_threshold": self.RAG_BROAD_QUERY_THRESHOLD,
            "rag_fallback_min_similarity": self.RAG_FALLBACK_MIN_SIMILARITY,
            "rag_top_k_default": self.RAG_DEFAULT_TOP_K,
            "rag_top_k_max": self.RAG_MAX_TOP_K,
            "llm_provider": self.LLM_PROVIDER,
            "gemini_model": self.GEMINI_MODEL,
            "gemini_configured": bool(self.GEMINI_API_KEY and self.GEMINI_API_KEY.strip()),
            "llm_max_output_tokens": self.LLM_MAX_OUTPUT_TOKENS,
            "gemini_thinking_budget": self.GEMINI_THINKING_BUDGET,
        }

    def get_database_url(self) -> str:
        if self.DATABASE_URL:
            url = self.DATABASE_URL.strip()
            if url.startswith("postgres://"):
                url = "postgresql+psycopg://" + url[len("postgres://"):]
            elif url.startswith("postgresql://"):
                url = "postgresql+psycopg://" + url[len("postgresql://"):]
            if "neon.tech" in url and "sslmode=" not in url:
                separator = "&" if "?" in url else "?"
                url = f"{url}{separator}sslmode=require"
            return url
        return (
            f"postgresql+psycopg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_SERVER}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


settings = Settings()
