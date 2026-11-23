from pathlib import Path
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

# Base backend directory: C:\Users\SOUJANYA\RepoMind\backend
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    PROJECT_NAME: str = "RepoMind API"
    VERSION: str = "1.0.0"
    DESCRIPTION: str = "AI-powered GitHub Repository Intelligence Platform"
    API_V1_STR: str = "/api"
    ENVIRONMENT: str = "development"

    # CORS settings
    BACKEND_CORS_ORIGINS: List[str] = ["http://localhost:3000"]

    # Database settings (PostgreSQL with pgvector)
    POSTGRES_SERVER: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "repomind"
    POSTGRES_PASSWORD: str = "repomind_dev_password"
    POSTGRES_DB: str = "repomind"
    DATABASE_URL: Optional[str] = None

    # Embedding configuration (Sentence Transformers default: all-MiniLM-L6-v2, 384 dimensions)
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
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

    model_config = SettingsConfigDict(
        env_file=(str(BACKEND_DIR / ".env"), ".env"),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )

    def get_database_url(self) -> str:
        if self.DATABASE_URL:
            return self.DATABASE_URL
        return (
            f"postgresql+psycopg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_SERVER}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


settings = Settings()
