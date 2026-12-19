"""
Configuration consistency tests (Phase 7 fixes): threshold mismatch between
backend/.env.example and app/core/config.py, validation and secret safety.
"""

from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from app.core.config import Settings

ENV_EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"
SECRET_KEYS = {"GEMINI_API_KEY", "OPENAI_API_KEY", "POSTGRES_PASSWORD", "DATABASE_URL"}


def _parse_env_example() -> dict:
    values = {}
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, raw = line.partition("=")
        values[key.strip()] = raw.strip()
    return values


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


class TestEnvExampleMatchesDefaults:
    def test_retrieval_and_generation_values_match_code_defaults(self):
        """Regression: .env.example used RAG_SIMILARITY_THRESHOLD=0.20 while the code default is 0.10."""
        example = _parse_env_example()
        checked = [k for k in example if k.startswith(("EMBEDDING_", "RAG_", "SEARCH_", "GEMINI_", "LLM_", "LOG_"))
                   and k not in SECRET_KEYS and k in Settings.model_fields]
        assert "EMBEDDING_MODEL_NAME" in checked
        assert "RAG_SIMILARITY_THRESHOLD" in checked
        assert "RAG_BROAD_QUERY_THRESHOLD" in checked
        for key in checked:
            field = Settings.model_fields[key]
            parsed = TypeAdapter(field.annotation).validate_strings(example[key])
            assert parsed == field.default, f"{key}: .env.example={parsed!r} but config default={field.default!r}"

    def test_every_rag_setting_is_documented_in_env_example(self):
        example = _parse_env_example()
        for key in Settings.model_fields:
            if key.startswith("RAG_") or key.startswith("SEARCH_"):
                assert key in example, f"{key} missing from backend/.env.example"

    def test_example_contains_no_real_secrets(self):
        example = _parse_env_example()
        assert example["GEMINI_API_KEY"] == "your_gemini_api_key_here"
        assert example["OPENAI_API_KEY"] == "your_openai_api_key_here"


class TestThresholdValidation:
    def test_defaults_are_ordered_sensibly(self):
        s = _settings()
        assert 0.0 <= s.RAG_BROAD_QUERY_THRESHOLD <= s.RAG_SIMILARITY_THRESHOLD <= 1.0
        assert s.RAG_FALLBACK_MIN_SIMILARITY <= s.RAG_SIMILARITY_THRESHOLD

    @pytest.mark.parametrize("name", [
        "SEARCH_SIMILARITY_THRESHOLD", "RAG_SIMILARITY_THRESHOLD",
        "RAG_BROAD_QUERY_THRESHOLD", "RAG_FALLBACK_MIN_SIMILARITY",
    ])
    @pytest.mark.parametrize("bad", [-0.1, 1.5])
    def test_out_of_range_threshold_rejected(self, name, bad):
        with pytest.raises(ValidationError):
            _settings(**{name: bad})

    def test_default_top_k_cannot_exceed_max(self):
        with pytest.raises(ValidationError):
            _settings(RAG_DEFAULT_TOP_K=20, RAG_MAX_TOP_K=10)

    def test_describe_retrieval_config_has_no_secrets(self):
        s = _settings(GEMINI_API_KEY="AIzaSy-super-secret", OPENAI_API_KEY="sk-secret")
        described = s.describe_retrieval_config()
        assert described["gemini_configured"] is True
        flat = repr(described)
        assert "AIzaSy-super-secret" not in flat and "sk-secret" not in flat
        assert described["rag_threshold"] == s.RAG_SIMILARITY_THRESHOLD

    def test_database_url_normalizes_postgres_schemes(self):
        assert _settings(DATABASE_URL="postgres://u:p@host/db").get_database_url() == "postgresql+psycopg://u:p@host/db"
        assert _settings(DATABASE_URL="postgresql://u:p@host/db").get_database_url() == "postgresql+psycopg://u:p@host/db"
        assert _settings(DATABASE_URL="postgresql+psycopg://u:p@host/db").get_database_url() == "postgresql+psycopg://u:p@host/db"
        assert _settings(DATABASE_URL="postgresql://u:p@ep-x.aws.neon.tech/neondb").get_database_url() == (
            "postgresql+psycopg://u:p@ep-x.aws.neon.tech/neondb?sslmode=require"
        )

    def test_cors_origins_accepts_comma_separated_and_strips_slashes(self):
        s = _settings(BACKEND_CORS_ORIGINS="https://a.vercel.app/, https://b.vercel.app")
        assert s.BACKEND_CORS_ORIGINS == ["https://a.vercel.app", "https://b.vercel.app"]

    def test_default_cors_preserves_vercel_origins(self):
        s = _settings()
        assert "https://repomind-iota.vercel.app" in s.BACKEND_CORS_ORIGINS
        assert "https://repomind-a13f0tmhh-soujanya056.vercel.app" in s.BACKEND_CORS_ORIGINS
