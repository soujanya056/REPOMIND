"""
RepoMind LLM Exceptions (Phase 7)

Normalized application-level exceptions for LLM providers.
"""


class LLMError(Exception):
    """Base exception for all LLM provider operations."""
    def __init__(self, message: str, provider: str = "unknown"):
        super().__init__(message)
        self.message = message
        self.provider = provider


class LLMConfigurationError(LLMError):
    """Raised when provider configuration or API key is missing or invalid."""
    pass


class LLMAuthenticationError(LLMError):
    """Raised when authentication with provider fails (e.g., 401 Unauthorized)."""
    pass


class LLMRateLimitError(LLMError):
    """Raised when quota or rate limit is exceeded (e.g., 429 Too Many Requests)."""
    pass


class LLMProviderUnavailableError(LLMError):
    """Raised when provider service is unreachable, timed out, or connection refused."""
    pass


class LLMGenerationError(LLMError):
    """Raised when LLM text generation fails or returns an invalid payload."""
    pass
