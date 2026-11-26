"""
Google Gemini LLM Provider (Phase 7: Configurable LLM-Based RAG Assistant)

Uses the official google-genai SDK with streaming and async client support.

Hardening over the first version:
- request timeout, optional thinking budget, retry with backoff on transient 429/5xx
- output validation: empty / blocked / filtered / token-exhausted responses raise a
  descriptive LLMGenerationError instead of silently returning an empty answer
- truncation (MAX_TOKENS) is reported to the caller instead of being hidden
- API keys are redacted from every error message and are never logged
- diagnostic logging (latency, finish reason, token usage) without logging prompts
"""

import asyncio
import logging
import time
from typing import Any, AsyncIterator, Dict, List, Optional
from app.core.config import settings
from app.llm.base import BaseLLMProvider, LLMResponse, ProviderHealthStatus
from app.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMGenerationError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
)

logger = logging.getLogger("repomind.llm.gemini")

RETRYABLE_ERRORS = (LLMRateLimitError, LLMProviderUnavailableError)
FILTERED_FINISH_REASONS = {
    "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY",
}
_UNSPECIFIED = {"FINISH_REASON_UNSPECIFIED", "BLOCKED_REASON_UNSPECIFIED", "UNSPECIFIED"}
TRUNCATION_NOTE = "\n\n_[Response truncated: the model reached its output token limit.]_"


def _enum_name(value: Any) -> Optional[str]:
    """Return an SDK enum/str as a plain upper-case name; None for anything unrecognised."""
    if value is None:
        return None
    name = getattr(value, "name", None)
    if not isinstance(name, str):
        name = value if isinstance(value, str) else None
    if not name:
        return None
    name = name.split(".")[-1].upper()
    return None if name in _UNSPECIFIED else name


def _int_or_none(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class GeminiProvider(BaseLLMProvider):
    """Google Gemini API Provider using google-genai."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self._api_key = api_key or settings.GEMINI_API_KEY
        self._model_name = model_name or settings.GEMINI_MODEL
        self._client = None

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self._api_key.strip())

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _redact(self, text: str) -> str:
        """Remove the API key from any text that may be logged or returned to a client."""
        key = (self._api_key or "").strip()
        if key and key in text:
            text = text.replace(key, "[REDACTED]")
        return text

    def _get_client(self):
        """Lazily initialize the google-genai client."""
        if not self.is_configured:
            raise LLMConfigurationError(
                "Gemini API key is not configured. Please set GEMINI_API_KEY in backend/.env.",
                provider=self.provider_name,
            )
        if self._client is None:
            try:
                from google import genai
                from google.genai import types
                self._client = genai.Client(
                    api_key=self._api_key,
                    http_options=types.HttpOptions(
                        api_version="v1beta",
                        timeout=int(settings.GEMINI_TIMEOUT_SECONDS) * 1000,  # SDK expects milliseconds
                    ),
                )
            except Exception as e:
                raise LLMConfigurationError(
                    self._redact(f"Failed to initialize Gemini client: {e}"),
                    provider=self.provider_name,
                )
        return self._client

    def _build_contents_and_config(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ):
        """Build contents and config for google-genai API call."""
        from google.genai import types

        contents: List[Any] = []
        if conversation_history:
            for msg in conversation_history:
                role = "user" if msg.get("role") == "user" else "model"
                text_content = msg.get("content", "")
                if text_content:
                    contents.append(
                        types.Content(
                            role=role,
                            parts=[types.Part.from_text(text=text_content)],
                        )
                    )
        contents.append(prompt)

        temp = temperature if temperature is not None else settings.LLM_TEMPERATURE
        max_tokens = max_output_tokens if max_output_tokens is not None else settings.LLM_MAX_OUTPUT_TOKENS

        config_kwargs: Dict[str, Any] = dict(
            system_instruction=system_prompt if system_prompt else None,
            temperature=temp,
            max_output_tokens=max_tokens,
        )
        if settings.GEMINI_THINKING_BUDGET is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=settings.GEMINI_THINKING_BUDGET
            )
        config = types.GenerateContentConfig(**config_kwargs)
        return contents, config

    def _normalize_exception(self, exc: Exception) -> Exception:
        """Map SDK errors to normalized application exceptions (API key redacted)."""
        exc_str = self._redact(str(exc))
        lowered = exc_str.lower()
        # Check HTTP status or error codes
        status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if (
            status_code in (401, 403)
            or "API_KEY_INVALID" in exc_str
            or "api key not valid" in lowered
            or "unauthorized" in lowered
        ):
            return LLMAuthenticationError(f"Gemini authentication failed: {exc_str}", provider=self.provider_name)
        if status_code == 429 or "RESOURCE_EXHAUSTED" in exc_str or "quota" in lowered:
            return LLMRateLimitError(f"Gemini quota or rate limit exceeded: {exc_str}", provider=self.provider_name)
        if status_code in (500, 502, 503, 504) or "unavailable" in lowered or "timed out" in lowered or "timeout" in lowered:
            return LLMProviderUnavailableError(f"Gemini service unavailable: {exc_str}", provider=self.provider_name)
        if status_code == 404 or "NOT_FOUND" in exc_str:
            return LLMConfigurationError(
                f"Gemini model '{self._model_name}' was not found or is not supported by this API version: {exc_str}",
                provider=self.provider_name,
            )
        return LLMGenerationError(f"Gemini generation error: {exc_str}", provider=self.provider_name)

    @staticmethod
    def _safe_text(response: Any) -> str:
        """Read response.text without letting SDK accessor errors escape."""
        try:
            text = getattr(response, "text", "")
        except Exception:
            return ""
        return text if isinstance(text, str) else ""

    @staticmethod
    def _response_details(response: Any) -> Dict[str, Any]:
        """Extract finish reason, block reason and token counts defensively."""
        finish_reason = None
        candidates = getattr(response, "candidates", None)
        if isinstance(candidates, (list, tuple)) and candidates:
            finish_reason = _enum_name(getattr(candidates[0], "finish_reason", None))
        block_reason = _enum_name(getattr(getattr(response, "prompt_feedback", None), "block_reason", None))
        usage_meta = getattr(response, "usage_metadata", None)
        return {
            "finish_reason": finish_reason,
            "block_reason": block_reason,
            "prompt_tokens": _int_or_none(getattr(usage_meta, "prompt_token_count", None)),
            "output_tokens": _int_or_none(getattr(usage_meta, "candidates_token_count", None)),
            "thinking_tokens": _int_or_none(getattr(usage_meta, "thoughts_token_count", None)),
        }

    def _empty_output_error(self, details: Dict[str, Any]) -> LLMGenerationError:
        """Build a descriptive error for a response that contained no text."""
        finish = details.get("finish_reason")
        if details.get("block_reason"):
            msg = f"Gemini blocked the request (block_reason={details['block_reason']})."
        elif finish in FILTERED_FINISH_REASONS:
            msg = f"Gemini returned no text because the response was filtered (finish_reason={finish})."
        elif finish == "MAX_TOKENS":
            msg = (
                "Gemini reached the output token limit before producing any text "
                f"(LLM_MAX_OUTPUT_TOKENS={settings.LLM_MAX_OUTPUT_TOKENS}"
                + (f", thinking_tokens={details['thinking_tokens']}" if details.get("thinking_tokens") is not None else "")
                + "). Thinking tokens may count toward this limit on Gemini 2.5 models; increase "
                "LLM_MAX_OUTPUT_TOKENS or lower GEMINI_THINKING_BUDGET."
            )
        else:
            msg = f"Gemini returned an empty response (finish_reason={finish or 'unknown'})."
        return LLMGenerationError(msg, provider=self.provider_name)

    async def _sleep_before_retry(self, attempt: int, norm: Exception) -> None:
        delay = min(2 ** (attempt - 1), 8)
        logger.warning(
            "Gemini (%s) transient error on attempt %d/%d (%s); retrying in %ds",
            self._model_name, attempt, settings.GEMINI_MAX_RETRIES + 1, type(norm).__name__, delay,
        )
        await asyncio.sleep(delay)

    def _log_request(self, mode: str, prompt: str, system_prompt: Optional[str],
                     history: Optional[List[Dict[str, str]]], max_output_tokens: Optional[int]) -> None:
        logger.info(
            "Invoking Gemini (%s) %s | prompt_chars=%d system_chars=%d history_msgs=%d "
            "max_output_tokens=%s thinking_budget=%s timeout_s=%s",
            self._model_name, mode, len(prompt), len(system_prompt or ""), len(history or []),
            max_output_tokens if max_output_tokens is not None else settings.LLM_MAX_OUTPUT_TOKENS,
            settings.GEMINI_THINKING_BUDGET, settings.GEMINI_TIMEOUT_SECONDS,
        )

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> LLMResponse:
        client = self._get_client()
        contents, config = self._build_contents_and_config(
            prompt, system_prompt, conversation_history, temperature, max_output_tokens
        )
        self._log_request("(non-streaming)", prompt, system_prompt, conversation_history, max_output_tokens)

        max_attempts = max(0, settings.GEMINI_MAX_RETRIES) + 1
        started = time.perf_counter()
        response = None
        for attempt in range(1, max_attempts + 1):
            try:
                response = await client.aio.models.generate_content(
                    model=self._model_name,
                    contents=contents,
                    config=config,
                )
                break
            except Exception as e:
                norm = self._normalize_exception(e)
                if isinstance(norm, RETRYABLE_ERRORS) and attempt < max_attempts:
                    await self._sleep_before_retry(attempt, norm)
                    continue
                logger.error("Gemini generation failed (%s) after %d attempt(s): %s", self._model_name, attempt, norm)
                raise norm from e

        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        content_text = self._safe_text(response)
        details = self._response_details(response)
        logger.info(
            "Gemini (%s) responded in %.1fms | finish_reason=%s block_reason=%s prompt_tokens=%s "
            "output_tokens=%s thinking_tokens=%s text_chars=%d",
            self._model_name, latency_ms, details["finish_reason"], details["block_reason"],
            details["prompt_tokens"], details["output_tokens"], details["thinking_tokens"], len(content_text),
        )

        if not content_text.strip():
            err = self._empty_output_error(details)
            logger.error("Gemini (%s) produced no usable text: %s", self._model_name, err.message)
            raise err

        usage = {k: v for k, v in details.items() if v is not None}
        if details["finish_reason"] == "MAX_TOKENS":
            usage["truncated"] = True
            logger.warning(
                "Gemini (%s) output was truncated at the token limit; consider raising LLM_MAX_OUTPUT_TOKENS "
                "or lowering GEMINI_THINKING_BUDGET", self._model_name,
            )
        return LLMResponse(
            content=content_text,
            model_provider=self.provider_name,
            model_name=self._model_name,
            usage=usage or None,
        )

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> AsyncIterator[str]:
        client = self._get_client()
        contents, config = self._build_contents_and_config(
            prompt, system_prompt, conversation_history, temperature, max_output_tokens
        )
        self._log_request("(streaming)", prompt, system_prompt, conversation_history, max_output_tokens)

        max_attempts = max(0, settings.GEMINI_MAX_RETRIES) + 1
        started = time.perf_counter()
        for attempt in range(1, max_attempts + 1):
            yielded_chunks = 0
            total_chars = 0
            finish_reason: Optional[str] = None
            block_reason: Optional[str] = None
            thinking_tokens: Optional[int] = None
            try:
                stream = await client.aio.models.generate_content_stream(
                    model=self._model_name,
                    contents=contents,
                    config=config,
                )
                async for chunk in stream:
                    details = self._response_details(chunk)
                    finish_reason = details["finish_reason"] or finish_reason
                    block_reason = details["block_reason"] or block_reason
                    thinking_tokens = details["thinking_tokens"] if details["thinking_tokens"] is not None else thinking_tokens
                    text = self._safe_text(chunk)
                    if text:
                        yielded_chunks += 1
                        total_chars += len(text)
                        yield text
            except Exception as e:
                norm = self._normalize_exception(e)
                # Retrying is only safe while nothing has been sent to the client yet.
                if isinstance(norm, RETRYABLE_ERRORS) and yielded_chunks == 0 and attempt < max_attempts:
                    await self._sleep_before_retry(attempt, norm)
                    continue
                logger.error("Gemini streaming failed (%s) after %d attempt(s): %s", self._model_name, attempt, norm)
                raise norm from e

            logger.info(
                "Gemini (%s) streaming complete in %.1fms | chunks=%d text_chars=%d finish_reason=%s "
                "block_reason=%s thinking_tokens=%s",
                self._model_name, (time.perf_counter() - started) * 1000, yielded_chunks, total_chars,
                finish_reason, block_reason, thinking_tokens,
            )
            if total_chars == 0:
                err = self._empty_output_error(
                    {"finish_reason": finish_reason, "block_reason": block_reason, "thinking_tokens": thinking_tokens}
                )
                logger.error("Gemini (%s) stream produced no usable text: %s", self._model_name, err.message)
                raise err
            if finish_reason == "MAX_TOKENS":
                logger.warning("Gemini (%s) streamed output was truncated at the token limit", self._model_name)
                yield TRUNCATION_NOTE
            return

    async def health_check(self) -> ProviderHealthStatus:
        if not self.is_configured:
            return ProviderHealthStatus(
                provider=self.provider_name,
                model=self._model_name,
                configured=False,
                is_available=False,
                error="GEMINI_API_KEY is not configured.",
            )
        try:
            client = self._get_client()
            # Lightweight verification: retrieve model info without generating full response
            await client.aio.models.get(model=self._model_name)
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
