
"""
RepoMind Semantic Code Search Service (Phase 6: Semantic Code Search)

Performs natural-language semantic code search against pgvector embeddings
stored in PostgreSQL. Uses Gemini Embeddings (384 dimensions) and
database-side cosine distance filtering.
"""

import logging
import re
import time
from typing import Any, Dict, Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.code_chunk import CodeChunk
from app.models.embedding import Embedding
from app.models.file import File
from app.models.repository import Repository
from app.services.embedding_service import generate_embeddings
from app.services.repository_stats import (
    get_repository_counts,
    missing_chunks_reason,
)

logger = logging.getLogger("repomind.search")

_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z\-_]{10,}")
_QUERY_KEY_RE = re.compile(r"([?&]key=)[^&\s\"']+", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)\S+", re.IGNORECASE)


def _redact_sensitive(text: str) -> str:
    """Strip configured API keys and key/token URL parameters from text."""
    redacted = text or ""
    for raw_secret in (settings.GEMINI_API_KEY, settings.OPENAI_API_KEY):
        secret = (raw_secret or "").strip()
        if secret and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _GOOGLE_KEY_RE.sub("[REDACTED]", redacted)
    redacted = _QUERY_KEY_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _BEARER_RE.sub(r"\1[REDACTED]", redacted)
    return redacted


def _safe_query_embedding_detail(status_code: int, redacted_detail: str = "") -> str:
    """Return a client-safe error message without exposing raw provider exceptions."""
    if status_code == status.HTTP_429_TOO_MANY_REQUESTS:
        return "Search is temporarily rate-limited by the embedding provider. Please try again shortly."
    if status_code == status.HTTP_503_SERVICE_UNAVAILABLE:
        return "Embedding provider is temporarily unavailable. Please try again shortly."
    if status_code >= 500:
        return "Failed to generate query embedding due to an internal error."
    return redacted_detail or "Invalid semantic search request."


def _classify_query_embedding_exception(exc: Exception) -> int:
    """Map unmapped embedding exceptions to 429, 503, or 500 without retrying here."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    lowered = _redact_sensitive(str(exc)).lower()
    if code == 429 or any(
        marker in lowered for marker in ("resource_exhausted", "rate limit", "quota", "429")
    ):
        return status.HTTP_429_TOO_MANY_REQUESTS
    if code in (500, 502, 503, 504) or any(
        marker in lowered for marker in ("502", "503", "504", "unavailable", "timeout", "timed out")
    ):
        return status.HTTP_503_SERVICE_UNAVAILABLE
    return status.HTTP_500_INTERNAL_SERVER_ERROR


def get_embedding_availability(
    db: Session,
    repository_id: int,
) -> Dict[str, Any]:
    """
    Report which embedding models exist for a repository
    relative to the active model.
    """

    rows = (
        db.query(Embedding.model_name)
        .join(CodeChunk, Embedding.chunk_id == CodeChunk.id)
        .join(File, CodeChunk.file_id == File.id)
        .filter(File.repository_id == repository_id)
        .distinct()
        .all()
    )

    models = sorted({r[0] for r in rows})
    active = settings.EMBEDDING_MODEL_NAME

    return {
        "active_model": active,
        "available_models": models,
        "has_any": bool(models),
        "has_active": active in models,
    }


def describe_embedding_mismatch(
    availability: Dict[str, Any],
) -> str:
    """Explain when embeddings exist only for a non-active model."""

    return (
        f"Embeddings exist for model(s) "
        f"{availability['available_models']} but the backend "
        f"is configured with EMBEDDING_MODEL_NAME="
        f"'{availability['active_model']}'. Re-run "
        "POST /api/repositories/{id}/embed with the active model, "
        "or set EMBEDDING_MODEL_NAME to match."
    )


def search_code_chunks(
    db: Session,
    repository_id: int,
    query: str,
    top_k: int = 5,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Execute semantic code search over a repository.

    1. Validate query.
    2. Validate top_k and similarity threshold.
    3. Check repository existence.
    4. Check embedding availability.
    5. Generate query embedding using Gemini.
    6. Search PostgreSQL using pgvector cosine distance.
    7. Convert distances into similarity scores.
    8. Return ranked results.
    """

    # 1. Validate query string
    cleaned_query = (query or "").strip()

    if not cleaned_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Search query must not be empty or whitespace.",
        )

    # 2. Validate top_k range
    effective_top_k = top_k

    if effective_top_k <= 0:
        effective_top_k = settings.SEARCH_DEFAULT_TOP_K
    elif effective_top_k > settings.SEARCH_MAX_TOP_K:
        effective_top_k = settings.SEARCH_MAX_TOP_K

    # 3. Determine similarity threshold
    active_threshold = (
        threshold
        if threshold is not None and 0.0 <= threshold <= 1.0
        else settings.SEARCH_SIMILARITY_THRESHOLD
    )

    # 4. Check repository existence
    repo = (
        db.query(Repository)
        .filter(Repository.id == repository_id)
        .first()
    )

    if not repo:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository with ID {repository_id} not found.",
        )

    # 5. Check if repository has embeddings for the active model
    availability = get_embedding_availability(
        db,
        repository_id,
    )

    if not availability["has_active"]:

        if availability["has_any"]:
            message = (
                f"Repository '{repo.owner}/{repo.name}' has no "
                "embeddings for the active model. "
                + describe_embedding_mismatch(availability)
            )
        else:
            reason = missing_chunks_reason(
                get_repository_counts(
                    db, [repository_id]
                )[repository_id]
            )

            message = (
                f"Repository '{repo.owner}/{repo.name}' "
                "has no vector embeddings. "
                + (
                    reason
                    or "Please generate embeddings first via "
                    "POST /api/repositories/{id}/embed."
                )
            )

        logger.warning(
            "Search repo %d: no usable embeddings "
            "(active=%s, available=%s)",
            repository_id,
            availability["active_model"],
            availability["available_models"],
        )

        return {
            "repository_id": repo.id,
            "repository_name": f"{repo.owner}/{repo.name}",
            "query": cleaned_query,
            "model_name": settings.EMBEDDING_MODEL_NAME,
            "threshold": active_threshold,
            "results": [],
            "total_results": 0,
            "message": message,
        }

    # 6. Generate 384-dimensional query embedding using Gemini (retries handled in embedding_service)
    try:
        t_enc_start = time.perf_counter()

        query_vectors = generate_embeddings(
            texts=[cleaned_query],
            task_type="RETRIEVAL_QUERY",
            batch_size=1,
        )

        if len(query_vectors) != 1:
            raise ValueError(
                "Gemini did not return exactly one query embedding."
            )

        query_vector = query_vectors[0]

        encode_ms = round(
            (time.perf_counter() - t_enc_start) * 1000,
            2,
        )

    except HTTPException as exc:
        redacted_detail = _redact_sensitive(str(exc.detail or ""))
        logger.error(
            "Query embedding failed for repo %d (HTTP %d): %s",
            repository_id,
            exc.status_code,
            redacted_detail,
        )
        raise HTTPException(
            status_code=exc.status_code,
            detail=_safe_query_embedding_detail(exc.status_code, redacted_detail),
        ) from exc

    except Exception as exc:
        mapped_status = _classify_query_embedding_exception(exc)
        redacted_error = _redact_sensitive(str(exc))
        logger.error(
            "Unexpected error generating query embedding for repo %d (%s -> HTTP %d): %s",
            repository_id,
            type(exc).__name__,
            mapped_status,
            redacted_error,
        )
        raise HTTPException(
            status_code=mapped_status,
            detail=_safe_query_embedding_detail(mapped_status),
        ) from exc

    # Validate query vector dimensions
    if len(query_vector) != settings.EMBEDDING_DIMENSION:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                f"Query vector dimension ({len(query_vector)}) "
                f"does not match configured vector dimension "
                f"({settings.EMBEDDING_DIMENSION})."
            ),
        )

    # 7. Database-side vector search using pgvector cosine distance
    distance_expr = Embedding.vector.cosine_distance(
        query_vector
    )

    query_stmt = (
        db.query(
            CodeChunk.id.label("chunk_id"),
            File.file_path,
            File.language,
            CodeChunk.symbol_name,
            CodeChunk.start_line,
            CodeChunk.end_line,
            CodeChunk.content,
            distance_expr.label("distance"),
        )
        .join(CodeChunk, Embedding.chunk_id == CodeChunk.id)
        .join(File, CodeChunk.file_id == File.id)
        .filter(File.repository_id == repository_id)
        .filter(
            Embedding.model_name == settings.EMBEDDING_MODEL_NAME
        )
        .order_by(distance_expr.asc())
        .limit(effective_top_k)
    )

    t_sql_start = time.perf_counter()

    rows = query_stmt.all()

    sql_ms = round(
        (time.perf_counter() - t_sql_start) * 1000,
        2,
    )

    # 8. Convert cosine distance to similarity score
    # For normalized vectors:
    # cosine similarity = 1 - cosine distance

    results: List[Dict[str, Any]] = []
    candidate_scores = []

    for r in rows:

        # Distance may be slightly negative due to floating-point precision.
        raw_dist = (
            float(r.distance)
            if r.distance is not None
            else 1.0
        )

        similarity = round(
            max(0.0, min(1.0, 1.0 - raw_dist)),
            4,
        )

        candidate_scores.append(
            f"{r.symbol_name or 'top-level'}:{similarity}"
        )

        logger.debug(
            "Search candidate repo=%d chunk_id=%s "
            "file=%s symbol=%s lines=%s-%s "
            "similarity=%.4f threshold=%.2f -> %s",
            repository_id,
            r.chunk_id,
            r.file_path,
            r.symbol_name or "top-level",
            r.start_line,
            r.end_line,
            similarity,
            active_threshold,
            (
                "ACCEPT"
                if similarity >= active_threshold
                else "reject"
            ),
        )

        if similarity >= active_threshold:
            results.append(
                {
                    "chunk_id": r.chunk_id,
                    "file_path": r.file_path,
                    "symbol_name": r.symbol_name,
                    "language": r.language,
                    "start_line": r.start_line,
                    "end_line": r.end_line,
                    "similarity": similarity,
                    "content": r.content,
                }
            )

    logger.info(
        "Search repo %d query='%s' | encode: %.1fms "
        "| sql: %.1fms | candidates=%d (%s) "
        "| threshold=%.2f -> matches=%d",
        repository_id,
        cleaned_query[:50],
        encode_ms,
        sql_ms,
        len(rows),
        (
            ", ".join(candidate_scores[:3])
            if candidate_scores
            else "none"
        ),
        active_threshold,
        len(results),
    )

    return {
        "repository_id": repo.id,
        "repository_name": f"{repo.owner}/{repo.name}",
        "query": cleaned_query,
        "model_name": settings.EMBEDDING_MODEL_NAME,
        "threshold": active_threshold,
        "results": results,
        "total_results": len(results),
    }
