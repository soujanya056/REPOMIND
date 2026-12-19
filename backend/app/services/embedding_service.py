
"""
RepoMind Embedding Generation Service
Uses Google's Gemini Embedding API to generate 384-dimensional
embeddings for CodeChunks and stores them in PostgreSQL using pgvector.

Features:
- Structured embedding input formatting with symbol, language, path & lines.
- Safe truncation strategy (max 2000 characters of code).
- Hosted Gemini embedding generation (no local PyTorch model).
- Configurable batch processing.
- 384-dimensional vector validation.
- Normalized embeddings for cosine similarity.
- Idempotent generation without duplicate records.
"""

import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy.orm import Session
from google import genai
from google.genai import types

from app.core.config import settings
from app.models.code_chunk import CodeChunk
from app.models.embedding import Embedding
from app.models.file import File
from app.models.repository import Repository
from app.services.repository_stats import (
    get_repository_counts,
    has_no_supported_files,
    missing_chunks_reason,
)

logger = logging.getLogger("repomind.embedding")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_CODE_CHARS = 2000


# ---------------------------------------------------------------------------
# Gemini Embedding Generation
# ---------------------------------------------------------------------------

def _redact_secret(text: str, secret: str) -> str:
    """Remove secret values from error messages before logging or returning to clients."""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _create_genai_client(api_key: str):
    """Create a google-genai client with configured HTTP timeout."""
    timeout_ms = max(1, int(settings.GEMINI_TIMEOUT_SECONDS)) * 1000
    try:
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
    except TypeError:
        # Support simplified test doubles whose __init__ only accepts api_key.
        return genai.Client(api_key=api_key)


def _is_retryable_embedding_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    lowered = str(exc).lower()
    return any(
        marker in lowered
        for marker in (
            "resource_exhausted",
            "rate limit",
            "quota",
            "429",
            "503",
            "502",
            "504",
            "unavailable",
            "timeout",
            "timed out",
        )
    )


def _map_embedding_http_exception(exc: Exception, api_key: str) -> HTTPException:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    msg = _redact_secret(str(exc), api_key)
    lowered = msg.lower()
    if code == 429 or "resource_exhausted" in lowered or "rate limit" in lowered or "quota" in lowered:
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Gemini embedding rate limit exceeded: {msg}",
        )
    if code in (500, 502, 503, 504) or "unavailable" in lowered or "timeout" in lowered or "timed out" in lowered:
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Gemini embedding service unavailable: {msg}",
        )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Embedding generation failed: {msg}",
    )


def generate_embeddings(
    texts: List[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 32,
) -> List[List[float]]:
    """
    Generate normalized embeddings using Google's Gemini Embedding API.

    Args:
        texts: Input texts to embed.
        task_type: RETRIEVAL_DOCUMENT for repository chunks or
                   RETRIEVAL_QUERY for search queries.
        batch_size: Number of texts sent in each API request.

    Returns:
        A list of normalized 384-dimensional embedding vectors.
    """
    api_key = (settings.GEMINI_API_KEY or "").strip()
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="GEMINI_API_KEY is not configured.",
        )

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    if not texts:
        return []

    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Embedding input texts must not be empty.")

    effective_batch_size = min(batch_size, 100)

    try:
        client = _create_genai_client(api_key)
        all_vectors: List[List[float]] = []
        max_attempts = max(0, int(settings.GEMINI_MAX_RETRIES)) + 1

        for start in range(0, len(texts), effective_batch_size):
            batch = texts[start:start + effective_batch_size]

            response = None
            for attempt in range(1, max_attempts + 1):
                try:
                    response = client.models.embed_content(
                        model=settings.EMBEDDING_MODEL_NAME,
                        contents=batch,
                        config=types.EmbedContentConfig(
                            task_type=task_type,
                            output_dimensionality=settings.EMBEDDING_DIMENSION,
                        ),
                    )
                    break
                except Exception as batch_exc:
                    if _is_retryable_embedding_error(batch_exc) and attempt < max_attempts:
                        delay = min(2 ** (attempt - 1), 8)
                        logger.warning(
                            "Gemini embedding transient error on attempt %d/%d (%s); retrying in %ds",
                            attempt,
                            max_attempts,
                            type(batch_exc).__name__,
                            delay,
                        )
                        time.sleep(delay)
                        continue
                    raise

            if not response or not response.embeddings:
                raise ValueError("Gemini returned no embeddings.")

            for embedding in response.embeddings:
                vector = embedding.values

                if vector is None:
                    raise ValueError("Gemini returned an empty vector.")

                if len(vector) != settings.EMBEDDING_DIMENSION:
                    raise ValueError(
                        f"Expected {settings.EMBEDDING_DIMENSION} dimensions, "
                        f"received {len(vector)}."
                    )

                # Normalize vectors for cosine similarity.
                magnitude = math.sqrt(
                    sum(value * value for value in vector)
                )

                if magnitude == 0:
                    raise ValueError(
                        "Gemini returned a zero-magnitude vector."
                    )

                normalized_vector = [
                    value / magnitude for value in vector
                ]

                all_vectors.append(normalized_vector)

        if len(all_vectors) != len(texts):
            raise ValueError(
                "Gemini returned an unexpected number of embeddings."
            )

        return all_vectors

    except HTTPException:
        raise

    except Exception as exc:
        logger.error("Gemini embedding generation failed: %s", _redact_secret(str(exc), api_key))
        raise _map_embedding_http_exception(exc, api_key) from exc


# ---------------------------------------------------------------------------
# Chunk Formatting
# ---------------------------------------------------------------------------

def format_chunk_for_embedding(
    file_path: str,
    language: Optional[str],
    symbol_name: Optional[str],
    start_line: int,
    end_line: int,
    content: str,
    max_code_chars: int = MAX_CODE_CHARS,
) -> str:
    """
    Construct structured, semantically rich input for code embedding.

    Includes:
    - File path
    - Programming language
    - Symbol name
    - Line range
    - Code content
    """

    clean_code = (content or "").strip()

    if len(clean_code) > max_code_chars:
        clean_code = (
            clean_code[:max_code_chars]
            + "\n... [truncated for embedding]"
        )

    symbol_str = symbol_name if symbol_name else "module"
    lang_str = language if language else "unknown"

    return (
        f"File: {file_path}\n"
        f"Language: {lang_str}\n"
        f"Symbol: {symbol_str}\n"
        f"Lines: {start_line}-{end_line}\n\n"
        f"{clean_code}"
    )


# ---------------------------------------------------------------------------
# Generate Repository Embeddings
# ---------------------------------------------------------------------------

def generate_repository_embeddings(
    db: Session,
    repository_id: int,
    model_name: Optional[str] = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Generate Gemini embeddings for all code chunks in a repository.

    1. Check repository existence.
    2. Retrieve code chunks with file metadata.
    3. Validate that code chunks exist.
    4. Validate the active embedding model and dimension.
    5. Generate embeddings using Gemini.
    6. Remove existing embeddings for the same model.
    7. Save new embeddings and update repository status.
    """

    # 1. Fetch repository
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

    # 2. Fetch code chunks with file metadata
    chunks_with_file = (
        db.query(CodeChunk, File.file_path, File.language)
        .join(File, CodeChunk.file_id == File.id)
        .filter(File.repository_id == repository_id)
        .order_by(CodeChunk.id)
        .all()
    )

    if not chunks_with_file:
        counts = get_repository_counts(
            db, [repository_id]
        )[repository_id]

        next_step = (
            missing_chunks_reason(counts)
            if counts["file_count"] == 0
            or has_no_supported_files(counts)
            else (
                "Please run AST code parsing first "
                "(/api/repositories/{id}/parse) "
                "before generating embeddings."
            )
        )

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Repository '{repo.owner}/{repo.name}' "
                f"has no code chunks. {next_step}"
            ),
        )

    # 3. Validate active embedding model
    target_model_name = (
        model_name or settings.EMBEDDING_MODEL_NAME
    ).strip()

    if target_model_name != settings.EMBEDDING_MODEL_NAME:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Requested embedding model must match the active "
                "EMBEDDING_MODEL_NAME setting."
            ),
        )

    dim = settings.EMBEDDING_DIMENSION

    if dim != 384:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Expected 384 dimensions for the current database "
                f"schema, but configured dimension is {dim}."
            ),
        )

    # 4. Prepare structured texts
    texts = [
        format_chunk_for_embedding(
            file_path=fp,
            language=lang,
            symbol_name=chunk.symbol_name,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            content=chunk.content,
        )
        for chunk, fp, lang in chunks_with_file
    ]

    # 5. Generate normalized Gemini embeddings
    raw_vectors = generate_embeddings(
        texts=texts,
        task_type="RETRIEVAL_DOCUMENT",
        batch_size=batch_size,
    )

    chunk_ids = [
        chunk.id for chunk, _, _ in chunks_with_file
    ]

    try:
        # 6. Idempotent deduplication
        # Replace existing embeddings for these chunks and this model.
        (
            db.query(Embedding)
            .filter(
                Embedding.chunk_id.in_(chunk_ids),
                Embedding.model_name == target_model_name,
            )
            .delete(synchronize_session=False)
        )

        db.flush()

        # 7. Persist newly generated embeddings
        new_embeddings = [
            Embedding(
                chunk_id=chunk.id,
                vector=vec,
                model_name=target_model_name,
            )
            for (chunk, _, _), vec in zip(
                chunks_with_file, raw_vectors
            )
        ]

        db.bulk_save_objects(new_embeddings)

        # Update repository status
        repo.status = "indexed"

        db.commit()
    except Exception:
        db.rollback()
        raise

    logger.info(
        "Generated %d Gemini embeddings for repository %d",
        len(new_embeddings),
        repository_id,
    )

    return {
        "repository_id": repo.id,
        "repository_name": f"{repo.owner}/{repo.name}",
        "model_name": target_model_name,
        "dimension": dim,
        "chunks_embedded": len(new_embeddings),
        "total_chunks": len(chunks_with_file),
        "status": "completed",
    }


# ---------------------------------------------------------------------------
# Repository Embedding Status
# ---------------------------------------------------------------------------

def get_repository_embedding_status(
    db: Session,
    repository_id: int,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Check embedding progress and counts for a repository.
    """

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

    target_model_name = (
        model_name or settings.EMBEDDING_MODEL_NAME
    ).strip()

    chunk_ids = [
        row[0]
        for row in (
            db.query(CodeChunk.id)
            .join(File, CodeChunk.file_id == File.id)
            .filter(File.repository_id == repository_id)
            .all()
        )
    ]

    total_chunks = len(chunk_ids)

    embedded_chunks = (
        db.query(Embedding)
        .filter(
            Embedding.chunk_id.in_(chunk_ids),
            Embedding.model_name == target_model_name,
        )
        .count()
        if chunk_ids
        else 0
    )

    return {
        "repository_id": repo.id,
        "repository_name": f"{repo.owner}/{repo.name}",
        "total_chunks": total_chunks,
        "embedded_chunks": embedded_chunks,
        "model_name": target_model_name,
        "dimension": settings.EMBEDDING_DIMENSION,
        "is_fully_embedded": (
            total_chunks > 0
            and embedded_chunks == total_chunks
        ),
    }


# ---------------------------------------------------------------------------
# Repository Embeddings List
# ---------------------------------------------------------------------------

def get_repository_embeddings_list(
    db: Session,
    repository_id: int,
    limit: int = 50,
    offset: int = 0,
    model_name: Optional[str] = None,
) -> Tuple[int, List[Dict[str, Any]]]:
    """
    Retrieve a paginated list of embedding records
    with associated chunk and file metadata.
    """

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

    target_model = (
        model_name or settings.EMBEDDING_MODEL_NAME
    ).strip()

    query = (
        db.query(
            Embedding.id,
            Embedding.chunk_id,
            Embedding.model_name,
            Embedding.created_at,
            File.file_path,
            File.language,
            CodeChunk.symbol_name,
            CodeChunk.start_line,
            CodeChunk.end_line,
        )
        .join(CodeChunk, Embedding.chunk_id == CodeChunk.id)
        .join(File, CodeChunk.file_id == File.id)
        .filter(File.repository_id == repository_id)
        .filter(Embedding.model_name == target_model)
    )

    total = query.count()

    rows = (
        query.order_by(
            File.file_path,
            CodeChunk.start_line,
        )
        .offset(offset)
        .limit(limit)
        .all()
    )

    items = [
        {
            "id": r.id,
            "chunk_id": r.chunk_id,
            "file_path": r.file_path,
            "language": r.language,
            "symbol_name": r.symbol_name,
            "start_line": r.start_line,
            "end_line": r.end_line,
            "model_name": r.model_name,
            "created_at": r.created_at,
        }
        for r in rows
    ]

    return total, items
