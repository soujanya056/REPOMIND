"""
RepoMind Semantic Code Search Service (Phase 6: Semantic Code Search)

Performs natural-language semantic code search against pgvector dense embeddings
stored in PostgreSQL. Uses Sentence Transformers (all-MiniLM-L6-v2, 384 dimensions)
and cosine distance database-side filtering.
"""

import logging
import time
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.code_chunk import CodeChunk
from app.models.embedding import Embedding
from app.models.file import File
from app.models.repository import Repository
from app.services.embedding_service import get_embedding_model
from app.services.repository_stats import get_repository_counts, missing_chunks_reason

logger = logging.getLogger("repomind.search")


def get_embedding_availability(db: Session, repository_id: int) -> Dict[str, Any]:
    """
    Report which embedding models exist for a repository relative to the active model.

    Search and RAG both use this single helper so they can never disagree about
    whether usable embeddings exist (search only reads vectors stored under
    settings.EMBEDDING_MODEL_NAME).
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


def describe_embedding_mismatch(availability: Dict[str, Any]) -> str:
    """Human-readable explanation when embeddings exist only for a non-active model."""
    return (
        f"Embeddings exist for model(s) {availability['available_models']} but the backend is configured with "
        f"EMBEDDING_MODEL_NAME='{availability['active_model']}'. Re-run "
        "POST /api/repositories/{id}/embed with the active model, or set EMBEDDING_MODEL_NAME to match."
    )


def search_code_chunks(
    db: Session,
    repository_id: int,
    query: str,
    top_k: int = 5,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Executes a semantic code search over the given repository:

    1. Validates query string is non-empty.
    2. Validates repository exists in database (404 if not found).
    3. Checks whether repository has any embeddings generated.
    4. Encodes natural-language query using the cached SentenceTransformer singleton.
    5. Queries PostgreSQL pgvector using the native cosine_distance operator.
    6. Converts cosine distance to similarity score in [0.0, 1.0].
    7. Applies the configurable similarity threshold to suppress weak matches.
    8. Returns ranked results in descending relevance order.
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
    repo = db.query(Repository).filter(Repository.id == repository_id).first()
    if not repo:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository with ID {repository_id} not found.",
        )

    # 5. Check if repository has embeddings for the ACTIVE model
    availability = get_embedding_availability(db, repository_id)

    if not availability["has_active"]:
        if availability["has_any"]:
            message = (
                f"Repository '{repo.owner}/{repo.name}' has no embeddings for the active model. "
                + describe_embedding_mismatch(availability)
            )
        else:
            reason = missing_chunks_reason(get_repository_counts(db, [repository_id])[repository_id])
            message = f"Repository '{repo.owner}/{repo.name}' has no vector embeddings. " + (
                reason or "Please generate embeddings first via POST /api/repositories/{id}/embed."
            )
        logger.warning(
            "Search repo %d: no usable embeddings (active=%s, available=%s)",
            repository_id, availability["active_model"], availability["available_models"],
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

    # 6. Generate 384-dimensional query embedding
    try:
        t_enc_start = time.perf_counter()
        model = get_embedding_model(settings.EMBEDDING_MODEL_NAME)
        query_vector = model.encode(
            cleaned_query,
            normalize_embeddings=True,
        ).tolist()
        encode_ms = round((time.perf_counter() - t_enc_start) * 1000, 2)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate query embedding: {str(exc)}",
        ) from exc

    if len(query_vector) != settings.EMBEDDING_DIMENSION:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                f"Query vector dimension ({len(query_vector)}) does not match "
                f"configured vector dimension ({settings.EMBEDDING_DIMENSION})."
            ),
        )

    # 7. Database-side vector search using pgvector cosine_distance
    distance_expr = Embedding.vector.cosine_distance(query_vector)

    # Query joins: embeddings -> code_chunks -> files -> filter repository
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
        .filter(Embedding.model_name == settings.EMBEDDING_MODEL_NAME)
        .order_by(distance_expr.asc())
        .limit(effective_top_k)
    )

    t_sql_start = time.perf_counter()
    rows = query_stmt.all()
    sql_ms = round((time.perf_counter() - t_sql_start) * 1000, 2)

    # 8. Convert cosine distance to similarity score and filter by threshold
    # Cosine distance d = 1 - cos_sim for unit vectors, so cos_sim = 1 - d
    results: List[Dict[str, Any]] = []
    candidate_scores = []
    for r in rows:
        # Distance can be slightly negative due to floating point precision
        raw_dist = float(r.distance) if r.distance is not None else 1.0
        similarity = round(max(0.0, min(1.0, 1.0 - raw_dist)), 4)
        candidate_scores.append(f"{r.symbol_name or 'top-level'}:{similarity}")
        logger.debug(
            "Search candidate repo=%d chunk_id=%s file=%s symbol=%s lines=%s-%s similarity=%.4f threshold=%.2f -> %s",
            repository_id, r.chunk_id, r.file_path, r.symbol_name or "top-level",
            r.start_line, r.end_line, similarity, active_threshold,
            "ACCEPT" if similarity >= active_threshold else "reject",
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
        "Search repo %d query='%s' | encode: %.1fms | sql: %.1fms | candidates=%d (%s) | threshold=%.2f -> matches=%d",
        repository_id,
        cleaned_query[:50],
        encode_ms,
        sql_ms,
        len(rows),
        ", ".join(candidate_scores[:3]) if candidate_scores else "none",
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
