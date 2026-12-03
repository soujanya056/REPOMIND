"""
RepoMind Embedding Generation Service (Phase 5: Embedding Generation)

Generates 384-dimensional dense vector embeddings for CodeChunks using
Sentence Transformers (default: all-MiniLM-L6-v2) and stores them in
PostgreSQL using pgvector.

Features:
- Structured embedding input formatting with symbol, language, path & lines.
- Safe truncation strategy (max 2000 chars of code) to preserve context.
- Cached singleton model loading.
- Model dimension validation against pgvector schema (384 dimensions).
- Idempotent generation: replaces old embeddings for the specified model without duplicates.
- Safe re-generation on model change.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

# Suppress HuggingFace symlink warning on Windows environments
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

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
# Truncation & Formatting Constants
# ---------------------------------------------------------------------------
MAX_CODE_CHARS = 2000  # ~400-500 tokens, fits sentence-transformer context smoothly

# ---------------------------------------------------------------------------
# Global Singleton Model Cache
# ---------------------------------------------------------------------------
_embedding_model = None
_loaded_model_name: Optional[str] = None


def get_embedding_model(model_name: Optional[str] = None):
    """
    Retrieves or lazily initializes the SentenceTransformer model singleton.
    Cached across requests for optimal performance.
    """
    global _embedding_model, _loaded_model_name
    target_name = (model_name or settings.EMBEDDING_MODEL_NAME).strip()

    if _embedding_model is None or _loaded_model_name != target_name:
        try:
            from sentence_transformers import SentenceTransformer

            _embedding_model = SentenceTransformer(target_name)
            _loaded_model_name = target_name
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to load SentenceTransformer model '{target_name}': {str(exc)}",
            ) from exc

    return _embedding_model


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
    Constructs structured, semantically rich input for code embedding:
    - Path and Language provide domain context (e.g. backend/app/auth.py, python)
    - Symbol and Line range provide structural AST reference (e.g. authenticate_user)
    - Code content is truncated to `max_code_chars` while preserving leading logic
      and appending an indicator if truncated.
    """
    clean_code = (content or "").strip()
    if len(clean_code) > max_code_chars:
        clean_code = clean_code[:max_code_chars] + "\n... [truncated for embedding]"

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
# Public Service API: Generate Repository Embeddings
# ---------------------------------------------------------------------------

def generate_repository_embeddings(
    db: Session,
    repository_id: int,
    model_name: Optional[str] = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Generates 384-dimensional vector embeddings for all code chunks in a repository.

    1. Checks repository existence (404 if not found).
    2. Retrieves all CodeChunks joined with File metadata for the repository.
    3. Validates that code chunks exist (400 if repository hasn't been parsed).
    4. Validates model dimension against database schema (384 dims).
    5. Formats structured text inputs and encodes embeddings via SentenceTransformer.
    6. Atomically deletes existing embeddings for (chunk_ids, model_name) to prevent duplicates.
    7. Persists Vector objects in pgvector and commits transaction.
    """
    # 1. Fetch repository
    repo = db.query(Repository).filter(Repository.id == repository_id).first()
    if not repo:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository with ID {repository_id} not found.",
        )

    # 2. Fetch all code chunks for this repository
    chunks_with_file = (
        db.query(CodeChunk, File.file_path, File.language)
        .join(File, CodeChunk.file_id == File.id)
        .filter(File.repository_id == repository_id)
        .order_by(CodeChunk.id)
        .all()
    )

    if not chunks_with_file:
        counts = get_repository_counts(db, [repository_id])[repository_id]
        next_step = (
            missing_chunks_reason(counts)
            if counts["file_count"] == 0 or has_no_supported_files(counts)
            else "Please run AST code parsing first (/api/repositories/{id}/parse) "
            "before generating embeddings."
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Repository '{repo.owner}/{repo.name}' has no code chunks. {next_step}",
        )

    # 3. Model validation & loading
    target_model_name = (model_name or settings.EMBEDDING_MODEL_NAME).strip()
    if target_model_name != settings.EMBEDDING_MODEL_NAME:
        logger.warning(
            "Embedding repository %d with model '%s' but the active EMBEDDING_MODEL_NAME is '%s'. "
            "Semantic search and the RAG assistant only read embeddings for the active model, "
            "so these vectors will NOT be used until the settings match.",
            repository_id, target_model_name, settings.EMBEDDING_MODEL_NAME,
        )
    model = get_embedding_model(target_model_name)

    dim = model.get_sentence_embedding_dimension()
    if dim != settings.EMBEDDING_DIMENSION:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Model '{target_model_name}' produces {dim}-dimensional vectors, "
                f"but database schema expects {settings.EMBEDDING_DIMENSION}-dimensional vectors."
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

    # 5. Generate normalized embeddings (enables cosine similarity via dot product)
    try:
        raw_vectors = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Embedding generation failed: {str(exc)}",
        ) from exc

    chunk_ids = [chunk.id for chunk, _, _ in chunks_with_file]

    # 6. Idempotent deduplication: replace existing embeddings for (chunk_ids, model_name)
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
            vector=vec.tolist(),
            model_name=target_model_name,
        )
        for (chunk, _, _), vec in zip(chunks_with_file, raw_vectors)
    ]

    db.bulk_save_objects(new_embeddings)

    # Update repo status to reflect embedding completion
    repo.status = "indexed"
    db.commit()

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
# Public Service API: Status & Inspection
# ---------------------------------------------------------------------------

def get_repository_embedding_status(
    db: Session,
    repository_id: int,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Checks the embedding progress and counts for a repository.
    """
    repo = db.query(Repository).filter(Repository.id == repository_id).first()
    if not repo:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository with ID {repository_id} not found.",
        )

    target_model_name = (model_name or settings.EMBEDDING_MODEL_NAME).strip()

    chunk_ids = [
        row[0]
        for row in db.query(CodeChunk.id)
        .join(File, CodeChunk.file_id == File.id)
        .filter(File.repository_id == repository_id)
        .all()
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
        "is_fully_embedded": (total_chunks > 0 and embedded_chunks == total_chunks),
    }


def get_repository_embeddings_list(
    db: Session,
    repository_id: int,
    limit: int = 50,
    offset: int = 0,
    model_name: Optional[str] = None,
) -> Tuple[int, List[Dict[str, Any]]]:
    """
    Retrieves a paginated list of embedding records with associated chunk and file metadata.
    """
    repo = db.query(Repository).filter(Repository.id == repository_id).first()
    if not repo:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository with ID {repository_id} not found.",
        )

    target_model = (model_name or settings.EMBEDDING_MODEL_NAME).strip()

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
        query.order_by(File.file_path, CodeChunk.start_line)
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
