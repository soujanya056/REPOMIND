"""
RepoMind RAG Service (Phase 7: Configurable LLM-Based RAG Assistant)

Retrieval-Augmented Generation service:
1. Validates user queries.
2. Detects query intent (broad/architectural vs. specific symbol/logic search).
3. Performs pgvector semantic search over code embeddings with adaptive thresholding.
4. Supplements broad queries with repository file structure and module manifests.
5. Formats compact, cited code context.
6. Enforces strict anti-hallucination system prompt rules.
7. Invokes configurable LLM provider (Gemini, OpenAI, Ollama).
8. Delivers both streaming (SSE) and non-streaming answers with structured citations.
"""

import json
import logging
import time
from typing import Any, AsyncIterator, Dict, List, Optional
from fastapi import HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.config import settings
from app.llm import get_llm_provider
from app.llm.exceptions import LLMConfigurationError, LLMError
from app.models.code_chunk import CodeChunk
from app.models.file import File
from app.models.repository import Repository
from app.schemas.rag import RAGSourceItem
from app.services.rag_context import (  # noqa: F401  (re-exported for backward compatibility)
    BROAD_INTENT_KEYWORDS,
    build_repository_overview,
    build_system_prompt,
    build_user_prompt,
    is_broad_repository_query,
    sanitize_conversation_history,
)
from app.services.readme_service import fetch_readme
from app.services.repository_stats import get_repository_counts, missing_chunks_reason
from app.services.search_service import (
    describe_embedding_mismatch,
    get_embedding_availability,
    search_code_chunks,
)

logger = logging.getLogger("repomind.rag")

TRUNCATION_NOTE = "\n\n_[Response truncated: the model reached its output token limit.]_"
MAX_RAG_CONTEXT_CHARS = 24000


def _deduplicate_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove duplicate chunks while preserving ranked similarity order."""
    seen = set()
    unique: List[Dict[str, Any]] = []
    for chunk in chunks:
        key = (
            chunk.get("file_path"),
            chunk.get("start_line"),
            chunk.get("end_line"),
            (chunk.get("content") or "").strip(),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(chunk)
    return unique


def _load_overview_inputs(db: Session, repository_id: int):
    """Load repository metadata, file catalog and chunk count. Returns None if repo is missing."""
    repo = db.query(Repository).filter(Repository.id == repository_id).first()
    if not repo:
        return None
    files = (
        db.query(File)
        .filter(File.repository_id == repository_id)
        .order_by(File.file_path)
        .all()
    )
    chunk_count = (
        db.query(func.count(CodeChunk.id))
        .select_from(CodeChunk)
        .join(File, CodeChunk.file_id == File.id)
        .filter(File.repository_id == repository_id)
        .scalar()
        or 0
    )
    repo_info = {
        "owner": repo.owner,
        "name": repo.name,
        "github_url": repo.github_url,
        "default_branch": repo.default_branch,
        "status": repo.status,
    }
    file_info = [
        {"file_path": f.file_path, "language": f.language, "file_size": f.file_size or 0}
        for f in files
    ]
    return repo_info, file_info, int(chunk_count)


def get_repository_file_structure(
    db: Session,
    repository_id: int,
    readme: Optional[Dict[str, Any]] = None,
    include_readme_section: bool = False,
) -> str:
    """
    Construct a labelled repository overview (metadata, key files, directory summary,
    bounded file list and, optionally, README text) for architecture/summary questions.
    Returns "" when the repository is missing or has no cataloged files.
    """
    data = _load_overview_inputs(db, repository_id)
    if not data:
        return ""
    repo_info, file_info, chunk_count = data
    return build_repository_overview(
        repo_info,
        file_info,
        chunk_count=chunk_count,
        readme=readme,
        readme_max_chars=settings.RAG_README_MAX_CHARS,
        include_readme_section=include_readme_section,
    )


async def _build_broad_overview(db: Session, repository_id: int) -> tuple[str, bool]:
    """Overview + README for broad questions. Returns (overview_text, readme_included)."""
    data = _load_overview_inputs(db, repository_id)
    if not data:
        return "", False
    repo_info, file_info, chunk_count = data
    if not file_info:
        return "", False
    readme = await fetch_readme(repo_info["owner"], repo_info["name"], repo_info["default_branch"])
    overview = build_repository_overview(
        repo_info,
        file_info,
        chunk_count=chunk_count,
        readme=readme,
        readme_max_chars=settings.RAG_README_MAX_CHARS,
        include_readme_section=True,
    )
    return overview, bool(readme and readme.get("text"))


def _format_chunk_entry(idx: int, chunk: Dict[str, Any]) -> str:
    file_path = chunk.get("file_path", "unknown")
    symbol = chunk.get("symbol_name") or "top-level"
    start_line = chunk.get("start_line", 1)
    end_line = chunk.get("end_line", 1)
    language = chunk.get("language") or "text"
    content = chunk.get("content", "").strip()
    header = f"[{idx}] File: {file_path} | Symbol: {symbol} | Lines: {start_line}-{end_line} | Language: {language}"
    return f"{header}\n```{language}\n{content}\n```"


def select_context_chunks(
    chunks: List[Dict[str, Any]],
    repo_structure: Optional[str] = None,
    max_context_chars: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Deduplicate chunks and retain only those that fit within `max_context_chars`."""
    if not chunks:
        return []
    budget = MAX_RAG_CONTEXT_CHARS if max_context_chars is None else max_context_chars
    used_chars = len(repo_structure) if repo_structure else 0
    selected: List[Dict[str, Any]] = []
    for chunk in _deduplicate_chunks(chunks):
        idx = len(selected) + 1
        entry = _format_chunk_entry(idx, chunk)
        if idx > 1 and used_chars + len(entry) > budget:
            break
        selected.append(chunk)
        used_chars += len(entry)
    return selected


def build_rag_context(
    chunks: List[Dict[str, Any]],
    repo_structure: Optional[str] = None,
    max_context_chars: Optional[int] = None,
) -> str:
    """
    Format retrieved code chunks into a compact, structured context block with citations.
    Optionally prepends the labelled repository overview (metadata / structure / README).
    Deduplicates identical chunks and bounds total context size to protect token limits.
    """
    sections = []
    if repo_structure:
        sections.append(repo_structure)

    selected_chunks = select_context_chunks(chunks, repo_structure=repo_structure, max_context_chars=max_context_chars)
    if selected_chunks:
        context_lines = [_format_chunk_entry(idx, chunk) for idx, chunk in enumerate(selected_chunks, 1)]
        sections.append(
            "### SOURCE CODE CHUNKS (retrieved by semantic search; verified source code, cite as [n]):\n"
            + "\n\n".join(context_lines)
        )
    elif repo_structure:
        sections.append(
            "### SOURCE CODE CHUNKS: none were retrieved above the similarity threshold for this question."
        )
    else:
        sections.append("No code chunks available.")

    return "\n\n".join(sections)


def _prepare_sources(raw_chunks: List[Dict[str, Any]]) -> List[RAGSourceItem]:
    """Extract and validate structured citations from search result items."""
    sources: List[RAGSourceItem] = []
    for item in raw_chunks:
        sources.append(
            RAGSourceItem(
                chunk_id=item["chunk_id"],
                file_path=item["file_path"],
                symbol_name=item.get("symbol_name"),
                start_line=item["start_line"],
                end_line=item["end_line"],
                language=item.get("language"),
                similarity=item["similarity"],
            )
        )
    return sources


def _retrieve_rag_chunks(
    db: Session,
    repository_id: int,
    cleaned_question: str,
    effective_top_k: int,
    threshold: Optional[float],
) -> tuple[List[Dict[str, Any]], str, float, bool, Dict[str, Any]]:
    """
    Execute semantic retrieval with adaptive thresholding for broad/architectural queries.
    Returns (raw_chunks, repo_name, retrieval_ms, is_broad, retrieval_info).
    """
    is_broad = is_broad_repository_query(cleaned_question)
    info: Dict[str, Any] = {"fallback_applied": False, "top_similarity": None}

    # Adaptive threshold selection
    if threshold is not None:
        search_threshold = threshold
        search_top_k = effective_top_k
        threshold_source = "request override"
    elif is_broad:
        # Broad questions compare high-level English with code snippets; lower threshold captures entrypoints
        search_threshold = settings.RAG_BROAD_QUERY_THRESHOLD
        search_top_k = max(effective_top_k, 5)
        threshold_source = "RAG_BROAD_QUERY_THRESHOLD"
    else:
        # Specific technical questions use the standard RAG threshold
        search_threshold = settings.RAG_SIMILARITY_THRESHOLD
        search_top_k = effective_top_k
        threshold_source = "RAG_SIMILARITY_THRESHOLD"
    info["similarity_threshold"] = search_threshold

    start_retrieval = time.perf_counter()
    search_results = search_code_chunks(
        db=db,
        repository_id=repository_id,
        query=cleaned_question,
        top_k=search_top_k,
        threshold=search_threshold,
    )
    retrieval_ms = round((time.perf_counter() - start_retrieval) * 1000, 2)

    raw_chunks = _deduplicate_chunks(search_results.get("results", []))
    repo_name = search_results.get("repository_name", "")
    if search_results.get("message"):
        info["search_message"] = search_results["message"]

    # Adaptive fallback for technical queries with marginal similarity
    if not raw_chunks and threshold is None and not is_broad:
        min_sim = settings.RAG_FALLBACK_MIN_SIMILARITY
        fallback = search_code_chunks(
            db=db,
            repository_id=repository_id,
            query=cleaned_question,
            top_k=search_top_k,
            threshold=0.0,
        )
        candidates = fallback.get("results", [])
        best = candidates[0]["similarity"] if candidates else None
        info["top_similarity"] = best
        # Only accept fallback if top candidate has non-trivial relevance
        if candidates and best >= min_sim:
            raw_chunks = _deduplicate_chunks([c for c in candidates if c["similarity"] >= min_sim])
            info["fallback_applied"] = True
            logger.info(
                "Adaptive RAG threshold fallback applied: %d chunks accepted (top similarity: %.4f, floor: %.2f)",
                len(raw_chunks),
                best,
                min_sim,
            )
        else:
            logger.info(
                "Adaptive RAG fallback rejected: best candidate similarity=%s is below floor %.2f; "
                "no code evidence will be sent to the LLM",
                f"{best:.4f}" if best is not None else "n/a",
                min_sim,
            )
    elif raw_chunks:
        info["top_similarity"] = raw_chunks[0]["similarity"]

    logger.info(
        "RAG retrieval for repo %d ('%s') | broad=%s | threshold=%.2f (%s) | retrieval: %.1fms | chunks=%d | top_similarity=%s",
        repository_id,
        cleaned_question[:60],
        is_broad,
        search_threshold,
        threshold_source,
        retrieval_ms,
        len(raw_chunks),
        info["top_similarity"],
    )
    for rank, chunk in enumerate(raw_chunks, 1):
        logger.debug(
            "RAG chunk [%d] chunk_id=%s file=%s symbol=%s lines=%s-%s similarity=%.4f content_chars=%d",
            rank,
            chunk.get("chunk_id"),
            chunk.get("file_path"),
            chunk.get("symbol_name") or "top-level",
            chunk.get("start_line"),
            chunk.get("end_line"),
            chunk.get("similarity", 0.0),
            len(chunk.get("content", "")),
        )

    return raw_chunks, repo_name, retrieval_ms, is_broad, info


def _clamp_top_k(top_k: Optional[int]) -> int:
    """Apply RAG_DEFAULT_TOP_K and enforce RAG_MAX_TOP_K."""
    return max(1, min(top_k or settings.RAG_DEFAULT_TOP_K, settings.RAG_MAX_TOP_K))


def _embedding_unavailable_answer(availability: Dict[str, Any], reason: Optional[str] = None) -> str:
    """
    Message for repositories that have no usable embeddings for the active model.
    `reason` explains why there are no code chunks to embed, when that is the case.
    """
    if availability["has_any"]:
        return (
            "Retrieval is unavailable: " + describe_embedding_mismatch(availability)
            + " No answer was generated."
        )
    return (
        "Based on the retrieved code chunks, there is insufficient evidence in the repository to answer this question. "
        "This repository has no vector embeddings generated yet. "
        + (reason or "Please run Code Embedding first.")
    )


def _setup_reason(db: Session, repository_id: int, availability: Dict[str, Any]) -> Optional[str]:
    """Only repositories with no embeddings at all can be missing code chunks."""
    if availability["has_any"]:
        return None
    return missing_chunks_reason(get_repository_counts(db, [repository_id])[repository_id])


def _no_chunks_answer() -> str:
    return (
        "Based on the retrieved code chunks, there is insufficient evidence in the repository to answer this question. "
        "No code chunks matched your query with sufficient similarity."
    )


def _build_metrics(
    retrieval_ms: float,
    generation_ms: float,
    sources: List[RAGSourceItem],
    info: Dict[str, Any],
    is_broad: bool,
    prep: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {
        "retrieval_ms": retrieval_ms,
        "generation_ms": generation_ms,
        "total_chunks_retrieved": len(sources),
        "is_broad_query": is_broad,
        "similarity_threshold": info.get("similarity_threshold"),
        "top_similarity": info.get("top_similarity"),
        "fallback_applied": info.get("fallback_applied", False),
    }
    if prep:
        metrics["readme_included"] = prep["readme_included"]
        metrics["history_messages_dropped"] = prep["history_dropped"]
    return metrics


async def _prepare_generation(
    db: Session,
    repository_id: int,
    question: str,
    raw_chunks: List[Dict[str, Any]],
    is_broad: bool,
    conversation_history: Optional[List[Dict[str, str]]],
) -> Optional[Dict[str, Any]]:
    """
    Assemble prompts and sanitized history. Returns None when there is no evidence to
    send: no code chunks AND no repository overview (the evidence check is never bypassed).
    """
    overview, readme_included = "", False
    if is_broad:
        overview, readme_included = await _build_broad_overview(db, repository_id)

    if not raw_chunks and not overview:
        return None

    history, dropped = sanitize_conversation_history(
        conversation_history, max_messages=settings.RAG_HISTORY_MAX_MESSAGES
    )
    selected_chunks = select_context_chunks(raw_chunks, repo_structure=overview or None)
    context_str = build_rag_context(selected_chunks, repo_structure=overview or None)
    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(question, context_str, has_code_chunks=bool(selected_chunks))

    logger.info(
        "RAG prompt for repo %d | broad=%s | code_chunks=%d | overview=%s | readme=%s | "
        "context_chars=%d | prompt_chars=%d | history_in=%d history_sent=%d dropped=%d",
        repository_id, is_broad, len(selected_chunks), bool(overview), readme_included,
        len(context_str), len(user_prompt) + len(system_prompt),
        len(conversation_history or []), len(history or []), dropped,
    )
    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "history": history,
        "history_dropped": dropped,
        "readme_included": readme_included,
        "selected_chunks": selected_chunks,
    }


async def ask_repository(
    db: Session,
    repository_id: int,
    question: str,
    top_k: Optional[int] = None,
    threshold: Optional[float] = None,
    provider_name: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Perform complete non-streaming RAG question answering for a repository.
    """
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question must not be empty or whitespace.",
        )

    # 1. Resolve and validate LLM provider configuration
    try:
        provider = get_llm_provider(provider_name)
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=exc.message,
        ) from exc
    if not provider.is_configured:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"LLM provider '{provider.provider_name}' is not configured.",
        )

    # 2. Verify repository exists before checking embeddings or running vector search
    repo = db.query(Repository).filter(Repository.id == repository_id).first()
    if repo is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository with ID {repository_id} not found.",
        )
    repo_name = f"{repo.owner}/{repo.name}" if isinstance(getattr(repo, "owner", None), str) else ""

    def _canned(answer: str, retrieval_ms: float = 0.0) -> Dict[str, Any]:
        return {
            "repository_id": repository_id,
            "repository_name": repo_name,
            "question": cleaned_question,
            "answer": answer,
            "model_provider": provider.provider_name,
            "model_name": provider.model_name,
            "sources": [],
            "metrics": {
                "retrieval_ms": retrieval_ms,
                "generation_ms": 0.0,
                "total_chunks_retrieved": 0,
            },
        }

    # 3. Check embeddings exist for the ACTIVE model before invoking query embedding
    availability = get_embedding_availability(db, repository_id)
    if not availability["has_active"]:
        logger.warning(
            "RAG repo %d: no usable embeddings (active=%s, available=%s)",
            repository_id, availability["active_model"], availability["available_models"],
        )
        reason = _setup_reason(db, repository_id, availability)
        return _canned(_embedding_unavailable_answer(availability, reason))

    effective_top_k = _clamp_top_k(top_k)

    # 4. Semantic search retrieval with adaptive thresholding
    raw_chunks, search_repo_name, retrieval_ms, is_broad, info = _retrieve_rag_chunks(
        db=db,
        repository_id=repository_id,
        cleaned_question=cleaned_question,
        effective_top_k=effective_top_k,
        threshold=threshold,
    )
    repo_name = search_repo_name or repo_name

    # 5. Build prompts; refuse (without calling the LLM) when there is no evidence at all
    prep = await _prepare_generation(
        db, repository_id, cleaned_question, raw_chunks, is_broad, conversation_history
    )
    if prep is None:
        logger.info("RAG repo %d: no evidence retrieved; returning insufficient-evidence answer", repository_id)
        return _canned(_no_chunks_answer(), retrieval_ms=retrieval_ms)

    sources = _prepare_sources(prep["selected_chunks"])

    # 5. Invoke LLM provider
    start_gen = time.perf_counter()
    logger.info("Invoking LLM (%s/%s) for RAG answer on repo %d", provider.provider_name, provider.model_name, repository_id)
    try:
        response = await provider.generate(
            prompt=prep["user_prompt"],
            system_prompt=prep["system_prompt"],
            conversation_history=prep["history"],
        )
        generation_ms = round((time.perf_counter() - start_gen) * 1000, 2)
        answer_text = response.content or ""
        if not answer_text.strip():
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"LLM Provider Error ({provider.provider_name}): the model returned an empty answer.",
            )
        if response.usage and response.usage.get("truncated"):
            answer_text += TRUNCATION_NOTE
        logger.info("LLM generation completed in %.1fms (%d chars)", generation_ms, len(answer_text))
    except HTTPException:
        raise
    except LLMError as e:
        logger.error("LLM Provider Error (%s): %s", e.provider, e.message)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM Provider Error ({e.provider}): {e.message}",
        )
    except Exception as e:
        logger.error("Unexpected error during LLM generation: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate answer: {e}",
        )

    return {
        "repository_id": repository_id,
        "repository_name": repo_name,
        "question": cleaned_question,
        "answer": answer_text,
        "model_provider": provider.provider_name,
        "model_name": provider.model_name,
        "sources": sources,
        "metrics": _build_metrics(retrieval_ms, generation_ms, sources, info, is_broad, prep),
    }


async def stream_repository_chat(
    db: Session,
    repository_id: int,
    question: str,
    top_k: Optional[int] = None,
    threshold: Optional[float] = None,
    provider_name: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> AsyncIterator[str]:
    """
    Stream Server-Sent Events (SSE) tokens and final citation metadata.
    """
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        err_event = {"type": "error", "message": "Question must not be empty or whitespace."}
        yield f"data: {json.dumps(err_event)}\n\n"
        return

    # 1. Resolve LLM provider
    try:
        provider = get_llm_provider(provider_name)
    except Exception as e:
        err_event = {"type": "error", "message": f"Provider configuration error: {e}"}
        yield f"data: {json.dumps(err_event)}\n\n"
        return
    if not provider.is_configured:
        err_event = {"type": "error", "message": f"LLM provider '{provider.provider_name}' is not configured."}
        yield f"data: {json.dumps(err_event)}\n\n"
        return

    # Initial start event
    start_event = {
        "type": "start",
        "model_provider": provider.provider_name,
        "model_name": provider.model_name,
    }
    yield f"data: {json.dumps(start_event)}\n\n"

    def _canned_events(answer: str, retrieval_ms: float = 0.0, info: Optional[Dict[str, Any]] = None):
        token = f"data: {json.dumps({'type': 'token', 'content': answer})}\n\n"
        done_event = {
            "type": "done",
            "sources": [],
            "model_provider": provider.provider_name,
            "model_name": provider.model_name,
            "metrics": {
                "retrieval_ms": retrieval_ms,
                "generation_ms": 0.0,
                "total_chunks_retrieved": 0,
            },
        }
        return token, f"data: {json.dumps(done_event)}\n\n"

    # 2. Verify repository exists before inspecting embeddings
    repo = db.query(Repository).filter(Repository.id == repository_id).first()
    if repo is None:
        err_event = {"type": "error", "message": f"Repository with ID {repository_id} not found."}
        yield f"data: {json.dumps(err_event)}\n\n"
        return

    # 3. Check embeddings exist for the ACTIVE model (same helper search uses)
    availability = get_embedding_availability(db, repository_id)
    if not availability["has_active"]:
        logger.warning(
            "RAG repo %d: no usable embeddings (active=%s, available=%s)",
            repository_id, availability["active_model"], availability["available_models"],
        )
        reason = _setup_reason(db, repository_id, availability)
        for event in _canned_events(_embedding_unavailable_answer(availability, reason)):
            yield event
        return

    effective_top_k = _clamp_top_k(top_k)

    # 3. Semantic search retrieval with adaptive thresholding
    try:
        raw_chunks, repo_name, retrieval_ms, is_broad, info = _retrieve_rag_chunks(
            db=db,
            repository_id=repository_id,
            cleaned_question=cleaned_question,
            effective_top_k=effective_top_k,
            threshold=threshold,
        )
    except Exception as e:
        logger.error("RAG retrieval failed: %s", e)
        err_event = {"type": "error", "message": f"Retrieval failed: {e}"}
        yield f"data: {json.dumps(err_event)}\n\n"
        return

    # 4. Build prompts; refuse (without calling the LLM) when there is no evidence at all
    try:
        prep = await _prepare_generation(
            db, repository_id, cleaned_question, raw_chunks, is_broad, conversation_history
        )
    except Exception as e:
        logger.error("RAG context preparation failed: %s", e)
        err_event = {"type": "error", "message": f"Context preparation failed: {e}"}
        yield f"data: {json.dumps(err_event)}\n\n"
        return

    if prep is None:
        logger.info("RAG repo %d: no evidence retrieved; returning insufficient-evidence answer", repository_id)
        for event in _canned_events(_no_chunks_answer(), retrieval_ms=retrieval_ms):
            yield event
        return

    sources = _prepare_sources(prep["selected_chunks"])

    # 5. Stream LLM tokens
    start_gen = time.perf_counter()
    logger.info("Streaming LLM response (%s/%s) for RAG on repo %d", provider.provider_name, provider.model_name, repository_id)
    emitted_chars = 0
    try:
        stream = provider.generate_stream(
            prompt=prep["user_prompt"],
            system_prompt=prep["system_prompt"],
            conversation_history=prep["history"],
        )
        async for token in stream:
            emitted_chars += len(token)
            token_event = {"type": "token", "content": token}
            yield f"data: {json.dumps(token_event)}\n\n"

        if emitted_chars == 0:
            raise LLMError("the model returned an empty answer.", provider=provider.provider_name)

        generation_ms = round((time.perf_counter() - start_gen) * 1000, 2)
        done_event = {
            "type": "done",
            "sources": [s.model_dump() for s in sources],
            "model_provider": provider.provider_name,
            "model_name": provider.model_name,
            "metrics": _build_metrics(retrieval_ms, generation_ms, sources, info, is_broad, prep),
        }
        yield f"data: {json.dumps(done_event)}\n\n"
        logger.info("RAG SSE streaming finished in %.1fms (%d sources, %d chars)", generation_ms, len(sources), emitted_chars)
    except LLMError as e:
        logger.error("LLM Provider streaming error (%s): %s", e.provider, e.message)
        err_event = {
            "type": "error",
            "message": f"LLM Provider Error ({e.provider}): {e.message}",
            "provider": e.provider,
        }
        yield f"data: {json.dumps(err_event)}\n\n"
    except Exception as e:
        logger.error("Unexpected error during LLM streaming: %s", e)
        err_event = {"type": "error", "message": f"Generation failed: {e}"}
        yield f"data: {json.dumps(err_event)}\n\n"
