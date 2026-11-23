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
from sqlalchemy.orm import Session

from app.core.config import settings
from app.llm import get_llm_provider
from app.llm.exceptions import LLMError
from app.models.code_chunk import CodeChunk
from app.models.embedding import Embedding
from app.models.file import File
from app.models.repository import Repository
from app.schemas.rag import RAGSourceItem
from app.services.search_service import search_code_chunks

logger = logging.getLogger("repomind.rag")

# Keywords that indicate broad, high-level, or structural questions about the repository
BROAD_INTENT_KEYWORDS = [
    "architecture",
    "architectural",
    "summarize",
    "summary",
    "overview",
    "structure",
    "design",
    "explain this project",
    "explain the project",
    "explain this repo",
    "explain the repo",
    "explain this codebase",
    "how does this project work",
    "how does this repository work",
    "what does this repo",
    "what does this project do",
    "what is this project",
    "what is this repository",
    "main functionality",
    "components",
    "modules overview",
    "file structure",
]


def is_broad_repository_query(query: str) -> bool:
    """Check if query is asking for broad architecture, summary, or repository overview."""
    q = (query or "").lower().strip()
    return any(k in q for k in BROAD_INTENT_KEYWORDS)


def get_repository_file_structure(db: Session, repository_id: int) -> str:
    """
    Construct a concise file tree and module summary for the repository.
    Enables the LLM to understand overall codebase organization for architecture/summary questions.
    """
    repo = db.query(Repository).filter(Repository.id == repository_id).first()
    if not repo:
        return ""
    files = (
        db.query(File)
        .filter(File.repository_id == repository_id)
        .order_by(File.file_path)
        .all()
    )
    if not files:
        return ""
    lines = [
        f"- {f.file_path} ({f.language or 'unknown'}, {round(f.file_size / 1024, 1)} KB)"
        for f in files
    ]
    return (
        f"Repository: {repo.owner}/{repo.name} (branch: {repo.default_branch})\n"
        f"Cataloged Source Files ({len(files)} total):\n" + "\n".join(lines[:40])
    )


def build_rag_context(
    chunks: List[Dict[str, Any]],
    repo_structure: Optional[str] = None,
) -> str:
    """
    Format retrieved code chunks into a compact, structured context block with citations.
    Optionally prepends the repository file manifest for architectural context.
    """
    sections = []
    if repo_structure:
        sections.append(f"### Repository File Structure & Modules:\n{repo_structure}")

    if chunks:
        context_lines = []
        for idx, chunk in enumerate(chunks, 1):
            file_path = chunk.get("file_path", "unknown")
            symbol = chunk.get("symbol_name") or "top-level"
            start_line = chunk.get("start_line", 1)
            end_line = chunk.get("end_line", 1)
            language = chunk.get("language") or "text"
            content = chunk.get("content", "").strip()

            header = f"[{idx}] File: {file_path} | Symbol: {symbol} | Lines: {start_line}-{end_line} | Language: {language}"
            code_block = f"```{language}\n{content}\n```"
            context_lines.append(f"{header}\n{code_block}")
        sections.append("### Retrieved Source Code Chunks:\n" + "\n\n".join(context_lines))
    elif not repo_structure:
        sections.append("No code chunks available.")

    return "\n\n".join(sections)


def build_system_prompt() -> str:
    """
    Construct the anti-hallucination system prompt for the code assistant.
    """
    return (
        "You are RepoMind AI Assistant, an expert code analysis and repository intelligence engine.\n"
        "Your objective is to answer developer questions about a GitHub repository using ONLY the provided code context and repository manifest.\n\n"
        "CRITICAL RULES:\n"
        "1. Ground your answers STRICTLY and EXCLUSIVELY in the provided code snippets and repository file manifest.\n"
        "2. DO NOT hallucinate or invent file paths, symbol/function names, code behavior, or line numbers.\n"
        "3. When discussing code snippets, always cite your references using bracketed numbers like [1], [2] corresponding to the provided sources.\n"
        "4. If answering architecture or summary questions based on the repository file structure and code chunks, explain how the files and modules relate to one another.\n"
        "5. If the provided context does not contain enough evidence to answer a specific technical question, state explicitly:\n"
        "   \"Based on the retrieved code chunks, there is insufficient evidence in the codebase to answer this question.\"\n"
        "   You may explain what related files or symbols are present in the context, but do not guess.\n"
        "6. Clearly distinguish between direct facts verified in the code and reasonable developer inferences.\n"
        "7. Provide clear, structured, markdown-formatted explanations."
    )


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
) -> tuple[List[Dict[str, Any]], str, float, bool]:
    """
    Execute semantic retrieval with adaptive thresholding for broad/architectural queries.
    Returns (raw_chunks, repo_name, retrieval_ms, is_broad).
    """
    is_broad = is_broad_repository_query(cleaned_question)

    # Adaptive threshold selection
    if threshold is not None:
        search_threshold = threshold
        search_top_k = effective_top_k
    elif is_broad:
        # Broad questions compare high-level English with code snippets; lower threshold captures entrypoints
        search_threshold = settings.RAG_BROAD_QUERY_THRESHOLD
        search_top_k = max(effective_top_k, 5)
    else:
        # Specific technical questions use the standard RAG threshold (0.10)
        search_threshold = settings.RAG_SIMILARITY_THRESHOLD
        search_top_k = effective_top_k

    start_retrieval = time.perf_counter()
    search_results = search_code_chunks(
        db=db,
        repository_id=repository_id,
        query=cleaned_question,
        top_k=search_top_k,
        threshold=search_threshold,
    )
    retrieval_ms = round((time.perf_counter() - start_retrieval) * 1000, 2)

    raw_chunks = search_results.get("results", [])
    repo_name = search_results.get("repository_name", "")

    # Adaptive fallback for technical queries with marginal similarity
    if not raw_chunks and threshold is None and not is_broad:
        fallback = search_code_chunks(
            db=db,
            repository_id=repository_id,
            query=cleaned_question,
            top_k=search_top_k,
            threshold=0.0,
        )
        candidates = fallback.get("results", [])
        # Only accept fallback if top candidate has non-trivial relevance (>= 0.05)
        if candidates and candidates[0]["similarity"] >= 0.05:
            raw_chunks = [c for c in candidates if c["similarity"] >= 0.05]
            logger.info(
                "Adaptive RAG threshold fallback applied: %d chunks accepted (top similarity: %.4f)",
                len(raw_chunks),
                candidates[0]["similarity"],
            )

    logger.info(
        "RAG retrieval for repo %d ('%s') | broad=%s | threshold=%.2f | retrieval: %.1fms | chunks=%d",
        repository_id,
        cleaned_question[:60],
        is_broad,
        search_threshold,
        retrieval_ms,
        len(raw_chunks),
    )

    return raw_chunks, repo_name, retrieval_ms, is_broad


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

    # 1. Resolve LLM provider
    provider = get_llm_provider(provider_name)
    effective_top_k = top_k or settings.RAG_DEFAULT_TOP_K

    # 2. Semantic search retrieval with adaptive thresholding
    raw_chunks, repo_name, retrieval_ms, is_broad = _retrieve_rag_chunks(
        db=db,
        repository_id=repository_id,
        cleaned_question=cleaned_question,
        effective_top_k=effective_top_k,
        threshold=threshold,
    )
    sources = _prepare_sources(raw_chunks)

    # 3. Check if repository has any embeddings generated at all
    has_embeddings = (
        db.query(Embedding.id)
        .join(CodeChunk, Embedding.chunk_id == CodeChunk.id)
        .join(File, CodeChunk.file_id == File.id)
        .filter(File.repository_id == repository_id)
        .first()
    )

    if not has_embeddings:
        return {
            "repository_id": repository_id,
            "repository_name": repo_name,
            "question": cleaned_question,
            "answer": (
                "Based on the retrieved code chunks, there is insufficient evidence in the repository to answer this question. "
                "This repository has no vector embeddings generated yet. Please run Code Embedding first."
            ),
            "model_provider": provider.provider_name,
            "model_name": provider.model_name,
            "sources": [],
            "metrics": {
                "retrieval_ms": retrieval_ms,
                "generation_ms": 0.0,
                "total_chunks_retrieved": 0,
            },
        }

    # Fetch file structure if broad query
    repo_structure = get_repository_file_structure(db, repository_id) if is_broad else None

    # 4. Handle insufficient context: if neither chunks nor broad file structure exist
    if not raw_chunks and not repo_structure:
        return {
            "repository_id": repository_id,
            "repository_name": repo_name,
            "question": cleaned_question,
            "answer": (
                "Based on the retrieved code chunks, there is insufficient evidence in the repository to answer this question. "
                "No code chunks matched your query with sufficient similarity."
            ),
            "model_provider": provider.provider_name,
            "model_name": provider.model_name,
            "sources": [],
            "metrics": {
                "retrieval_ms": retrieval_ms,
                "generation_ms": 0.0,
                "total_chunks_retrieved": 0,
            },
        }

    # 5. Construct prompt and context
    context_str = build_rag_context(raw_chunks, repo_structure=repo_structure)
    system_prompt = build_system_prompt()
    user_prompt = (
        f"Question: {cleaned_question}\n\n"
        f"Repository Context:\n{context_str}\n\n"
        f"Please answer the question thoroughly and objectively based on the context above. Cite sources [1], [2], etc. where applicable."
    )

    # 6. Invoke LLM provider
    start_gen = time.perf_counter()
    logger.info("Invoking LLM (%s/%s) for RAG answer on repo %d", provider.provider_name, provider.model_name, repository_id)
    try:
        response = await provider.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            conversation_history=conversation_history,
        )
        generation_ms = round((time.perf_counter() - start_gen) * 1000, 2)
        answer_text = response.content
        logger.info("LLM generation completed in %.1fms (%d chars)", generation_ms, len(answer_text))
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
        "metrics": {
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "total_chunks_retrieved": len(sources),
        },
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

    # Initial start event
    start_event = {
        "type": "start",
        "model_provider": provider.provider_name,
        "model_name": provider.model_name,
    }
    yield f"data: {json.dumps(start_event)}\n\n"

    # 2. Check if repository has any embeddings
    has_embeddings = (
        db.query(Embedding.id)
        .join(CodeChunk, Embedding.chunk_id == CodeChunk.id)
        .join(File, CodeChunk.file_id == File.id)
        .filter(File.repository_id == repository_id)
        .first()
    )

    if not has_embeddings:
        no_chunk_msg = (
            "Based on the retrieved code chunks, there is insufficient evidence in the repository to answer this question. "
            "This repository has no vector embeddings generated yet. Please run Code Embedding first."
        )
        yield f"data: {json.dumps({'type': 'token', 'content': no_chunk_msg})}\n\n"
        done_event = {
            "type": "done",
            "sources": [],
            "model_provider": provider.provider_name,
            "model_name": provider.model_name,
            "metrics": {
                "retrieval_ms": 0.0,
                "generation_ms": 0.0,
                "total_chunks_retrieved": 0,
            },
        }
        yield f"data: {json.dumps(done_event)}\n\n"
        return

    effective_top_k = top_k or settings.RAG_DEFAULT_TOP_K

    # 3. Semantic search retrieval with adaptive thresholding
    try:
        raw_chunks, repo_name, retrieval_ms, is_broad = _retrieve_rag_chunks(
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

    sources = _prepare_sources(raw_chunks)
    repo_structure = get_repository_file_structure(db, repository_id) if is_broad else None

    # 4. Handle insufficient context
    if not raw_chunks and not repo_structure:
        no_chunk_msg = (
            "Based on the retrieved code chunks, there is insufficient evidence in the repository to answer this question. "
            "No code chunks matched your query with sufficient similarity."
        )
        yield f"data: {json.dumps({'type': 'token', 'content': no_chunk_msg})}\n\n"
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
        yield f"data: {json.dumps(done_event)}\n\n"
        return

    # 5. Construct prompt and context
    context_str = build_rag_context(raw_chunks, repo_structure=repo_structure)
    system_prompt = build_system_prompt()
    user_prompt = (
        f"Question: {cleaned_question}\n\n"
        f"Repository Context:\n{context_str}\n\n"
        f"Please answer the question thoroughly and objectively based on the context above. Cite sources [1], [2], etc. where applicable."
    )

    # 6. Stream LLM tokens
    start_gen = time.perf_counter()
    logger.info("Streaming LLM response (%s/%s) for RAG on repo %d", provider.provider_name, provider.model_name, repository_id)
    try:
        stream = provider.generate_stream(
            prompt=user_prompt,
            system_prompt=system_prompt,
            conversation_history=conversation_history,
        )
        async for token in stream:
            token_event = {"type": "token", "content": token}
            yield f"data: {json.dumps(token_event)}\n\n"

        generation_ms = round((time.perf_counter() - start_gen) * 1000, 2)
        done_event = {
            "type": "done",
            "sources": [s.model_dump() for s in sources],
            "model_provider": provider.provider_name,
            "model_name": provider.model_name,
            "metrics": {
                "retrieval_ms": retrieval_ms,
                "generation_ms": generation_ms,
                "total_chunks_retrieved": len(sources),
            },
        }
        yield f"data: {json.dumps(done_event)}\n\n"
        logger.info("RAG SSE streaming finished in %.1fms (%d sources)", generation_ms, len(sources))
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
