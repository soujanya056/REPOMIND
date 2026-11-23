from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.code_chunk import CodeChunk
from app.models.embedding import Embedding
from app.models.file import File
from app.models.repository import Repository
from app.schemas.rag import RAGChatRequest, RAGChatResponse
from app.schemas.repository import (
    CodeChunkResponse,
    EmbedRepositoryRequest,
    EmbedRepositoryResponse,
    EmbeddingItemResponse,
    EmbeddingStatusResponse,
    FileSummary,
    ParseRepositoryResponse,
    RepositoryChunksResponse,
    RepositoryEmbeddingsListResponse,
    RepositoryImportRequest,
    RepositoryImportResponse,
    RepositoryResponse,
    SearchQueryRequest,
    SearchQueryResponse,
)
from app.services.code_parser import parse_repository_chunks
from app.services.embedding_service import (
    generate_repository_embeddings,
    get_repository_embedding_status,
    get_repository_embeddings_list,
)
from app.services.rag_service import ask_repository, stream_repository_chat
from app.services.repository_service import import_repository
from app.services.search_service import search_code_chunks

router = APIRouter(prefix="/repositories", tags=["Repositories"])


# ---------------------------------------------------------------------------
# Import / List / Detail Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/import",
    response_model=RepositoryImportResponse,
    status_code=status.HTTP_200_OK,
    summary="Import GitHub Repository",
    description=(
        "Validates a public GitHub repository URL, shallow clones the repository, "
        "scans supported source code files, and persists repository and file metadata "
        "in PostgreSQL."
    ),
)
def import_repo_endpoint(
    request: RepositoryImportRequest,
    db: Session = Depends(get_db),
) -> RepositoryImportResponse:
    """Import and analyze a public GitHub repository."""
    result = import_repository(
        db=db,
        github_url=request.github_url,
        branch=request.branch,
    )
    return RepositoryImportResponse(**result)


@router.get(
    "",
    response_model=List[RepositoryResponse],
    summary="List all indexed repositories",
)
def list_repositories(db: Session = Depends(get_db)) -> List[RepositoryResponse]:
    """Retrieve all ingested repositories with file, chunk, and embedding counts."""
    repos = db.query(Repository).order_by(Repository.updated_at.desc()).all()
    results = []
    for r in repos:
        file_ids = [
            row[0]
            for row in db.query(File.id).filter(File.repository_id == r.id).all()
        ]
        file_count = len(file_ids)

        if file_ids:
            chunk_ids = [
                row[0]
                for row in db.query(CodeChunk.id).filter(CodeChunk.file_id.in_(file_ids)).all()
            ]
            chunk_count = len(chunk_ids)
            embedding_count = (
                db.query(Embedding).filter(Embedding.chunk_id.in_(chunk_ids)).count()
                if chunk_ids
                else 0
            )
        else:
            chunk_count = 0
            embedding_count = 0

        results.append(
            RepositoryResponse(
                id=r.id,
                name=r.name,
                github_url=r.github_url,
                owner=r.owner,
                default_branch=r.default_branch,
                status=r.status,
                created_at=r.created_at,
                updated_at=r.updated_at,
                file_count=file_count,
                chunk_count=chunk_count,
                embedding_count=embedding_count,
            )
        )
    return results


@router.get(
    "/{repo_id}",
    response_model=RepositoryResponse,
    summary="Get repository details by ID",
)
def get_repository(
    repo_id: int,
    db: Session = Depends(get_db),
) -> RepositoryResponse:
    """Retrieve a single repository by its ID with full counts."""
    repo = db.query(Repository).filter(Repository.id == repo_id).first()
    if not repo:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository with ID {repo_id} not found.",
        )
    file_ids = [
        row[0]
        for row in db.query(File.id).filter(File.repository_id == repo.id).all()
    ]
    file_count = len(file_ids)

    if file_ids:
        chunk_ids = [
            row[0]
            for row in db.query(CodeChunk.id).filter(CodeChunk.file_id.in_(file_ids)).all()
        ]
        chunk_count = len(chunk_ids)
        embedding_count = (
            db.query(Embedding).filter(Embedding.chunk_id.in_(chunk_ids)).count()
            if chunk_ids
            else 0
        )
    else:
        chunk_count = 0
        embedding_count = 0

    return RepositoryResponse(
        id=repo.id,
        name=repo.name,
        github_url=repo.github_url,
        owner=repo.owner,
        default_branch=repo.default_branch,
        status=repo.status,
        created_at=repo.created_at,
        updated_at=repo.updated_at,
        file_count=file_count,
        chunk_count=chunk_count,
        embedding_count=embedding_count,
    )


@router.get(
    "/{repo_id}/files",
    response_model=List[FileSummary],
    summary="Get files for a repository",
)
def get_repository_files(
    repo_id: int,
    db: Session = Depends(get_db),
) -> List[FileSummary]:
    """Retrieve all source files for a given repository."""
    repo = db.query(Repository).filter(Repository.id == repo_id).first()
    if not repo:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository with ID {repo_id} not found.",
        )
    files = (
        db.query(File)
        .filter(File.repository_id == repo.id)
        .order_by(File.file_path)
        .all()
    )
    return [FileSummary.model_validate(f) for f in files]


# ---------------------------------------------------------------------------
# Phase 4: Tree-sitter Parsing Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/{repo_id}/parse",
    response_model=ParseRepositoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Parse repository with Tree-sitter AST",
    description=(
        "Clones the repository, parses Python / JavaScript / TypeScript source files "
        "using Tree-sitter, extracts top-level functions, classes, methods, interfaces, "
        "and type aliases, then persists them as CodeChunk records. "
        "Safe to call multiple times — previous chunks are replaced, not duplicated."
    ),
)
def parse_repository_endpoint(
    repo_id: int,
    db: Session = Depends(get_db),
) -> ParseRepositoryResponse:
    """
    Trigger AST-based code parsing for all supported source files in a repository.
    Returns a summary of the parsing run.
    """
    result = parse_repository_chunks(db=db, repository_id=repo_id)
    return ParseRepositoryResponse(**result)


@router.get(
    "/{repo_id}/chunks",
    response_model=RepositoryChunksResponse,
    summary="List extracted code chunks for a repository",
    description=(
        "Returns the CodeChunk records extracted from a repository. "
        "Optionally filter by language or file path, and paginate with limit/offset."
    ),
)
def get_repository_chunks(
    repo_id: int,
    language: Optional[str] = Query(None, description="Filter chunks by language (e.g. python, javascript, typescript)"),
    limit: int = Query(50, ge=1, le=500, description="Maximum chunks to return"),
    offset: int = Query(0, ge=0, description="Number of chunks to skip"),
    db: Session = Depends(get_db),
) -> RepositoryChunksResponse:
    """
    Retrieve all code chunks for a given repository with optional language filtering.
    """
    repo = db.query(Repository).filter(Repository.id == repo_id).first()
    if not repo:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository with ID {repo_id} not found.",
        )

    base_q = (
        db.query(CodeChunk, File.file_path, File.language)
        .join(File, CodeChunk.file_id == File.id)
        .filter(File.repository_id == repo_id)
    )

    if language:
        base_q = base_q.filter(File.language == language.lower().strip())

    total = base_q.count()
    rows = (
        base_q.order_by(File.file_path, CodeChunk.start_line)
        .offset(offset)
        .limit(limit)
        .all()
    )

    chunks_out = [
        CodeChunkResponse(
            id=chunk.id,
            file_id=chunk.file_id,
            file_path=fp,
            language=lang,
            symbol_name=chunk.symbol_name,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            content=chunk.content,
            created_at=chunk.created_at,
        )
        for chunk, fp, lang in rows
    ]

    return RepositoryChunksResponse(
        total=total,
        repository_id=repo_id,
        chunks=chunks_out,
    )


# ---------------------------------------------------------------------------
# Phase 5: Embedding Generation Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/{repo_id}/embed",
    response_model=EmbedRepositoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate vector embeddings for code chunks",
    description=(
        "Encodes all CodeChunks belonging to the repository into 384-dimensional dense vectors "
        "using Sentence Transformers (all-MiniLM-L6-v2) and stores them in PostgreSQL pgvector. "
        "Idempotent: replaces previous embeddings for the specified model without duplicates."
    ),
)
def embed_repository_endpoint(
    repo_id: int,
    request: Optional[EmbedRepositoryRequest] = None,
    db: Session = Depends(get_db),
) -> EmbedRepositoryResponse:
    """
    Trigger vector embedding generation for all code chunks in a repository.
    """
    model_name = request.model_name if request else None
    result = generate_repository_embeddings(
        db=db,
        repository_id=repo_id,
        model_name=model_name,
    )
    return EmbedRepositoryResponse(**result)


@router.get(
    "/{repo_id}/embeddings/status",
    response_model=EmbeddingStatusResponse,
    summary="Get embedding generation status and counts",
    description="Returns the total chunks, embedded chunk count, active model, and completion status.",
)
def get_embedding_status_endpoint(
    repo_id: int,
    model_name: Optional[str] = Query(None, description="Optional model name to check"),
    db: Session = Depends(get_db),
) -> EmbeddingStatusResponse:
    """Inspect embedding progress and vector counts for a repository."""
    result = get_repository_embedding_status(
        db=db,
        repository_id=repo_id,
        model_name=model_name,
    )
    return EmbeddingStatusResponse(**result)


@router.get(
    "/{repo_id}/embeddings",
    response_model=RepositoryEmbeddingsListResponse,
    summary="List code chunk embeddings metadata",
    description="Returns paginated embedding records with symbol and file metadata (excluding raw vectors).",
)
def get_repository_embeddings_endpoint(
    repo_id: int,
    limit: int = Query(50, ge=1, le=500, description="Maximum embeddings to return"),
    offset: int = Query(0, ge=0, description="Number of embeddings to skip"),
    model_name: Optional[str] = Query(None, description="Filter by embedding model"),
    db: Session = Depends(get_db),
) -> RepositoryEmbeddingsListResponse:
    """Inspect stored embeddings and their linked code chunk metadata."""
    total, items = get_repository_embeddings_list(
        db=db,
        repository_id=repo_id,
        limit=limit,
        offset=offset,
        model_name=model_name,
    )
    return RepositoryEmbeddingsListResponse(
        total=total,
        repository_id=repo_id,
        embeddings=[EmbeddingItemResponse(**item) for item in items],
    )


# ---------------------------------------------------------------------------
# Phase 6: Semantic Code Search Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/{repo_id}/search",
    response_model=SearchQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Semantic code search within repository",
    description=(
        "Executes a natural-language semantic vector search against code chunks "
        "indexed in PostgreSQL pgvector. Returns the most relevant chunks ranked "
        "by cosine similarity."
    ),
)
def search_repository_endpoint(
    repo_id: int,
    request: SearchQueryRequest,
    db: Session = Depends(get_db),
) -> SearchQueryResponse:
    """Execute semantic code search on repository code chunks."""
    result = search_code_chunks(
        db=db,
        repository_id=repo_id,
        query=request.query,
        top_k=request.top_k,
        threshold=request.threshold,
    )
    return SearchQueryResponse(**result)


@router.get(
    "/{repo_id}/search",
    response_model=SearchQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Semantic code search (GET query)",
    description="Convenience GET endpoint for semantic code search using query parameters.",
)
def search_repository_get_endpoint(
    repo_id: int,
    q: str = Query(..., min_length=1, description="Natural language search query"),
    top_k: int = Query(5, ge=1, le=20, description="Maximum results to return"),
    threshold: Optional[float] = Query(None, ge=0.0, le=1.0, description="Minimum cosine similarity threshold"),
    db: Session = Depends(get_db),
) -> SearchQueryResponse:
    """Execute semantic code search via GET query parameters."""
    result = search_code_chunks(
        db=db,
        repository_id=repo_id,
        query=q,
        top_k=top_k,
        threshold=threshold,
    )
    return SearchQueryResponse(**result)


# ---------------------------------------------------------------------------
# RAG Codebase Q&A Assistant (Phase 7: Configurable LLM-Based RAG Assistant)
# ---------------------------------------------------------------------------

@router.post(
    "/{repo_id}/chat",
    status_code=status.HTTP_200_OK,
    summary="Ask AI Assistant about Repository Codebase",
    description=(
        "Retrieval-Augmented Generation (RAG) code assistant. Retrieves relevant AST code chunks "
        "using pgvector semantic search and generates answers grounded in the codebase. "
        "Supports both Server-Sent Events (SSE) streaming and standard JSON responses."
    ),
)
async def chat_repository_endpoint(
    repo_id: int,
    request: RAGChatRequest,
    db: Session = Depends(get_db),
):
    """
    Chat endpoint for repository intelligence.
    If request.stream is True, returns text/event-stream Server-Sent Events.
    Otherwise returns structured JSON RAGChatResponse.
    """
    history_dicts = (
        [msg.model_dump() for msg in request.conversation_history]
        if request.conversation_history
        else None
    )

    if request.stream:
        return StreamingResponse(
            stream_repository_chat(
                db=db,
                repository_id=repo_id,
                question=request.question,
                top_k=request.top_k,
                threshold=request.threshold,
                provider_name=request.provider,
                conversation_history=history_dicts,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    response_data = await ask_repository(
        db=db,
        repository_id=repo_id,
        question=request.question,
        top_k=request.top_k,
        threshold=request.threshold,
        provider_name=request.provider,
        conversation_history=history_dicts,
    )
    return RAGChatResponse(**response_data)

