from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class RepositoryImportRequest(BaseModel):
    github_url: str = Field(
        ...,
        description="Public GitHub repository URL (e.g., https://github.com/octocat/Spoon-Knife)",
        examples=["https://github.com/octocat/Spoon-Knife"],
    )
    branch: str = Field(
        "main",
        description="Target branch to clone and analyze",
        examples=["main", "master"],
    )


class FileSummary(BaseModel):
    id: int
    file_path: str
    language: Optional[str] = None
    file_size: int

    model_config = ConfigDict(from_attributes=True)


class RepositoryResponse(BaseModel):
    id: int
    name: str
    github_url: str
    owner: str
    default_branch: str
    status: str
    created_at: datetime
    updated_at: datetime
    file_count: int = 0
    chunk_count: int = 0
    embedding_count: int = 0
    # Derived from stored rows (see app.services.repository_stats). None means
    # "not computed", as in the import response, which is different from zero.
    files_supported: Optional[int] = None
    files_parsed: Optional[int] = None
    files_indexed: Optional[int] = None
    active_embedding_count: Optional[int] = None

    model_config = ConfigDict(from_attributes=True)


class RepositoryImportResponse(BaseModel):
    success: bool
    message: str
    repository: RepositoryResponse
    files_imported: int
    languages: Dict[str, int]


class RepositoryListResponse(BaseModel):
    total: int
    repositories: List[RepositoryResponse]


class CodeChunkResponse(BaseModel):
    id: int
    file_id: int
    file_path: Optional[str] = None
    language: Optional[str] = None
    symbol_name: Optional[str] = None
    start_line: int
    end_line: int
    content: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ParseRepositoryResponse(BaseModel):
    repository_id: int
    repository_name: str
    files_parsed: int
    chunks_created: int
    supported_languages: List[str]
    skipped_files: int


class RepositoryChunksResponse(BaseModel):
    total: int
    repository_id: int
    chunks: List[CodeChunkResponse]


# ---------------------------------------------------------------------------
# Phase 5: Embedding Generation Schemas
# ---------------------------------------------------------------------------

class EmbedRepositoryRequest(BaseModel):
    model_name: Optional[str] = Field(
        None,
        description="Embedding model name. Defaults to server-configured gemini-embedding-001",
        examples=["gemini-embedding-001"],
    )


class EmbedRepositoryResponse(BaseModel):
    repository_id: int
    repository_name: str
    model_name: str
    dimension: int
    chunks_embedded: int
    total_chunks: int
    status: str


class EmbeddingStatusResponse(BaseModel):
    repository_id: int
    repository_name: str
    total_chunks: int
    embedded_chunks: int
    model_name: str
    dimension: int
    is_fully_embedded: bool


class EmbeddingItemResponse(BaseModel):
    id: int
    chunk_id: int
    file_path: str
    language: Optional[str] = None
    symbol_name: Optional[str] = None
    start_line: int
    end_line: int
    model_name: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class RepositoryEmbeddingsListResponse(BaseModel):
    total: int
    repository_id: int
    embeddings: List[EmbeddingItemResponse]


# ---------------------------------------------------------------------------
# Phase 6: Semantic Code Search Schemas
# ---------------------------------------------------------------------------

class SearchQueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Natural language search query (e.g. 'function responsible for encrypting files')",
        examples=["Find the function that validates an encryption key"],
    )
    top_k: int = Field(
        5,
        ge=1,
        le=20,
        description="Maximum number of relevant code chunks to return (1 to 20)",
        examples=[5],
    )
    threshold: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Optional minimum cosine similarity score threshold (0.0 to 1.0)",
        examples=[0.2],
    )


class SearchResultItem(BaseModel):
    chunk_id: int
    file_path: str
    symbol_name: Optional[str] = None
    language: Optional[str] = None
    start_line: int
    end_line: int
    similarity: float
    content: str

    model_config = ConfigDict(from_attributes=True)


class SearchQueryResponse(BaseModel):
    repository_id: int
    repository_name: str
    query: str
    model_name: str
    threshold: float
    results: List[SearchResultItem]
    total_results: int
    message: Optional[str] = None
