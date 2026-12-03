"""
Per-repository indexing counts, derived from the stored rows.

Every consumer (repository API responses and setup messages) uses these
definitions, so readiness never depends on the stored repository status:

    file_count              discovered files (rows in `files`)
    files_supported         discovered files in a language the parser handles
    files_parsed            files with at least one code chunk
    files_indexed           files with at least one active-model embedding
    chunk_count             code chunks
    embedding_count         embeddings from every model
    active_embedding_count  embeddings from settings.EMBEDDING_MODEL_NAME

Read only: nothing here writes to the database.
"""

from typing import Dict, Iterable, Mapping, Optional

from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.code_parser import SUPPORTED_LANGUAGES

COUNT_FIELDS = (
    "file_count",
    "files_supported",
    "files_parsed",
    "files_indexed",
    "chunk_count",
    "embedding_count",
    "active_embedding_count",
)

# One grouped query for all requested repositories. The joins repeat a file once
# per chunk and embedding, so every count is DISTINCT.
REPOSITORY_COUNTS_SQL = """
SELECT f.repository_id AS repository_id,
       COUNT(DISTINCT f.id) AS file_count,
       COUNT(DISTINCT CASE WHEN LOWER(TRIM(f.language)) IN :languages THEN f.id END) AS files_supported,
       COUNT(DISTINCT c.file_id) AS files_parsed,
       COUNT(DISTINCT CASE WHEN e.model_name = :active_model THEN c.file_id END) AS files_indexed,
       COUNT(DISTINCT c.id) AS chunk_count,
       COUNT(DISTINCT e.id) AS embedding_count,
       COUNT(DISTINCT CASE WHEN e.model_name = :active_model THEN e.id END) AS active_embedding_count
FROM files f
LEFT JOIN code_chunks c ON c.file_id = f.id
LEFT JOIN embeddings e ON e.chunk_id = c.id
WHERE f.repository_id IN :repository_ids
GROUP BY f.repository_id
"""


def get_repository_counts(db: Session, repository_ids: Iterable[int]) -> Dict[int, Dict[str, int]]:
    """Counts for each requested repository. A repository without files gets zeros."""
    ids = list(repository_ids)
    counts = {repository_id: dict.fromkeys(COUNT_FIELDS, 0) for repository_id in ids}
    if not ids:
        return counts

    statement = text(REPOSITORY_COUNTS_SQL).bindparams(
        bindparam("languages", expanding=True),
        bindparam("repository_ids", expanding=True),
    )
    result = db.execute(
        statement,
        {
            "languages": sorted(SUPPORTED_LANGUAGES),
            "active_model": settings.EMBEDDING_MODEL_NAME,
            "repository_ids": ids,
        },
    )
    for row in result.mappings():
        counts[row["repository_id"]] = {field: int(row[field]) for field in COUNT_FIELDS}
    return counts


def has_no_supported_files(counts: Mapping[str, int]) -> bool:
    """Files were discovered, but none can ever produce a code chunk."""
    return counts["file_count"] > 0 and counts["files_supported"] == 0 and counts["chunk_count"] == 0


def unsupported_files_reason(counts: Mapping[str, int]) -> str:
    files = counts["file_count"]
    subject = "Its only discovered file is not" if files == 1 else f"None of its {files} discovered files are"
    return (
        f"{subject} Python, JavaScript or TypeScript, so there is nothing to parse, embed or search. "
        "Other formats, including Jupyter notebooks, are not parsed yet."
    )


def missing_chunks_reason(counts: Mapping[str, int]) -> Optional[str]:
    """Why a repository has no code chunks, or None when it has some."""
    if counts["chunk_count"] > 0:
        return None
    if counts["file_count"] == 0:
        return "No files were discovered at import. Re-import the repository before parsing."
    if has_no_supported_files(counts):
        return unsupported_files_reason(counts)
    return "It has no code chunks yet. Parse the repository, then generate embeddings."
