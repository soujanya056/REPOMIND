"""
RepoMind Code Parsing Service (Phase 4: Tree-sitter AST Parsing)

Parses source code files using Tree-sitter to extract functions, classes,
methods, and other top-level symbols. Saves results as CodeChunk records.

Supported languages: Python, JavaScript, TypeScript (including TSX).
All other languages are skipped gracefully.
"""

import os
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.models.code_chunk import CodeChunk
from app.models.file import File
from app.models.repository import Repository
from app.services.repository_service import (
    clone_github_repository,
    remove_readonly,
    resolve_inside_repo,
)

# ---------------------------------------------------------------------------
# Tree-sitter parser initialization (module-level, initialized once)
# ---------------------------------------------------------------------------
# We import lazily inside _get_parser() so the service can still be imported
# even if tree-sitter packages are not installed (they will be during startup).

_py_parser = None
_js_parser = None
_ts_parser = None
_tsx_parser = None
_parsers_initialized = False


def _init_parsers() -> None:
    """Initialize all tree-sitter parsers exactly once."""
    global _py_parser, _js_parser, _ts_parser, _tsx_parser, _parsers_initialized
    if _parsers_initialized:
        return
    try:
        import tree_sitter
        import tree_sitter_javascript
        import tree_sitter_python
        import tree_sitter_typescript

        _py_parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_python.language()))
        _js_parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language()))
        _ts_parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_typescript.language_typescript()))
        _tsx_parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_typescript.language_tsx()))
        _parsers_initialized = True
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize Tree-sitter parsers: {exc}. "
            "Ensure tree-sitter, tree-sitter-python, tree-sitter-javascript, "
            "and tree-sitter-typescript are installed."
        ) from exc


# Languages this service can parse
SUPPORTED_LANGUAGES = {"python", "javascript", "typescript"}


def is_language_supported(language: Optional[str]) -> bool:
    """Check if a programming language is supported for AST parsing."""
    return (language or "").lower().strip() in SUPPORTED_LANGUAGES


def _get_parser(language: str, file_path: str = ""):
    """Return the appropriate tree-sitter Parser for a given language/file."""
    _init_parsers()
    lang = (language or "").lower().strip()
    if lang == "python":
        return _py_parser
    if lang == "javascript":
        # .jsx files use the TSX parser (which also handles JSX syntax in JS context)
        if file_path.endswith(".jsx"):
            return _tsx_parser
        return _js_parser
    if lang == "typescript":
        # .tsx files use the TSX (TypeScript + JSX) parser
        if file_path.endswith(".tsx"):
            return _tsx_parser
        return _ts_parser
    return None


# ---------------------------------------------------------------------------
# AST Node helpers
# ---------------------------------------------------------------------------

def _node_text(node, code_bytes: bytes) -> str:
    """Extract the UTF-8 text slice for a node from the raw bytes buffer."""
    return code_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _line_span(node) -> Tuple[int, int]:
    """Return 1-based (start_line, end_line) for a tree-sitter node."""
    return node.start_point.row + 1, node.end_point.row + 1


def _get_name(node, code_bytes: bytes) -> Optional[str]:
    """Extract the identifier name from a named node's 'name' field."""
    name_node = node.child_by_field_name("name")
    if name_node:
        return _node_text(name_node, code_bytes)
    return None


def _add_chunk(
    chunks: List[Dict[str, Any]],
    symbol_name: Optional[str],
    span_node,  # determines start_line / end_line
    code_bytes: bytes,
    byte_start: Optional[int] = None,
    byte_end: Optional[int] = None,
) -> None:
    """
    Append a chunk dict. The content slice is [byte_start, byte_end].
    If not provided, falls back to span_node's byte range.
    """
    b_start = byte_start if byte_start is not None else span_node.start_byte
    b_end = byte_end if byte_end is not None else span_node.end_byte
    content = code_bytes[b_start:b_end].decode("utf-8", errors="replace")
    if not content.strip():
        return
    start_line, end_line = _line_span(span_node)
    chunks.append(
        {
            "symbol_name": symbol_name[:255] if symbol_name else None,
            "start_line": start_line,
            "end_line": max(start_line, end_line),
            "content": content,
        }
    )


# ---------------------------------------------------------------------------
# Language-specific symbol extraction
# ---------------------------------------------------------------------------

def _extract_python(root, code_bytes: bytes) -> List[Dict[str, Any]]:
    """
    Extract top-level functions, decorated definitions, and classes
    (with their inner methods) from a Python syntax tree.
    """
    chunks: List[Dict[str, Any]] = []

    def handle_method(parent_name: str, m_node) -> None:
        """Add a method chunk from a class body node."""
        if m_node.type == "function_definition":
            m_name = _get_name(m_node, code_bytes) or "anonymous_method"
            _add_chunk(chunks, f"{parent_name}.{m_name}", m_node, code_bytes)
        elif m_node.type == "decorated_definition":
            inner = m_node.child_by_field_name("definition")
            if inner:
                m_name = _get_name(inner, code_bytes) or "anonymous_method"
                # Span covers entire decorated block; content starts at decorator
                _add_chunk(chunks, f"{parent_name}.{m_name}", m_node, code_bytes)

    def handle_class(cls_node, outer_span=None) -> None:
        """Add a class chunk and recurse into its body for methods."""
        span = outer_span or cls_node
        cls_name = _get_name(cls_node, code_bytes) or "AnonymousClass"
        _add_chunk(chunks, cls_name, span, code_bytes)
        body = cls_node.child_by_field_name("body")
        if body:
            for m in body.children:
                handle_method(cls_name, m)

    for child in root.children:
        if child.type == "function_definition":
            sname = _get_name(child, code_bytes) or "anonymous_function"
            _add_chunk(chunks, sname, child, code_bytes)

        elif child.type == "decorated_definition":
            inner = child.child_by_field_name("definition")
            if inner:
                if inner.type == "class_definition":
                    handle_class(inner, outer_span=child)
                else:
                    sname = _get_name(inner, code_bytes) or "decorated_definition"
                    _add_chunk(chunks, sname, child, code_bytes)

        elif child.type == "class_definition":
            handle_class(child)

    return chunks


def _extract_js_ts(root, code_bytes: bytes, language: str) -> List[Dict[str, Any]]:
    """
    Extract functions, classes (with methods), arrow-function variables,
    interfaces, type aliases, and enums from a JavaScript or TypeScript tree.
    """
    chunks: List[Dict[str, Any]] = []

    def handle_class_body(cls_name: str, cls_node) -> None:
        """Add method chunks from a class body."""
        body = cls_node.child_by_field_name("body")
        if not body:
            return
        for m in body.children:
            if m.type == "method_definition":
                m_name = _get_name(m, code_bytes) or "anonymous_method"
                _add_chunk(chunks, f"{cls_name}.{m_name}", m, code_bytes)

    def process_node(node, outer_span=None) -> None:
        """
        Dispatch a declaration node to the correct handler.
        outer_span is the export_statement wrapper (if present), used so
        the chunk's line span includes the `export` keyword.
        """
        span = outer_span or node

        if node.type in ("function_declaration", "generator_function_declaration"):
            sname = _get_name(node, code_bytes) or "anonymous_function"
            _add_chunk(chunks, sname, span, code_bytes)

        elif node.type == "class_declaration":
            cls_name = _get_name(node, code_bytes) or "AnonymousClass"
            _add_chunk(chunks, cls_name, span, code_bytes)
            handle_class_body(cls_name, node)

        elif node.type in ("lexical_declaration", "variable_declaration"):
            # Capture arrow functions and function expressions assigned to variables
            for decl in node.children:
                if decl.type == "variable_declarator":
                    val = decl.child_by_field_name("value")
                    if val and val.type in ("arrow_function", "function_expression"):
                        vname_node = decl.child_by_field_name("name")
                        vname = (
                            _node_text(vname_node, code_bytes) if vname_node else "anonymous_function"
                        )
                        _add_chunk(chunks, vname, span, code_bytes)

        elif node.type == "interface_declaration":
            iname = _get_name(node, code_bytes) or "AnonymousInterface"
            _add_chunk(chunks, iname, span, code_bytes)

        elif node.type == "type_alias_declaration":
            tname = _get_name(node, code_bytes) or "AnonymousType"
            _add_chunk(chunks, tname, span, code_bytes)

        elif node.type == "enum_declaration":
            ename = _get_name(node, code_bytes) or "AnonymousEnum"
            _add_chunk(chunks, ename, span, code_bytes)

    for child in root.children:
        if child.type == "export_statement":
            # Try the declaration field first; fall back to children scan
            decl = child.child_by_field_name("declaration")
            if decl:
                process_node(decl, outer_span=child)
            else:
                for sub in child.children:
                    if sub.type in (
                        "function_declaration",
                        "generator_function_declaration",
                        "class_declaration",
                        "lexical_declaration",
                        "variable_declaration",
                        "interface_declaration",
                        "type_alias_declaration",
                        "enum_declaration",
                    ):
                        process_node(sub, outer_span=child)
        else:
            process_node(child)

    return chunks


# ---------------------------------------------------------------------------
# Public API: parse_code_content
# ---------------------------------------------------------------------------

def parse_code_content(
    content: str,
    language: str,
    file_path: str = "",
) -> List[Dict[str, Any]]:
    """
    Parse a source code string and return a list of chunk dicts.

    Each chunk dict contains:
        - symbol_name  : str | None  — function/class/interface name
        - start_line   : int         — 1-based inclusive start line
        - end_line     : int         — 1-based inclusive end line
        - content      : str         — exact source text for this chunk

    Returns [] for unsupported languages.
    Returns a single module-level chunk as fallback when a supported-language
    file has no extractable top-level symbols (e.g. plain script files).
    """
    lang = (language or "").lower().strip()
    if lang not in SUPPORTED_LANGUAGES:
        return []

    code_bytes = content.encode("utf-8")
    if not code_bytes.strip():
        return []

    parser = _get_parser(lang, file_path)
    if parser is None:
        return []

    try:
        tree = parser.parse(code_bytes)
    except Exception:
        # Parsing itself failed — treat the whole file as one chunk
        lines = content.splitlines()
        return [
            {
                "symbol_name": None,
                "start_line": 1,
                "end_line": max(1, len(lines)),
                "content": content.strip(),
            }
        ]

    root = tree.root_node

    if lang == "python":
        chunks = _extract_python(root, code_bytes)
    else:  # javascript / typescript
        chunks = _extract_js_ts(root, code_bytes, lang)

    # Fallback: supported language but no top-level symbols extracted
    # (e.g. a pure script file or a file that only has imports/constants).
    if not chunks and content.strip():
        lines = content.splitlines()
        chunks = [
            {
                "symbol_name": None,
                "start_line": 1,
                "end_line": max(1, len(lines)),
                "content": content.strip(),
            }
        ]

    return chunks


# ---------------------------------------------------------------------------
# Public API: parse_repository_chunks
# ---------------------------------------------------------------------------

def parse_repository_chunks(db: Session, repository_id: int) -> Dict[str, Any]:
    """
    Parse all source files for a repository and persist CodeChunk records.

    Strategy:
    1. Load the Repository and its File records from the database.
    2. Shallow-clone the repository to a temp directory (re-clone; we don't
       store source files on disk permanently after ingestion).
    3. For each File:
       - Skip unsupported languages → count as skipped_files.
       - Read the file from the clone.
       - Call parse_code_content() to extract chunks.
       - Collect CodeChunk objects.
    4. Delete ALL existing CodeChunk records for the repository's files
       (safe deduplication — prevents duplicates on re-parse).
    5. Bulk-insert fresh CodeChunk records and commit.
    6. Return a summary dict.

    Returns:
        {
            "repository_id": int,
            "repository_name": str,
            "files_parsed": int,
            "chunks_created": int,
            "supported_languages": list[str],
            "skipped_files": int,
        }
    """
    # ---- Fetch repository ---------------------------------------------------
    repo = db.query(Repository).filter(Repository.id == repository_id).first()
    if not repo:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository with ID {repository_id} not found.",
        )

    files: List[File] = (
        db.query(File).filter(File.repository_id == repository_id).all()
    )
    if not files:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository #{repository_id} has no discovered files. Import it first.",
        )

    # ---- Clone to a temp directory ------------------------------------------
    temp_dir = tempfile.mkdtemp(prefix="repomind_parse_")
    try:
        try:
            clone_github_repository(
                canonical_url=repo.github_url,
                branch=repo.default_branch,
                target_dir=temp_dir,
            )
        except HTTPException as exc:
            if exc.status_code != status.HTTP_400_BAD_REQUEST:
                raise
            # If branch no longer matches remote, attempt without branch flag
            shutil.rmtree(temp_dir, onerror=remove_readonly)
            temp_dir = tempfile.mkdtemp(prefix="repomind_parse_")
            clone_github_repository(
                canonical_url=repo.github_url,
                branch="",
                target_dir=temp_dir,
            )

        # ---- Parse each file -------------------------------------------------
        all_new_chunks: List[CodeChunk] = []
        file_ids_processed: List[int] = []
        supported_languages_seen: set = set()
        skipped_files = 0
        files_parsed = 0

        for file_record in files:
            lang = (file_record.language or "").lower().strip()

            if lang not in SUPPORTED_LANGUAGES:
                skipped_files += 1
                continue

            abs_path = os.path.join(temp_dir, file_record.file_path.replace("/", os.sep))
            # Security: resolve symlinks and refuse anything outside the cloned repository.
            safe_path = None if os.path.islink(abs_path) else resolve_inside_repo(temp_dir, abs_path)
            if safe_path is None or not os.path.isfile(safe_path):
                # Missing from this clone (branch mismatch etc.), a symlink, or escaping the repo
                skipped_files += 1
                continue

            try:
                with open(safe_path, "r", encoding="utf-8", errors="replace") as fh:
                    content = fh.read()
            except Exception:
                skipped_files += 1
                continue

            try:
                extracted = parse_code_content(content, lang, file_record.file_path)
            except Exception:
                skipped_files += 1
                continue
            if not extracted:
                skipped_files += 1
                continue

            files_parsed += 1
            file_ids_processed.append(file_record.id)
            supported_languages_seen.add(lang)

            for chunk_data in extracted:
                all_new_chunks.append(
                    CodeChunk(
                        file_id=file_record.id,
                        content=chunk_data["content"],
                        start_line=chunk_data["start_line"],
                        end_line=chunk_data["end_line"],
                        symbol_name=chunk_data.get("symbol_name"),
                    )
                )

        try:
            # ---- Safe deduplication: delete existing chunks for processed files --
            if file_ids_processed:
                (
                    db.query(CodeChunk)
                    .filter(CodeChunk.file_id.in_(file_ids_processed))
                    .delete(synchronize_session=False)
                )
                db.flush()

            # ---- Persist new chunks ----------------------------------------------
            if all_new_chunks:
                db.bulk_save_objects(all_new_chunks)

            # Replaced chunks lose their embeddings (database cascade), so a status
            # of "indexed" from an earlier embedding run no longer holds.
            if file_ids_processed:
                repo.status = "completed"

            db.commit()
        except Exception:
            db.rollback()
            raise

    finally:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, onerror=remove_readonly)

    return {
        "repository_id": repo.id,
        "repository_name": f"{repo.owner}/{repo.name}",
        "files_parsed": files_parsed,
        "chunks_created": len(all_new_chunks),
        "supported_languages": sorted(supported_languages_seen),
        "skipped_files": skipped_files,
    }
