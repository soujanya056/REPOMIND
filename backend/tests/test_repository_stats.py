"""
Repository counts, readiness messages and the parse / re-parse workflow.

Runs against a temporary in-memory SQLite database, so it never reads or writes
the development PostgreSQL database. Cloning is replaced by writing local files
and no embedding model or LLM is called.

The four-repository fixture uses the per-language file counts of the real
repositories. How the 15 and 85 chunks are spread across files is synthetic.

Run with:
    cd backend
    pytest tests/test_repository_stats.py -v
"""

import asyncio
import os
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.repositories import router
from app.core.config import settings
from app.db.session import Base, get_db
from app.models.code_chunk import CodeChunk
from app.models.embedding import Embedding  # noqa: F401  (needed by the mappers)
from app.models.file import File
from app.models.repository import Repository
from app.services import code_parser, rag_service, repository_service
from app.services.embedding_service import generate_repository_embeddings
from app.services.repository_stats import (
    COUNT_FIELDS,
    get_repository_counts,
    missing_chunks_reason,
)
from app.services.search_service import search_code_chunks

ACTIVE = settings.EMBEDDING_MODEL_NAME
OTHER = "some-other-model"

# owner, name, status, files per language, chunks
FOUR_REPOSITORIES = [
    ("octocat", "Spoon-Knife", "completed", {"css": 1, "markdown": 1, "html": 1}, 0),
    ("soujanya056", "Ransomware-Simulation", "indexed",
     {"python": 2, "html": 2, "markdown": 1, "shell": 1, "plaintext": 1}, 15),
    ("soujanya056", "macroeconomic-forecasting-ml", "completed", {"markdown": 1, "plaintext": 1}, 0),
    ("soujanya056", "ScholarPath-AI", "indexed",
     {"javascript": 18, "python": 5, "plaintext": 2, "markdown": 1, "json": 1, "css": 1}, 85),
]

# discovered, supported, parsed, indexed, chunks, embeddings, active embeddings
EXPECTED = {
    "Spoon-Knife": (3, 0, 0, 0, 0, 0, 0),
    "Ransomware-Simulation": (7, 2, 2, 2, 15, 15, 15),
    "macroeconomic-forecasting-ml": (2, 0, 0, 0, 0, 0, 0),
    "ScholarPath-AI": (28, 23, 23, 23, 85, 85, 85),
}


def expected_counts(name):
    values = dict(zip(
        ("file_count", "files_supported", "files_parsed", "files_indexed",
         "chunk_count", "embedding_count", "active_embedding_count"),
        EXPECTED[name],
    ))
    assert set(values) == set(COUNT_FIELDS)
    return values


@pytest.fixture()
def db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)

    @event.listens_for(engine, "connect")
    def _enforce_foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine, tables=[Repository.__table__, File.__table__, CodeChunk.__table__])
    # The real table has a pgvector column; only the other columns matter here.
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE embeddings ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " chunk_id INTEGER NOT NULL REFERENCES code_chunks(id) ON DELETE CASCADE,"
            " vector TEXT,"
            " model_name VARCHAR(100) NOT NULL,"
            " created_at DATETIME DEFAULT CURRENT_TIMESTAMP,"
            " UNIQUE (chunk_id, model_name))"
        ))
    session = sessionmaker(bind=engine, autoflush=False)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def add_repository(db, owner="acme", name="widgets", status="completed", languages=None, chunks=0, models=()):
    repo = Repository(
        owner=owner, name=name, status=status, default_branch="main",
        github_url=f"https://github.com/{owner}/{name}",
    )
    db.add(repo)
    db.flush()
    files = []
    for language, count in (languages or {}).items():
        for number in range(count):
            item = File(repository_id=repo.id, file_path=f"{language}/{number}", language=language, file_size=10)
            db.add(item)
            files.append(item)
    db.flush()
    parseable = [f for f in files if f.language.strip().lower() in code_parser.SUPPORTED_LANGUAGES]
    for number in range(chunks):
        chunk = CodeChunk(
            file_id=parseable[number % len(parseable)].id, content=f"chunk {number}", start_line=1, end_line=2,
        )
        db.add(chunk)
        db.flush()
        for model in models:
            add_embedding(db, chunk.id, model)
    db.commit()
    return repo


def add_embedding(db, chunk_id, model=ACTIVE):
    db.execute(
        text("INSERT INTO embeddings (chunk_id, vector, model_name) VALUES (:chunk, '[]', :model)"),
        {"chunk": chunk_id, "model": model},
    )


def seed_four(db):
    return {
        name: add_repository(db, owner, name, status, languages, chunks, (ACTIVE,) if chunks else ())
        for owner, name, status, languages, chunks in FOUR_REPOSITORIES
    }


def counts_of(db, repo):
    return get_repository_counts(db, [repo.id])[repo.id]


@pytest.fixture()
def client(db):
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app)


# ---------------------------------------------------------------------------
# Counts
# ---------------------------------------------------------------------------

class TestRepositoryCounts:
    def test_four_repositories(self, db):
        repos = seed_four(db)
        counts = get_repository_counts(db, [r.id for r in repos.values()])
        for name, repo in repos.items():
            assert counts[repo.id] == expected_counts(name), name

        totals = {field: sum(c[field] for c in counts.values()) for field in COUNT_FIELDS}
        assert totals == {
            "file_count": 40, "files_supported": 25, "files_parsed": 25, "files_indexed": 25,
            "chunk_count": 100, "embedding_count": 100, "active_embedding_count": 100,
        }

    def test_other_model_embeddings_are_not_active(self, db):
        repo = add_repository(db, languages={"python": 2}, chunks=4, models=(OTHER,), status="indexed")
        counts = counts_of(db, repo)
        assert counts["embedding_count"] == 4
        assert counts["active_embedding_count"] == 0
        assert counts["files_parsed"] == 2
        assert counts["files_indexed"] == 0

    def test_two_models_do_not_multiply_other_counts(self, db):
        repo = add_repository(db, languages={"python": 2, "markdown": 1}, chunks=4, models=(ACTIVE, OTHER))
        assert counts_of(db, repo) == {
            "file_count": 3, "files_supported": 2, "files_parsed": 2, "files_indexed": 2,
            "chunk_count": 4, "embedding_count": 8, "active_embedding_count": 4,
        }

    def test_partially_embedded_and_partially_parsed(self, db):
        repo = add_repository(db, languages={"python": 3}, chunks=2)
        first = db.query(CodeChunk).order_by(CodeChunk.id).first()
        add_embedding(db, first.id)
        db.commit()
        counts = counts_of(db, repo)
        assert (counts["files_supported"], counts["files_parsed"], counts["files_indexed"]) == (3, 2, 1)
        assert (counts["chunk_count"], counts["active_embedding_count"]) == (2, 1)

    def test_language_match_ignores_case_and_spaces(self, db):
        repo = add_repository(db, languages={" Python ": 1, "TypeScript": 1, "html": 1})
        assert counts_of(db, repo)["files_supported"] == 2

    def test_repository_without_files_and_empty_request(self, db):
        repo = add_repository(db)
        assert counts_of(db, repo) == dict.fromkeys(COUNT_FIELDS, 0)
        assert get_repository_counts(db, []) == {}


# ---------------------------------------------------------------------------
# API responses
# ---------------------------------------------------------------------------

ORIGINAL_FIELDS = {
    "id", "name", "github_url", "owner", "default_branch", "status", "created_at", "updated_at",
    "file_count", "chunk_count", "embedding_count",
}


class TestRepositoryAPI:
    def test_list_keeps_old_fields_and_adds_counts(self, db, client):
        seed_four(db)
        body = client.get("/api/repositories").json()
        assert len(body) == 4
        for item in body:
            assert ORIGINAL_FIELDS | set(COUNT_FIELDS) == set(item)
            assert {field: item[field] for field in COUNT_FIELDS} == expected_counts(item["name"])
        assert sorted(item["status"] for item in body) == ["completed", "completed", "indexed", "indexed"]

    def test_detail_matches_list(self, db, client):
        repos = seed_four(db)
        listed = {item["id"]: item for item in client.get("/api/repositories").json()}
        for repo in repos.values():
            assert client.get(f"/api/repositories/{repo.id}").json() == listed[repo.id]

    def test_missing_repository_is_404(self, client):
        assert client.get("/api/repositories/999").status_code == 404

    def test_import_response_reports_new_counts_as_unknown(self, db, client, monkeypatch):
        def fake_clone(canonical_url, branch, target_dir):
            _write(target_dir, {"README.md": "# hello\n", "app.py": "print('hi')\n"})
            return "main"

        monkeypatch.setattr(repository_service, "clone_github_repository", fake_clone)
        response = client.post("/api/repositories/import", json={"github_url": "https://github.com/acme/widgets"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert "(2 files discovered)" in body["message"]
        assert body["files_imported"] == 2
        assert body["repository"]["file_count"] == 2
        assert body["repository"]["status"] == "completed"
        for field in ("files_supported", "files_parsed", "files_indexed", "active_embedding_count"):
            assert body["repository"][field] is None
        listed = client.get("/api/repositories").json()[0]
        assert (listed["files_supported"], listed["files_parsed"]) == (1, 0)

    def test_reimport_with_different_url_casing_updates_existing_repo(self, db, client, monkeypatch):
        def fake_clone(canonical_url, branch, target_dir):
            _write(target_dir, {"app.py": "print('hi')\n"})
            return "main"

        monkeypatch.setattr(repository_service, "clone_github_repository", fake_clone)
        r1 = client.post("/api/repositories/import", json={"github_url": "https://github.com/Acme/Widgets"})
        r2 = client.post("/api/repositories/import", json={"github_url": "https://github.com/acme/widgets"})
        assert r1.status_code == 200 and r2.status_code == 200
        assert r1.json()["repository"]["id"] == r2.json()["repository"]["id"]
        assert db.query(Repository).count() == 1


# ---------------------------------------------------------------------------
# Messages for repositories that cannot be searched yet
# ---------------------------------------------------------------------------

class TestSetupMessages:
    def test_reasons(self):
        base = dict.fromkeys(COUNT_FIELDS, 0)
        assert "No files were discovered" in missing_chunks_reason(base)
        assert "None of its 3 discovered files" in missing_chunks_reason({**base, "file_count": 3})
        assert "Its only discovered file" in missing_chunks_reason({**base, "file_count": 1})
        assert "Parse the repository" in missing_chunks_reason({**base, "file_count": 3, "files_supported": 1})
        assert missing_chunks_reason({**base, "file_count": 3, "files_supported": 1, "chunk_count": 2}) is None

    @pytest.mark.parametrize("languages, chunks, expected", [
        ({}, 0, "No files were discovered"),
        ({"css": 1}, 0, "there is nothing to parse, embed or search"),
        ({"python": 1}, 0, "Parse the repository"),
        ({"python": 1}, 2, "/embed"),
    ])
    def test_search_message(self, db, languages, chunks, expected):
        repo = add_repository(db, languages=languages, chunks=chunks)
        result = search_code_chunks(db, repo.id, "anything")
        assert result["results"] == []
        assert "no vector embeddings" in result["message"]
        assert expected in result["message"]

    def test_embed_unsupported_repository(self, db):
        repo = add_repository(db, languages={"css": 1, "markdown": 1})
        with pytest.raises(HTTPException) as error:
            generate_repository_embeddings(db, repo.id)
        assert error.value.status_code == 400
        assert "no code chunks" in error.value.detail
        assert "nothing to parse" in error.value.detail

    def test_embed_repository_without_files(self, db):
        repo = add_repository(db)
        with pytest.raises(HTTPException) as error:
            generate_repository_embeddings(db, repo.id)
        assert "no code chunks" in error.value.detail
        assert "No files were discovered" in error.value.detail

    def test_embed_unparsed_repository_asks_for_parsing(self, db):
        repo = add_repository(db, languages={"python": 1})
        with pytest.raises(HTTPException) as error:
            generate_repository_embeddings(db, repo.id)
        assert "run AST code parsing first" in error.value.detail

    @pytest.mark.parametrize("languages, chunks, expected", [
        ({}, 0, "No files were discovered"),
        ({"css": 1}, 0, "there is nothing to parse, embed or search"),
        ({"python": 1}, 0, "Parse the repository"),
        ({"python": 1}, 1, "Please run Code Embedding first"),
    ])
    def test_ask_ai_answer(self, db, languages, chunks, expected):
        repo = add_repository(db, languages=languages, chunks=chunks)
        provider = MagicMock(provider_name="fake", model_name="fake-model")
        with patch.object(rag_service, "get_llm_provider", return_value=provider):
            answer = asyncio.run(rag_service.ask_repository(db, repo.id, "How does it work?"))["answer"]

            async def collect():
                return [line async for line in rag_service.stream_repository_chat(db, repo.id, "How does it work?")]

            stream = "".join(asyncio.run(collect()))
        assert "no vector embeddings" in answer and expected in answer
        assert expected in stream
        provider.generate.assert_not_called()
        provider.generate_stream.assert_not_called()


# ---------------------------------------------------------------------------
# Parsing workflow (real Tree-sitter parser, cloning replaced)
# ---------------------------------------------------------------------------

def _write(directory, files):
    for path, content in files.items():
        full = os.path.join(directory, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as handle:
            handle.write(content)


def import_files(db, files, status="completed"):
    repo = Repository(
        owner="acme", name="widgets", status=status, default_branch="main",
        github_url="https://github.com/acme/widgets",
    )
    db.add(repo)
    db.flush()
    for path in files:
        language = repository_service.EXTENSION_LANGUAGE_MAP.get(os.path.splitext(path)[1], "plaintext")
        db.add(File(repository_id=repo.id, file_path=path, language=language, file_size=len(files[path])))
    db.commit()
    return repo


def clone_of(monkeypatch, files):
    def fake_clone(canonical_url, branch, target_dir):
        _write(target_dir, files)
        return "main"

    monkeypatch.setattr(code_parser, "clone_github_repository", fake_clone)


def embed_all(db, repo):
    """What a successful embedding run leaves behind, without loading a model."""
    for chunk in db.query(CodeChunk).all():
        add_embedding(db, chunk.id)
    repo.status = "indexed"
    db.commit()


PYTHON_FILES = {
    "app/main.py": "def main():\n    return 1\n",
    "app/util.py": "def helper(value):\n    return value\n",
    "README.md": "# docs\n",
}


class TestParsingWorkflow:
    def test_parse_supported_files(self, db, monkeypatch):
        repo = import_files(db, PYTHON_FILES)
        clone_of(monkeypatch, PYTHON_FILES)
        result = code_parser.parse_repository_chunks(db, repo.id)
        assert (result["files_parsed"], result["chunks_created"], result["skipped_files"]) == (2, 2, 1)
        counts = counts_of(db, repo)
        assert (counts["files_supported"], counts["files_parsed"], counts["files_indexed"]) == (2, 2, 0)
        assert db.get(Repository, repo.id).status == "completed"

    def test_parse_without_supported_files_changes_nothing(self, db, monkeypatch):
        files = {"index.html": "<p>hi</p>\n", "styles.css": "p {}\n", "README.md": "# docs\n"}
        repo = import_files(db, files)
        clone_of(monkeypatch, files)
        result = code_parser.parse_repository_chunks(db, repo.id)
        assert (result["files_parsed"], result["chunks_created"], result["skipped_files"]) == (0, 0, 3)
        assert result["supported_languages"] == []
        assert db.get(Repository, repo.id).status == "completed"
        assert missing_chunks_reason(counts_of(db, repo)) is not None

    def test_reparse_removes_embeddings_and_indexed_status(self, db, monkeypatch):
        repo = import_files(db, PYTHON_FILES)
        clone_of(monkeypatch, PYTHON_FILES)
        code_parser.parse_repository_chunks(db, repo.id)
        embed_all(db, repo)
        assert counts_of(db, repo)["files_indexed"] == 2

        code_parser.parse_repository_chunks(db, repo.id)

        counts = counts_of(db, repo)
        assert counts["chunk_count"] == 2
        assert (counts["embedding_count"], counts["active_embedding_count"], counts["files_indexed"]) == (0, 0, 0)
        assert db.get(Repository, repo.id).status == "completed"

    def test_reparse_that_replaces_nothing_stays_indexed(self, db, monkeypatch):
        repo = import_files(db, PYTHON_FILES)
        clone_of(monkeypatch, PYTHON_FILES)
        code_parser.parse_repository_chunks(db, repo.id)
        embed_all(db, repo)

        clone_of(monkeypatch, {"other.txt": "the recorded files are gone\n"})
        result = code_parser.parse_repository_chunks(db, repo.id)

        assert result["chunks_created"] == 0
        assert counts_of(db, repo)["active_embedding_count"] == 2
        assert db.get(Repository, repo.id).status == "indexed"

    def test_failed_clone_changes_nothing(self, db, monkeypatch):
        repo = import_files(db, PYTHON_FILES)
        clone_of(monkeypatch, PYTHON_FILES)
        code_parser.parse_repository_chunks(db, repo.id)
        embed_all(db, repo)

        def broken(canonical_url, branch, target_dir):
            raise HTTPException(status_code=400, detail="Unable to clone repository")

        monkeypatch.setattr(code_parser, "clone_github_repository", broken)
        with pytest.raises(HTTPException):
            code_parser.parse_repository_chunks(db, repo.id)
        assert counts_of(db, repo)["active_embedding_count"] == 2
        assert db.get(Repository, repo.id).status == "indexed"

    def test_per_file_parse_exception_skips_bad_file_only(self, db, monkeypatch):
        files = {
            "app/bad.py": "def bad():\n    return 0\n",
            "app/good.py": "def good():\n    return 1\n",
        }
        repo = import_files(db, files)
        clone_of(monkeypatch, files)
        real_parse = code_parser.parse_code_content

        def flaky_parse(content, lang, file_path=""):
            if file_path == "app/bad.py":
                raise RuntimeError("unexpected parser crash")
            return real_parse(content, lang, file_path)

        monkeypatch.setattr(code_parser, "parse_code_content", flaky_parse)
        result = code_parser.parse_repository_chunks(db, repo.id)
        assert result["files_parsed"] == 1
        assert result["skipped_files"] == 1
        assert result["chunks_created"] == 1

    def test_parse_does_not_retry_permanent_404_clone_error(self, db, monkeypatch):
        repo = import_files(db, PYTHON_FILES)
        calls = {"n": 0}

        def missing_repo(canonical_url, branch, target_dir):
            calls["n"] += 1
            raise HTTPException(status_code=404, detail="Repository not found")

        monkeypatch.setattr(code_parser, "clone_github_repository", missing_repo)
        with pytest.raises(HTTPException) as exc:
            code_parser.parse_repository_chunks(db, repo.id)
        assert exc.value.status_code == 404
        assert calls["n"] == 1

    def test_clone_timeout_and_url_length_guards(self, monkeypatch, tmp_path):
        import subprocess

        with pytest.raises(HTTPException) as exc:
            repository_service.validate_github_url("https://github.com/" + ("a" * 260) + "/repo")
        assert exc.value.status_code == 400

        def timed_out(*args, **kwargs):
            raise subprocess.TimeoutExpired(cmd="git", timeout=90)

        monkeypatch.setattr(repository_service.subprocess, "run", timed_out)
        with pytest.raises(HTTPException) as exc:
            repository_service.clone_github_repository("https://github.com/acme/widgets", "main", str(tmp_path))
        assert exc.value.status_code == 504

    def test_scan_source_files_skips_overlong_paths_and_caps_count(self, monkeypatch, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
        (tmp_path / "b.py").write_text("y = 2\n", encoding="utf-8")
        (tmp_path / "c.py").write_text("z = 3\n", encoding="utf-8")
        monkeypatch.setattr(repository_service, "MAX_FILES_PER_REPO", 2)
        scanned = repository_service.scan_source_files(str(tmp_path))
        assert len(scanned) == 2

        monkeypatch.setattr(repository_service, "MAX_FILES_PER_REPO", 5000)
        long_dir = tmp_path / ("d" * 200) / ("e" * 200) / ("f" * 200) / ("g" * 200) / ("h" * 250)
        try:
            long_dir.mkdir(parents=True)
            (long_dir / "too_long.py").write_text("x = 1\n", encoding="utf-8")
            scanned = repository_service.scan_source_files(str(tmp_path))
            assert all(len(item["file_path"]) <= 1024 for item in scanned)
        except OSError:
            pass  # Windows MAX_PATH may disallow creating >1024-char path without long-path support
