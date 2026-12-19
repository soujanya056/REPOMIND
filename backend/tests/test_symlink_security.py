"""
Symlink / path-traversal protection for repository scanning and parsing.

A malicious repository can contain symbolic links that point at files on the server
(for example a `.env`). These tests prove such links are skipped and never read.

Everything runs in temporary directories with harmless fake files. No real
environment file, credential or database is touched, and nothing is cloned.

Symlinks need privileges on Windows (Developer Mode or an administrator shell);
the tests that need them are skipped if the system refuses to create one.

Run with:
    cd backend
    pytest tests/test_symlink_security.py -v
"""

import builtins
import os
import tempfile

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.session import Base
from app.models.code_chunk import CodeChunk
from app.models.file import File
from app.models.repository import Repository
from app.services import code_parser, repository_service
from app.services.repository_service import resolve_inside_repo, scan_source_files

FAKE_SECRET = "FAKE_API_KEY=not-a-real-secret-0000"
LEAK_FUNCTION = "def leaked_from_outside():\n    return 'outside'\n"
GOOD_SOURCE = "def good_function():\n    return 1\n\n\nclass Good:\n    pass\n"


def make_symlink(target, link, directory=False):
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("this system does not allow creating symbolic links")


@pytest.fixture()
def sandbox(tmp_path):
    """A fake cloned repository plus a sibling 'server' directory it must never read."""
    repo = tmp_path / "clone"
    outside = tmp_path / "server"
    (repo / "src").mkdir(parents=True)
    (repo / "pkg" / "sub").mkdir(parents=True)
    outside.mkdir()
    (repo / "src" / "good.py").write_text(GOOD_SOURCE, encoding="utf-8")
    (repo / "app.js").write_text("function hello() { return 1; }\n", encoding="utf-8")
    (outside / ".env").write_text(FAKE_SECRET + "\n", encoding="utf-8")
    (outside / "secret.py").write_text(LEAK_FUNCTION, encoding="utf-8")
    (outside / "tree").mkdir()
    (outside / "tree" / "deep.py").write_text(LEAK_FUNCTION, encoding="utf-8")
    return repo, outside


def paths(scanned):
    return sorted(item["file_path"] for item in scanned)


# ===========================================================================
# scan_source_files
# ===========================================================================

def test_normal_files_are_still_scanned(sandbox):
    repo, _ = sandbox
    scanned = scan_source_files(str(repo))
    assert paths(scanned) == ["app.js", "src/good.py"]
    by_path = {item["file_path"]: item for item in scanned}
    assert by_path["src/good.py"]["language"] == "python"
    assert by_path["app.js"]["language"] == "javascript"
    assert by_path["src/good.py"]["file_size"] == os.path.getsize(
    repo / "src" / "good.py"
)

def test_file_symlink_to_outside_file_is_skipped(sandbox):
    repo, outside = sandbox
    make_symlink(outside / "secret.py", repo / "src" / "innocent.py")
    assert paths(scan_source_files(str(repo))) == ["app.js", "src/good.py"]


def test_symlink_to_external_env_is_never_read(sandbox, monkeypatch):
    repo, outside = sandbox
    make_symlink(outside / ".env", repo / "config.py")
    make_symlink(outside / ".env", repo / "notes.txt")

    inspected = []
    real_is_text_file = repository_service.is_text_file
    monkeypatch.setattr(
        repository_service, "is_text_file",
        lambda p: inspected.append(os.path.realpath(p)) or real_is_text_file(p),
    )
    opened = []
    real_open = builtins.open
    monkeypatch.setattr(
        builtins, "open",
        lambda f, *a, **k: opened.append(os.path.realpath(f) if isinstance(f, (str, os.PathLike)) else f)
        or real_open(f, *a, **k),
    )

    scanned = scan_source_files(str(repo))

    secret = os.path.realpath(outside / ".env")
    assert secret not in inspected
    assert secret not in opened
    assert paths(scanned) == ["app.js", "src/good.py"]


def test_symlink_to_file_inside_repo_is_skipped_too(sandbox):
    repo, _ = sandbox
    make_symlink(repo / "src" / "good.py", repo / "alias.py")
    assert "alias.py" not in paths(scan_source_files(str(repo)))


def test_directory_symlink_to_outside_is_ignored(sandbox):
    repo, outside = sandbox
    make_symlink(outside / "tree", repo / "linked_dir", directory=True)
    scanned = paths(scan_source_files(str(repo)))
    assert not any(p.startswith("linked_dir") for p in scanned)
    assert scanned == ["app.js", "src/good.py"]


def test_nested_directory_symlink_cannot_escape(sandbox):
    repo, outside = sandbox
    # repo/pkg/sub/up -> the directory above the repository, and -> the server directory
    make_symlink(outside.parent, repo / "pkg" / "sub" / "up", directory=True)
    make_symlink(outside, repo / "pkg" / "sub" / "server", directory=True)
    scanned = paths(scan_source_files(str(repo)))
    assert scanned == ["app.js", "src/good.py"]


def test_broken_symlink_does_not_crash_the_scan(sandbox):
    repo, outside = sandbox
    make_symlink(outside / "does-not-exist.py", repo / "broken.py")
    assert paths(scan_source_files(str(repo))) == ["app.js", "src/good.py"]


# ===========================================================================
# resolve_inside_repo
# ===========================================================================

def test_resolve_inside_repo_accepts_real_files_only(sandbox):
    repo, outside = sandbox
    good = repo / "src" / "good.py"
    assert resolve_inside_repo(str(repo), str(good)) == os.path.realpath(good)
    assert resolve_inside_repo(str(repo), str(outside / "secret.py")) is None
    assert resolve_inside_repo(str(repo), str(repo)) is None
    assert resolve_inside_repo(str(repo), os.path.join(str(repo), "..", "server", "secret.py")) is None


def test_resolve_inside_repo_handles_invalid_paths(sandbox):
    repo, _ = sandbox
    assert resolve_inside_repo(str(repo), "bad\x00path.py") is None
    assert resolve_inside_repo("bad\x00root", str(repo / "src")) is None


def test_resolve_inside_repo_rejects_sibling_with_same_prefix(sandbox):
    repo, _ = sandbox
    sibling = repo.parent / "clone-evil"
    sibling.mkdir()
    (sibling / "x.py").write_text("x = 1\n", encoding="utf-8")
    assert resolve_inside_repo(str(repo), str(sibling / "x.py")) is None


def test_resolve_inside_repo_rejects_symlink_escape(sandbox):
    repo, outside = sandbox
    make_symlink(outside / "secret.py", repo / "link.py")
    make_symlink(outside / "tree", repo / "linkdir", directory=True)
    assert resolve_inside_repo(str(repo), str(repo / "link.py")) is None
    assert resolve_inside_repo(str(repo), str(repo / "linkdir" / "deep.py")) is None


# ===========================================================================
# parse_repository_chunks
# ===========================================================================

@pytest.fixture()
def db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine, tables=[Repository.__table__, File.__table__, CodeChunk.__table__])
    session = sessionmaker(bind=engine, autoflush=False)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def run_parse(db, monkeypatch, tmp_path, build_clone, file_paths):
    """Parse a fake clone built by `build_clone(clone_dir)`; returns (result, chunks, opened paths)."""
    repo = Repository(
        owner="acme", name="widgets", status="completed", default_branch="main",
        github_url="https://github.com/acme/widgets",
    )
    db.add(repo)
    db.flush()
    for path in file_paths:
        language = "javascript" if path.endswith(".js") else "python"
        db.add(File(repository_id=repo.id, file_path=path, language=language, file_size=10))
    db.commit()

    monkeypatch.setattr(code_parser, "clone_github_repository",
                        lambda canonical_url, branch, target_dir: build_clone(target_dir))

    opened = []
    real_open = builtins.open
    monkeypatch.setattr(
        builtins, "open",
        lambda f, *a, **k: opened.append(os.path.realpath(f) if isinstance(f, (str, os.PathLike)) else f)
        or real_open(f, *a, **k),
    )
    result = code_parser.parse_repository_chunks(db, repo.id)
    monkeypatch.setattr(builtins, "open", real_open)
    return result, db.query(CodeChunk).all(), opened


def test_parser_still_parses_normal_files(db, monkeypatch, tmp_path):
    def build(clone):
        os.makedirs(os.path.join(clone, "src"))
        with open(os.path.join(clone, "src", "good.py"), "w", encoding="utf-8") as fh:
            fh.write(GOOD_SOURCE)

    result, chunks, _ = run_parse(db, monkeypatch, tmp_path, build, ["src/good.py"])
    assert result["files_parsed"] == 1
    assert result["skipped_files"] == 0
    assert {c.symbol_name for c in chunks} >= {"good_function", "Good"}


def test_parser_refuses_symlinks_to_outside_files(db, monkeypatch, tmp_path):
    outside = tmp_path / "server"
    outside.mkdir()
    (outside / ".env").write_text(FAKE_SECRET + "\n", encoding="utf-8")
    (outside / "secret.py").write_text(LEAK_FUNCTION, encoding="utf-8")
    (outside / "tree").mkdir()
    (outside / "tree" / "deep.py").write_text(LEAK_FUNCTION, encoding="utf-8")

    def build(clone):
        os.makedirs(os.path.join(clone, "src"))
        with open(os.path.join(clone, "src", "good.py"), "w", encoding="utf-8") as fh:
            fh.write(GOOD_SOURCE)
        make_symlink(outside / "secret.py", os.path.join(clone, "link.py"))
        make_symlink(outside / ".env", os.path.join(clone, "env_link.py"))
        make_symlink(outside / "tree", os.path.join(clone, "linkdir"), directory=True)

    result, chunks, opened = run_parse(
        db, monkeypatch, tmp_path, build,
        ["src/good.py", "link.py", "env_link.py", "linkdir/deep.py"],
    )

    assert result["files_parsed"] == 1
    assert result["skipped_files"] == 3
    assert all("leaked_from_outside" not in c.content for c in chunks)
    assert all("FAKE_API_KEY" not in c.content for c in chunks)
    external = {os.path.realpath(outside / n) for n in (".env", "secret.py")}
    external.add(os.path.realpath(outside / "tree" / "deep.py"))
    assert external.isdisjoint(opened), "an external file was opened"


def test_parser_refuses_path_traversal_in_stored_paths(db, monkeypatch, tmp_path):
    outside = tmp_path / "server"
    outside.mkdir()
    (outside / "secret.py").write_text(LEAK_FUNCTION, encoding="utf-8")

    def build(clone):
        with open(os.path.join(clone, "good.py"), "w", encoding="utf-8") as fh:
            fh.write(GOOD_SOURCE)

    # The clone is a directory directly inside the system temp dir; climb out of it by name.
    escape = os.path.relpath(outside / "secret.py", start=tempfile.gettempdir()).replace(os.sep, "/")
    result, chunks, opened = run_parse(db, monkeypatch, tmp_path, build, ["good.py", "../" + escape, "../../etc/hostname.py"])

    assert result["files_parsed"] == 1
    assert all("leaked_from_outside" not in c.content for c in chunks)
    assert os.path.realpath(outside / "secret.py") not in opened
