import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections import Counter
from typing import Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models.file import File
from app.models.repository import Repository

# Regex for parsing GitHub repository URLs
GITHUB_REPO_REGEX = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/([a-zA-Z0-9_.-]+)/([a-zA-Z0-9_.-]+?)(?:\.git)?/?$"
)

# Directories to strictly exclude from indexing
IGNORED_DIRECTORIES = {
    ".git",
    ".github",
    ".next",
    ".turbo",
    "node_modules",
    "venv",
    ".venv",
    "env",
    "ENV",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "out",
    "coverage",
    ".vscode",
    ".idea",
    ".svn",
    ".hg",
}

# Specific files to ignore
IGNORED_FILES = {
    ".ds_store",
    "thumbs.db",
    "desktop.ini",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "cargo.lock",
    "composer.lock",
}

# Binary / media file extensions to ignore
IGNORED_EXTENSIONS = {
    ".pyc", ".pyo", ".pyd", ".exe", ".dll", ".so", ".dylib", ".bin", ".class", ".o", ".a",
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".webp", ".bmp", ".tiff",
    ".mp3", ".mp4", ".wav", ".avi", ".mov", ".mkv",
    ".zip", ".tar", ".gz", ".7z", ".rar", ".bz2", ".xz",
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
}

# Language extension mapping
EXTENSION_LANGUAGE_MAP: Dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "typescript",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
    ".sass": "sass",
    ".less": "less",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    ".md": "markdown",
    ".markdown": "markdown",
    ".rst": "restructuredtext",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".scala": "scala",
    ".sql": "sql",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".ps1": "powershell",
    ".r": "r",
    ".lua": "lua",
    ".dart": "dart",
    ".zig": "zig",
}

# Maximum single file size allowed for indexing (1 MB) and per-repo file cap
MAX_FILE_SIZE_BYTES = 1024 * 1024
MAX_FILES_PER_REPO = 5000


def remove_readonly(func, path, exc_info):
    """Windows-safe error handler for shutil.rmtree to remove read-only git files."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def validate_github_url(url: str) -> Tuple[str, str, str]:
    """
    Validates that a URL belongs to GitHub and conforms to the repository format.
    Returns:
        tuple (canonical_url, owner, name)
    Raises:
        HTTPException 400 if invalid.
    """
    cleaned = url.strip()
    match = GITHUB_REPO_REGEX.match(cleaned)
    if not match:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid GitHub URL: '{url}'. Expected format: "
                "https://github.com/owner/repository"
            ),
        )

    owner = match.group(1)
    name = match.group(2)
    if len(owner) > 255 or len(name) > 255:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Repository owner and name must not exceed 255 characters.",
        )
    canonical_url = f"https://github.com/{owner}/{name}"
    return canonical_url, owner, name


def is_text_file(filepath: str) -> bool:
    """Verifies that a file contains readable text and is not a binary format."""
    try:
        with open(filepath, "rb") as f:
            chunk = f.read(1024)
            # Null bytes strongly indicate a binary file
            if b"\x00" in chunk:
                return False
        return True
    except Exception:
        return False


def clone_github_repository(canonical_url: str, branch: str, target_dir: str) -> str:
    """
    Performs a shallow git clone into a target directory.
    Attempts the requested branch first; if not found, falls back to the
    repository's default branch.
    Returns:
        The actual branch cloned.
    """
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    clean_branch = (branch or "").strip()

    # Try cloning with the specified branch (or repository default if branch is blank)
    clone_cmd = ["git", "clone", "--depth", "1", "--single-branch"]
    if clean_branch:
        clone_cmd.extend(["--branch", clean_branch])
    clone_cmd.extend([f"{canonical_url}.git", target_dir])

    try:
        process = subprocess.run(
            clone_cmd,
            capture_output=True,
            text=True,
            timeout=90,
            env=env,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Git clone operation timed out after 90 seconds. Repository may be too large or network is slow.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to execute git clone: {str(exc)}",
        )

    # Check for branch failure and attempt fallback to repository default branch
    if process.returncode != 0:
        stderr = process.stderr.lower()
        if clean_branch and "remote branch" in stderr and "not found" in stderr:
            fallback_cmd = [
                "git",
                "clone",
                "--depth",
                "1",
                "--single-branch",
                f"{canonical_url}.git",
                target_dir,
            ]
            try:
                fb_proc = subprocess.run(
                    fallback_cmd,
                    capture_output=True,
                    text=True,
                    timeout=90,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="Git clone operation timed out after 90 seconds. Repository may be too large or network is slow.",
                )
            if fb_proc.returncode != 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Branch '{clean_branch}' does not exist in repository '{canonical_url}'.",
                )
        elif (
            "authentication failed" in stderr
            or "repository not found" in stderr
            or "fatal: could not read" in stderr
            or "does not exist" in stderr
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Repository '{canonical_url}' was not found or is private. Please ensure it is a public repository.",
            )
        else:
            clean_err = process.stderr.strip().splitlines()[-1] if process.stderr.strip() else "Git clone failed"
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unable to clone repository: {clean_err}",
            )

    # Detect the actual checked-out branch name
    detected = ""
    try:
        branch_check = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=target_dir,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if branch_check.returncode == 0:
            detected = branch_check.stdout.strip()
    except subprocess.SubprocessError:
        detected = ""
    if detected and detected != "HEAD":
        return detected
    return clean_branch or "main"


def resolve_inside_repo(repo_dir: str, path: str) -> Optional[str]:
    """
    Return the fully resolved absolute path of `path` if it stays inside `repo_dir`, else None.

    Symlinks (and Windows junctions) are resolved first, so a link that points outside the
    cloned repository is rejected. Invalid paths and OS errors also return None.
    """
    try:
        root = os.path.realpath(repo_dir)
        resolved = os.path.realpath(path)
        if os.path.commonpath([root, resolved]) != root or resolved == root:
            return None
        return resolved
    except (OSError, ValueError):
        return None


def scan_source_files(repo_dir: str) -> List[Dict]:
    """
    Recursively scans the cloned directory and filters out non-source files,
    dependencies, build artifacts, and binaries.
    """
    scanned_files = []

    for root, dirs, files in os.walk(repo_dir):
        # Exclude unwanted directories in-place
        # Symlinked directories are never followed or scanned.
        dirs[:] = [
            d for d in dirs
            if d.lower() not in IGNORED_DIRECTORIES and not d.startswith(".")
            and not os.path.islink(os.path.join(root, d))
        ]

        for file_name in files:
            lower_name = file_name.lower()

            # Skip ignored filenames and hidden files
            if lower_name in IGNORED_FILES or (lower_name.startswith(".") and not lower_name.startswith(".env.example")):
                continue

            _, ext = os.path.splitext(lower_name)

            # Skip explicitly ignored extensions
            if ext in IGNORED_EXTENSIONS:
                continue

            full_path = os.path.join(root, file_name)

            # Security: never read symlinks, and never read anything that resolves outside the repo
            # (a malicious repository could link to server files such as .env).
            if os.path.islink(full_path) or resolve_inside_repo(repo_dir, full_path) is None:
                continue

            try:
                file_size = os.path.getsize(full_path)
            except OSError:
                continue

            # Skip files larger than 1 MB
            if file_size > MAX_FILE_SIZE_BYTES or file_size == 0:
                continue

            # Verify text content
            if not is_text_file(full_path):
                continue

            language = EXTENSION_LANGUAGE_MAP.get(ext)
            if not language:
                # Handle common extensionless or specific config files
                if lower_name in ("dockerfile", "containerfile"):
                    language = "dockerfile"
                elif lower_name in ("makefile", "gnumakefile"):
                    language = "makefile"
                else:
                    language = "plaintext"

            rel_path = os.path.relpath(full_path, repo_dir).replace("\\", "/")
            if len(rel_path) > 1024:
                continue

            scanned_files.append(
                {
                    "file_path": rel_path,
                    "language": language,
                    "file_size": file_size,
                }
            )
            if len(scanned_files) >= MAX_FILES_PER_REPO:
                dirs[:] = []
                break

    return scanned_files


def import_repository(
    db: Session, github_url: str, branch: str = "main"
) -> Dict:
    """
    Main ingestion service orchestrator:
    1. Validates GitHub URL.
    2. Clones the repository into a temporary directory.
    3. Scans source files and metadata.
    4. Upserts Repository and File records in PostgreSQL.
    5. Safely cleans up temporary storage.
    """
    canonical_url, owner, name = validate_github_url(github_url)

    temp_dir = tempfile.mkdtemp(prefix="repomind_ingest_")

    try:
        actual_branch = clone_github_repository(
            canonical_url=canonical_url,
            branch=(branch or "main").strip() or "main",
            target_dir=temp_dir,
        )

        scanned_files = scan_source_files(temp_dir)

        # Check for existing repository record case-insensitively (handle re-imports safely)
        existing_repo = (
            db.query(Repository)
            .filter(func.lower(Repository.github_url) == canonical_url.lower())
            .order_by(Repository.id.asc())
            .first()
        )

        try:
            if existing_repo:
                repo = existing_repo
                repo.name = name
                repo.owner = owner
                repo.github_url = canonical_url
                repo.default_branch = actual_branch
                repo.status = "completed"

                # Clean out previous files for this repository to avoid duplicates on re-import
                db.query(File).filter(File.repository_id == repo.id).delete()
                db.flush()
            else:
                repo = Repository(
                    name=name,
                    github_url=canonical_url,
                    owner=owner,
                    default_branch=actual_branch,
                    status="completed",
                )
                db.add(repo)
                db.flush()

            # Bulk insert File records
            file_entities = [
                File(
                    repository_id=repo.id,
                    file_path=item["file_path"],
                    language=item["language"],
                    file_size=item["file_size"],
                )
                for item in scanned_files
            ]

            if file_entities:
                db.bulk_save_objects(file_entities)

            db.commit()
            db.refresh(repo)
        except Exception:
            db.rollback()
            raise

        # Calculate language summary
        languages_count = dict(
            Counter(item["language"] for item in scanned_files if item["language"])
        )

        return {
            "success": True,
            "message": f"Repository '{owner}/{name}' imported successfully ({len(scanned_files)} files discovered).",
            "repository": {
                "id": repo.id,
                "name": repo.name,
                "github_url": repo.github_url,
                "owner": repo.owner,
                "default_branch": repo.default_branch,
                "status": repo.status,
                "created_at": repo.created_at,
                "updated_at": repo.updated_at,
                "file_count": len(scanned_files),
            },
            "files_imported": len(scanned_files),
            "languages": languages_count,
        }

    finally:
        # Safe cleanup of the cloned repository from disk
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, onerror=remove_readonly)
