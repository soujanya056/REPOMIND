"""
RepoMind RAG Context Helpers (Phase 7 fixes)

Pure, dependency-free helpers used by the RAG service:

- broad / repository-level question detection
- conversation history sanitizing (drops refusals and error messages so they
  cannot contaminate later answers)
- repository overview construction (metadata + file structure + optional README)
- system / user prompt construction with explicit evidence labelling

Nothing in this module touches the database, the network or the LLM, which keeps
it trivially unit-testable.
"""

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Broad-question detection
# ---------------------------------------------------------------------------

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
    # Added: common natural phrasings that previously fell through to the
    # specific-question path and retrieved unrelated code chunks.
    "what is this repo",
    "what is the repo",
    "about this repo",
    "about this project",
    "about this codebase",
    "tell me about this",
    "tech stack",
    "technology stack",
    "technologies used",
    "how is the code organized",
    "how is the code organised",
    "how is this organized",
    "code organization",
    "project layout",
    "folder structure",
    "directory structure",
    "directory layout",
    "high-level",
    "high level",
    "getting started",
    "how do i run",
    "how to run",
    "how to install",
    "how to set up",
    "how to setup",
    "readme",
    "dependencies",
]

_BROAD_PATTERNS = [
    re.compile(
        r"\bwhat(?:'s|\s+is|\s+does)\s+(?:this|the)\s+"
        r"(?:repo|repository|project|codebase|app|application)\b"
    ),
    re.compile(
        r"\b(?:describe|explain|summari[sz]e)\s+(?:this|the)\s+"
        r"(?:repo|repository|project|codebase|app|application)\b"
    ),
]


def is_broad_repository_query(query: str) -> bool:
    """Check if query is asking for broad architecture, summary, or repository overview."""
    q = " ".join((query or "").lower().split())
    if not q:
        return False
    if any(k in q for k in BROAD_INTENT_KEYWORDS):
        return True
    return any(p.search(q) for p in _BROAD_PATTERNS)


# ---------------------------------------------------------------------------
# Conversation history sanitizing
# ---------------------------------------------------------------------------

# Markers found in canned refusals, system-prompt-mandated refusals and
# frontend/transport error messages. Checked only in the opening of a message so
# a genuine long answer that merely mentions the phrase is not discarded.
REFUSAL_MARKERS = (
    "insufficient evidence",
    "not enough evidence",
    "no vector embeddings",
    "no code chunks matched",
    "retrieval is unavailable",
    "llm provider error",
    "generation failed",
    "failed to generate answer",
)
_ERROR_PREFIXES = ("error:", "error -")
_REFUSAL_SCAN_CHARS = 400
_HISTORY_MESSAGE_MAX_CHARS = 2000


def is_refusal_or_error_message(content: Optional[str]) -> bool:
    """True if an assistant message is a refusal / error that must not be fed back to the LLM."""
    text = (content or "").strip().lower()
    if not text:
        return True
    if text.startswith(_ERROR_PREFIXES):
        return True
    head = text[:_REFUSAL_SCAN_CHARS]
    return any(marker in head for marker in REFUSAL_MARKERS)


def sanitize_conversation_history(
    history: Optional[List[Dict[str, str]]],
    max_messages: int = 6,
    max_chars_per_message: int = _HISTORY_MESSAGE_MAX_CHARS,
) -> Tuple[Optional[List[Dict[str, str]]], int]:
    """
    Remove content that would contaminate follow-up answers.

    - Assistant refusals / errors are dropped, together with the user question
      that immediately preceded them (that question never received a grounded
      answer, so keeping it would invite the model to answer it from memory).
    - Empty user messages and unknown roles are dropped; an empty assistant turn is treated
      like a refusal (it is dropped together with its question).
    - Very long messages are truncated, and only the most recent
      `max_messages` are kept. The history never starts with an assistant turn.

    Returns (clean_history_or_None, number_of_messages_dropped).
    """
    if not history:
        return None, 0

    normalized: List[Dict[str, str]] = []
    dropped = 0
    for msg in history:
        role_raw = str((msg or {}).get("role", "")).strip().lower()
        content = str((msg or {}).get("content", "") or "").strip()
        if role_raw == "user":
            role = "user"
        elif role_raw in ("assistant", "model"):
            role = "assistant"
        else:
            dropped += 1
            continue
        # An empty assistant turn (e.g. a reply that never streamed) is kept here so the
        # refusal pass below also removes the unanswered question that precedes it.
        if not content and role == "user":
            dropped += 1
            continue
        normalized.append({"role": role, "content": content})

    keep = [True] * len(normalized)
    for i, msg in enumerate(normalized):
        if msg["role"] == "assistant" and is_refusal_or_error_message(msg["content"]):
            keep[i] = False
            if i > 0 and normalized[i - 1]["role"] == "user":
                keep[i - 1] = False

    cleaned = [m for m, k in zip(normalized, keep) if k]
    dropped += len(normalized) - len(cleaned)

    for m in cleaned:
        if len(m["content"]) > max_chars_per_message:
            m["content"] = m["content"][:max_chars_per_message] + " …[truncated]"

    if len(cleaned) > max_messages:
        dropped += len(cleaned) - max_messages
        cleaned = cleaned[-max_messages:]
    while cleaned and cleaned[0]["role"] == "assistant":
        cleaned.pop(0)
        dropped += 1

    return (cleaned or None), dropped


# ---------------------------------------------------------------------------
# Repository overview (metadata + structure + README)
# ---------------------------------------------------------------------------

# Languages the Phase 4 parser turns into code chunks (kept in sync with
# code_parser.SUPPORTED_LANGUAGES; duplicated here to keep this module import-light).
PARSED_LANGUAGES = ("python", "javascript", "typescript")

KEY_FILE_NAMES = {
    "readme.md", "readme.rst", "readme.txt", "readme",
    "package.json", "requirements.txt", "pyproject.toml", "setup.py", "pipfile",
    "go.mod", "cargo.toml", "pom.xml", "build.gradle", "gemfile", "composer.json",
    "dockerfile", "docker-compose.yml", "docker-compose.yaml", "makefile",
    "main.py", "app.py", "manage.py", "index.js", "index.ts", "server.js", "server.ts",
    "next.config.ts", "next.config.js", "vite.config.ts", "vite.config.js",
    "tsconfig.json", ".env.example",
}

MAX_LISTED_FILES = 80
MAX_DIRECTORY_GROUPS = 30


def _is_key_file(path: str) -> bool:
    return path.rsplit("/", 1)[-1].lower() in KEY_FILE_NAMES


def _directory_group(path: str) -> str:
    parts = path.split("/")
    if len(parts) == 1:
        return "(repository root)"
    if len(parts) >= 3:
        return "/".join(parts[:2]) + "/"
    return parts[0] + "/"


def _format_kb(size_bytes: int) -> str:
    return f"{round(size_bytes / 1024, 1)} KB"


def build_repository_overview(
    repo: Dict[str, Any],
    files: List[Dict[str, Any]],
    chunk_count: int = 0,
    readme: Optional[Dict[str, Any]] = None,
    readme_max_chars: int = 6000,
    include_readme_section: bool = False,
) -> str:
    """
    Build a labelled, bounded repository overview for broad questions.

    Every section states where its information comes from so the LLM (and the
    reader) can tell source-code evidence from catalog metadata and README prose.
    Returns "" when there are no cataloged files.
    """
    if not files:
        return ""

    ordered = sorted(files, key=lambda f: f["file_path"])
    total_size = sum(int(f.get("file_size") or 0) for f in ordered)
    lang_counts = Counter((f.get("language") or "unknown") for f in ordered)
    langs_str = ", ".join(f"{lang} ({n})" for lang, n in lang_counts.most_common(12))
    parsed_files = sum(n for lang, n in lang_counts.items() if lang in PARSED_LANGUAGES)

    lines: List[str] = [
        "### REPOSITORY METADATA (from the repository catalog; this is NOT source code)",
        f"Repository: {repo.get('owner')}/{repo.get('name')}",
    ]
    if repo.get("github_url"):
        lines.append(f"URL: {repo['github_url']}")
    lines.append(f"Branch: {repo.get('default_branch')}")
    if repo.get("status"):
        lines.append(f"Index status: {repo['status']}")
    lines.append(
        f"Cataloged files: {len(ordered)} ({_format_kb(total_size)} total) | "
        f"Code chunks indexed: {chunk_count}"
    )
    lines.append(f"Languages by file count: {langs_str}")
    lines.append(
        f"Only {', '.join(PARSED_LANGUAGES)} files are parsed into code chunks "
        f"({parsed_files} such files). Other cataloged files (docs, config, SQL, CSS, ...) "
        "are listed by name only; their contents are not available unless shown below."
    )

    key_files = [f["file_path"] for f in ordered if _is_key_file(f["file_path"])]
    if key_files:
        lines.append("")
        lines.append("### KEY FILES (identified by file name only; contents not shown unless quoted below)")
        lines.extend(f"- {p}" for p in key_files[:25])

    groups = Counter(_directory_group(f["file_path"]) for f in ordered)
    lines.append("")
    lines.append("### DIRECTORY SUMMARY (file counts)")
    top_groups = sorted(groups.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_DIRECTORY_GROUPS]
    lines.extend(f"- {name}: {count} file(s)" for name, count in sorted(top_groups))
    if len(groups) > MAX_DIRECTORY_GROUPS:
        lines.append(f"- ... and {len(groups) - MAX_DIRECTORY_GROUPS} more directories")

    # File list: key files first, then shallow paths, then alphabetical. Bounded and
    # explicit about truncation (the old behaviour silently cut at 40 alphabetical entries).
    prioritized = sorted(
        ordered,
        key=lambda f: (
            0 if _is_key_file(f["file_path"]) else 1,
            f["file_path"].count("/"),
            f["file_path"],
        ),
    )
    listed = prioritized[:MAX_LISTED_FILES]
    lines.append("")
    lines.append(f"### FILE LIST (showing {len(listed)} of {len(ordered)} cataloged files)")
    for f in sorted(listed, key=lambda x: x["file_path"]):
        lines.append(
            f"- {f['file_path']} ({f.get('language') or 'unknown'}, "
            f"{_format_kb(int(f.get('file_size') or 0))})"
        )
    if len(ordered) > len(listed):
        lines.append(f"- ... {len(ordered) - len(listed)} more file(s) not listed")

    if include_readme_section:
        lines.append("")
        if readme and readme.get("text"):
            text = readme["text"]
            truncated = len(text) > readme_max_chars
            shown = text[:readme_max_chars]
            lines.append(
                f"### README ({readme.get('filename', 'README')}, fetched from GitHub at query time from the "
                f"'{repo.get('default_branch')}' branch; written by the repository authors — "
                "documentation that has NOT been verified against the code and may be outdated)"
            )
            lines.append(shown)
            if truncated or readme.get("truncated"):
                lines.append(
                    f"[README truncated: showing the first {len(shown)} characters]"
                )
        else:
            lines.append(
                "### README: not available (no README was found or it could not be fetched). "
                "Do not guess what the README says."
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

INSUFFICIENT_EVIDENCE_SENTENCE = (
    "Based on the retrieved code chunks, there is insufficient evidence in the codebase "
    "to answer this question."
)


def build_system_prompt() -> str:
    """Construct the anti-hallucination system prompt for the code assistant."""
    return (
        "You are RepoMind AI Assistant, an expert code analysis and repository intelligence engine.\n"
        "Your objective is to answer developer questions about a GitHub repository using ONLY the provided "
        "repository context.\n\n"
        "The context can contain three kinds of information. Keep them clearly separate in your answer:\n"
        "  A. SOURCE CODE CHUNKS (numbered [1], [2], ...): verified code retrieved from the repository.\n"
        "  B. README: prose written by the repository authors. It is documentation, not proof of what the code does.\n"
        "  C. REPOSITORY METADATA / FILE STRUCTURE: file names, languages, directory layout. It shows what files "
        "exist, not what they contain.\n\n"
        "CRITICAL RULES:\n"
        "1. Ground your answers STRICTLY and EXCLUSIVELY in the provided context. Never use outside knowledge "
        "about this repository.\n"
        "2. DO NOT hallucinate or invent file paths, symbol/function names, code behavior, or line numbers.\n"
        "3. Facts taken from source code chunks must cite the chunk with bracketed numbers like [1], [2].\n"
        "4. Statements taken from the README must be introduced as README claims (for example "
        "\"According to the README, ...\"). Do not cite them with chunk numbers.\n"
        "5. Anything you conclude only from file names or directory layout must be labelled as an inference "
        "(for example \"Inference from the file structure: ...\") and never presented as verified behavior.\n"
        "6. If no source code chunks were retrieved, say so. For broad questions (overview, architecture, tech "
        "stack, how to run) you may answer from the README and repository metadata, labelled as above.\n"
        "7. For specific technical questions about how code works, you need supporting source code chunks. If the "
        "provided context does not contain enough evidence, state explicitly:\n"
        f"   \"{INSUFFICIENT_EVIDENCE_SENTENCE}\"\n"
        "   You may then list related files or symbols that are present in the context, but do not guess "
        "and do not substitute README text or file names for code evidence.\n"
        "8. Never reproduce API keys, passwords, tokens or other secret values that appear in the context.\n"
        "9. Provide clear, structured, markdown-formatted explanations."
    )


def build_user_prompt(question: str, context_str: str, has_code_chunks: bool) -> str:
    """Construct the user turn: question, labelled context and answering instructions."""
    if has_code_chunks:
        instructions = (
            "Answer using only the context above. Cite source code chunks as [1], [2], etc. Attribute README "
            "statements to the README and label file-structure conclusions as inferences."
        )
    else:
        instructions = (
            "No source code chunks were retrieved for this question. Answer only from the README and repository "
            "metadata above, label README statements and file-structure inferences explicitly, and say that no "
            "code evidence was retrieved."
        )
    return f"Question: {question}\n\nRepository Context:\n{context_str}\n\n{instructions}"
