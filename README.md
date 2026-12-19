# RepoMind

**AI-powered GitHub repository intelligence: import a public repository, search its code by meaning, and ask questions answered from its source with citations.**

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI_0.165-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Frontend-Next.js_16-000000.svg?logo=nextdotjs&logoColor=white)](https://nextjs.org)
[![PostgreSQL pgvector](https://img.shields.io/badge/Database-PostgreSQL_+_pgvector-336791.svg?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![Tailwind CSS](https://img.shields.io/badge/Styling-Tailwind_CSS_v4-38B2AC.svg?logo=tailwindcss&logoColor=white)](https://tailwindcss.com)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white)](https://python.org)

## Live Demo

| | Link |
|---|---|
| **Live application** | **[repomind-iota.vercel.app](https://repomind-iota.vercel.app)** |
| Backend API | [repomind-backend-d2mr.onrender.com](https://repomind-backend-d2mr.onrender.com) |
| Source code | [github.com/soujanya056/REPOMIND](https://github.com/soujanya056/REPOMIND) |

The frontend runs on Vercel, the backend on Render and the database on Neon PostgreSQL. If the backend has been idle, the first request can be slow while Render starts the service (typical of free-tier hosting). Interactive API documentation is served by the backend at `/docs`.

## Table of Contents

1. [Project overview](#project-overview)
2. [Key features](#key-features)
3. [Screenshots](#screenshots)
4. [System architecture](#system-architecture)
5. [Technology stack](#technology-stack)
6. [How RepoMind works](#how-repomind-works)
7. [Gemini embedding pipeline](#gemini-embedding-pipeline)
8. [Semantic code search](#semantic-code-search)
9. [RAG-based AI assistant](#rag-based-ai-assistant)
10. [Supported LLM providers and configuration](#supported-llm-providers-and-configuration)
11. [Database architecture](#database-architecture)
12. [Project folder structure](#project-folder-structure)
13. [Local installation and setup](#local-installation-and-setup)
14. [Environment variables](#environment-variables)
15. [API endpoints](#api-endpoints)
16. [Testing and evaluation](#testing-and-evaluation)
17. [Deployment architecture](#deployment-architecture)
18. [Known limitations](#known-limitations)
19. [Future improvements](#future-improvements)
20. [Contributing](#contributing)
21. [License](#license)

---

## Project overview

Reading an unfamiliar codebase means guessing file names and grepping for keywords. RepoMind lets you import a public GitHub repository and then work with it in plain language:

- **Parse** the source with Tree-sitter, so code is split along real boundaries (functions, classes, methods) instead of arbitrary line windows.
- **Embed** each chunk with Google's `gemini-embedding-001` model and store the vectors in PostgreSQL with pgvector.
- **Search** by meaning, for example "where are files encrypted", even when the code never uses those words.
- **Ask** questions in the assistant. Answers are generated from the retrieved code and cite the files, symbols and line ranges they came from.

RepoMind is a portfolio and learning project. It has no user accounts, so treat the hosted demo as a public sandbox (see [Known limitations](#known-limitations)).

## Key features

- **Import** a public GitHub repository by URL and optional branch (shallow clone, 90 second timeout).
- **Tree-sitter parsing** of Python, JavaScript and TypeScript (including JSX and TSX) into symbol-level chunks with file path, symbol name, language and line range.
- **Gemini embeddings** (`gemini-embedding-001`, 384 dimensions) with separate `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` task types, batching, retries and L2 normalization.
- **Semantic search** using pgvector cosine distance, with `top_k` and similarity-threshold controls.
- **RAG assistant** with streaming (Server-Sent Events) answers, source citations, follow-up questions and a stop button.
- **Configurable LLM provider**: Gemini (default, `gemini-2.5-flash`), OpenAI or Ollama.
- **Dashboard** showing discovered, supported, parsed and indexed file counts, chunk and embedding totals, and a per-repository pipeline status derived from the database rather than a stored flag.
- **Backend and database health** views in the Settings page.
- **Security hardening**: symbolic links in cloned repositories are skipped and file paths are checked to stay inside the clone; provider listings never include API keys, and keys are redacted from embedding error messages.

## Screenshots

Screenshots have not been added to the repository yet. Suggested captures, to be saved under `docs/screenshots/` and then embedded here:

| Page | Suggested file |
|---|---|
| Dashboard | `docs/screenshots/dashboard.png` |
| Repositories (import and pipeline status) | `docs/screenshots/repositories.png` |
| Semantic Search results | `docs/screenshots/search.png` |
| Ask AI answer with citations | `docs/screenshots/assistant.png` |

<!-- Once the files exist, replace the table above with:
![Dashboard](docs/screenshots/dashboard.png)
-->

## System architecture

```mermaid
flowchart LR
    User["Browser"] --> FE["Next.js 16 frontend<br/>Vercel"]
    FE -->|"REST and SSE over HTTPS"| API["FastAPI backend<br/>Render"]
    API --> DB[("Neon PostgreSQL<br/>with pgvector")]
    API -->|"shallow git clone"| GH["Public GitHub repository"]
    API -->|"embed_content<br/>gemini-embedding-001"| GEM["Gemini API"]
    API -->|"generate answer"| LLM["LLM provider<br/>Gemini 2.5 Flash by default"]
    subgraph Backend
        API --> Parser["Tree-sitter parser"]
        API --> Search["Semantic search"]
        API --> RAG["RAG service"]
    end
```

Request flow for one repository:

```mermaid
flowchart TD
    A["POST /import"] --> B["Clone and scan source files"]
    B --> C["POST /parse<br/>Tree-sitter chunking"]
    C --> D["POST /embed<br/>RETRIEVAL_DOCUMENT vectors"]
    D --> E[("pgvector<br/>vector 384")]
    Q["Search query or chat question"] --> F["Embed query<br/>RETRIEVAL_QUERY"]
    F --> G["Cosine distance search"]
    E --> G
    G --> H["Ranked chunks"]
    H --> I["Search results"]
    H --> J["RAG context and prompt"]
    J --> K["LLM answer streamed with citations"]
```

## Technology stack

| Layer | Technology |
|---|---|
| Frontend | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS 4 |
| Backend | FastAPI, Uvicorn, Pydantic Settings, SQLAlchemy 2.1, psycopg 3 |
| Database | PostgreSQL with the pgvector extension (Neon in production, Docker locally) |
| Code parsing | Tree-sitter (`tree-sitter-python`, `tree-sitter-javascript`, `tree-sitter-typescript`) |
| Embeddings | Google Gemini Embedding API, `gemini-embedding-001`, 384 dimensions (`google-genai` SDK) |
| LLM providers | Gemini (default `gemini-2.5-flash`), OpenAI (`gpt-4o-mini`), Ollama (`llama3`) |
| Testing | pytest, Node's built-in test runner |
| Hosting | Vercel (frontend), Render (backend), Neon (database) |

## How RepoMind works

1. **Import.** `POST /api/repositories/import` validates a public `github.com` URL, makes a shallow clone into a temporary directory, scans supported source files (skipping ignored directories, binary files, symbolic links and files over 1 MB; at most 5,000 files per repository) and stores repository and file metadata. The clone is deleted afterwards.
2. **Parse.** `POST /api/repositories/{id}/parse` clones the repository again and uses Tree-sitter to extract symbol-level chunks, stored with their path, symbol, language and line range.
3. **Embed.** `POST /api/repositories/{id}/embed` turns each chunk into a Gemini embedding and stores it in pgvector.
4. **Search or ask.** The query is embedded and compared with the stored chunk vectors. Search returns the ranked chunks; the assistant uses them as context for the LLM.

Repository readiness is computed from real counts: *discovered* files (rows in `files`), *supported* files (Python, JavaScript, TypeScript), *parsed* files (at least one chunk) and *indexed* files (at least one embedding from the active model). A repository is only shown as indexed when embeddings exist.

## Gemini embedding pipeline

RepoMind originally generated embeddings locally with Sentence Transformers (`all-MiniLM-L6-v2`, 384 dimensions). It now uses Google's hosted Gemini Embedding API. Hosted embeddings removed the PyTorch and model-weight dependencies from the backend, which keeps the deployment small and lets the API start quickly on a low-memory instance. Sentence Transformers and PyTorch are no longer dependencies.

**Indexing (chunks).** Implemented in `backend/app/services/embedding_service.py`.

1. Each chunk is turned into a structured text containing its file path, language, symbol name and line range, followed by the code. Code longer than 2,000 characters is truncated for embedding.
2. The texts are sent to `embed_content` with `model=gemini-embedding-001`, `task_type=RETRIEVAL_DOCUMENT` and `output_dimensionality=384`, in batches of 32 by default (capped at 100 per request).
3. Transient errors (HTTP 429, 5xx, timeouts) are retried with exponential backoff of 1, 2, then up to 8 seconds, for `GEMINI_MAX_RETRIES` additional attempts (default 2). Rate-limit and availability failures are returned as HTTP 429 and 503; API keys are redacted from error messages.
4. Every returned vector is checked for length 384 and non-zero magnitude, then **L2-normalized**. Cosine distance is therefore equivalent to a dot product on unit vectors.
5. Existing embeddings for the same chunks and model are replaced, the new vectors are stored in a pgvector `vector(384)` column, and the repository is marked indexed, all in one transaction that is rolled back on failure.

**Querying.** Search queries and chat questions use the same function with `task_type=RETRIEVAL_QUERY`, so queries and documents are embedded with the task types the API provides for retrieval.

Embeddings use the same `GEMINI_API_KEY` as the Gemini LLM, so the key is required for search even if the chat provider is OpenAI or Ollama. Search only considers embeddings stored under the active `EMBEDDING_MODEL_NAME`; repositories embedded with a different model must be re-embedded.

## Semantic code search

`search_code_chunks` (`backend/app/services/search_service.py`) embeds the query, then lets PostgreSQL rank chunks with pgvector's cosine distance operator:

```text
distance   = embedding.vector <=> query_vector
similarity = 1 - distance          (clamped to 0..1)
```

Results are limited to the active embedding model, ordered by distance, cut to `top_k` (default 5, maximum 20) and filtered by a similarity threshold (default `0.20`). Each result includes the chunk's file path, symbol, language, line range, code and similarity score. If a repository has no embeddings, or only embeddings from another model, the API says so instead of returning an empty list.

## RAG-based AI assistant

The assistant (`backend/app/services/rag_service.py`) answers from retrieved code rather than from the model's general knowledge:

1. Retrieve chunks for the question. Broad questions ("explain the architecture", "how do I run this") use a lower threshold, and technical questions fall back to a lower threshold when nothing clears the default one.
2. For broad questions, add labelled repository context: metadata, a bounded file list and the repository README (fetched from GitHub at query time when `RAG_README_FETCH_ENABLED=true`).
3. Format the chunks as numbered sources `[n]` with file, symbol and line range, and build a prompt that instructs the model to stay within that evidence and cite sources.
4. If a specific question has no retrieved code, the assistant says there is not enough evidence and does not call the LLM.
5. Stream the answer as Server-Sent Events (`start`, `token`, `done` with sources and metrics, or `error`), or return one JSON response when `stream` is `false`. The last few turns of conversation history are included for follow-up questions.

The frontend renders the stream with source cards that show the cited code.

## Supported LLM providers and configuration

Set the default in `backend/.env`; the Ask AI page and the request body (`provider`) can override it per request.

| Provider | `LLM_PROVIDER` | Variables | Default model |
|---|---|---|---|
| Google Gemini (default) | `gemini` | `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_TIMEOUT_SECONDS`, `GEMINI_MAX_RETRIES` | `gemini-2.5-flash` |
| OpenAI | `openai` | `OPENAI_API_KEY`, `OPENAI_MODEL` | `gpt-4o-mini` |
| Ollama (local) | `ollama` | `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | `llama3` |

`GET /api/llm/providers` lists providers and whether each is configured (never the keys), and `GET /api/llm/health` checks the active provider.

## Database architecture

PostgreSQL with the `vector` extension. Four tables, created by `backend/create_tables.py`:

```mermaid
erDiagram
    repositories ||--o{ files : contains
    files ||--o{ code_chunks : "parsed into"
    code_chunks ||--o{ embeddings : "embedded as"
    embeddings {
        int id PK
        int chunk_id FK
        vector_384 vector
        string model_name
        datetime created_at
    }
```

- `embeddings.vector` is `vector(384)`, matching `EMBEDDING_DIMENSION`.
- `(chunk_id, model_name)` is unique, so re-embedding replaces rather than duplicates vectors.
- Deleting a chunk deletes its embeddings (`ON DELETE CASCADE`).
- Queries use exact cosine-distance ordering; no approximate vector index is defined, which is fine for small and medium repositories.
- The application does not create tables at startup. Run `python create_tables.py` once per database. It is safe to re-run and never drops data.

## Project folder structure

```text
REPOMIND/
├── README.md
├── docker-compose.yml          # Local PostgreSQL 16 with pgvector
├── .env.example                # Root template (Docker database, frontend URL)
├── docker/init.sql             # Enables the vector extension
├── backend/
│   ├── requirements.txt
│   ├── .env.example            # Backend settings template
│   ├── create_tables.py        # Creates the extension and tables
│   ├── app/
│   │   ├── main.py             # FastAPI app, CORS, startup
│   │   ├── core/config.py      # Settings loaded from the environment
│   │   ├── db/session.py       # SQLAlchemy engine and session
│   │   ├── api/                # routes.py (health), repositories.py, llm.py
│   │   ├── models/             # Repository, File, CodeChunk, Embedding
│   │   ├── schemas/            # Pydantic request and response models
│   │   ├── services/           # repository, code_parser, embedding, search, rag, repository_stats
│   │   └── llm/                # Provider interface, factory, gemini, openai, ollama
│   ├── scripts/                # Retrieval evaluation CLI
│   ├── eval/                   # Gold questions and evaluation notes
│   └── tests/
└── frontend/
    ├── package.json
    ├── app/                    # Routes: /, /repositories, /search, /assistant, /settings
    ├── components/             # shell, dashboard, repositories, search, assistant, settings, ui
    ├── providers/              # Workspace, search and chat state
    ├── lib/                    # API client, SSE reader, types, repository state helpers
    └── tests/
```

## Local installation and setup

**Prerequisites:** Python 3.11+, Node.js 20+ (Node 22.6+ to run `npm test`), Git, Docker Desktop, and a Gemini API key from Google AI Studio for embeddings and the default assistant.

The commands below are for Windows PowerShell.

```powershell
# 1. Clone
git clone https://github.com/soujanya056/REPOMIND.git
Set-Location REPOMIND
git checkout redesign/frontend-ui   # the branch that contains the current code

# 2. Environment files (never commit the real .env files)
Copy-Item .env.example .env
Copy-Item backend\.env.example backend\.env
notepad backend\.env                # set GEMINI_API_KEY

# 3. Database
docker compose up -d db

# 4. Backend
Set-Location backend
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python create_tables.py
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
# 5. Frontend
Set-Location frontend        # from the repository root
npm install
Set-Content .env.local "NEXT_PUBLIC_API_URL=http://localhost:8000"
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). Check the backend at [http://localhost:8000/api/health](http://localhost:8000/api/health) and its API docs at [http://localhost:8000/docs](http://localhost:8000/docs).

To use RepoMind: open **Repositories**, import a public GitHub URL, then run parsing and embedding. When the repository shows as indexed, use **Semantic Search** or **Ask AI**.

## Environment variables

`backend/.env.example` is the source of truth. Never commit real values.

**Backend**

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | local Docker database | SQLAlchemy URL. `postgres://` and `postgresql://` are converted to `postgresql+psycopg://`, and `sslmode=require` is added for `neon.tech` hosts. If unset, the URL is built from the `POSTGRES_*` variables. |
| `GEMINI_API_KEY` | none | Required for embeddings (search and indexing) and the Gemini assistant |
| `EMBEDDING_MODEL_NAME` | `gemini-embedding-001` | Embedding model |
| `EMBEDDING_DIMENSION` | `384` | Must match the database `vector(384)` column |
| `LLM_PROVIDER` | `gemini` | `gemini`, `openai` or `ollama` |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini chat model |
| `GEMINI_TIMEOUT_SECONDS`, `GEMINI_MAX_RETRIES` | `60`, `2` | Timeout and retries for Gemini calls |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | none, `gpt-4o-mini` | OpenAI provider |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | `http://localhost:11434`, `llama3` | Ollama provider |
| `LLM_TEMPERATURE`, `LLM_MAX_OUTPUT_TOKENS`, `LLM_STREAMING` | see `.env.example` | Generation settings |
| `SEARCH_DEFAULT_TOP_K`, `SEARCH_MAX_TOP_K`, `SEARCH_SIMILARITY_THRESHOLD` | `5`, `20`, `0.20` | Semantic search |
| `RAG_DEFAULT_TOP_K`, `RAG_MAX_TOP_K`, `RAG_SIMILARITY_THRESHOLD`, `RAG_BROAD_QUERY_THRESHOLD`, `RAG_FALLBACK_MIN_SIMILARITY` | `5`, `10`, `0.10`, `0.04`, `0.05` | RAG retrieval |
| `RAG_README_FETCH_ENABLED`, `RAG_README_TIMEOUT_SECONDS`, `RAG_README_MAX_CHARS`, `RAG_HISTORY_MAX_MESSAGES` | `true`, `5.0`, `6000`, `6` | Broad-question context and history |
| `BACKEND_CORS_ORIGINS` | localhost and the deployed Vercel URLs | Allowed browser origins (JSON list or comma-separated) |
| `LOG_LEVEL` | `INFO` | `DEBUG` logs per-chunk retrieval scores (never prompts or keys) |

**Frontend**

| Variable | Default | Purpose |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Backend base URL. It is public by design, so it must never hold a secret. |

## API endpoints

All routes are under `/api`. Interactive documentation is at `/docs`.

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Service health |
| GET | `/api/health/db` | Database connectivity |
| POST | `/api/repositories/import` | Import a public GitHub repository (`github_url`, optional `branch`) |
| GET | `/api/repositories` | List repositories with file, chunk and embedding counts |
| GET | `/api/repositories/{repo_id}` | Repository details |
| GET | `/api/repositories/{repo_id}/files` | Discovered files |
| POST | `/api/repositories/{repo_id}/parse` | Parse files into chunks with Tree-sitter |
| GET | `/api/repositories/{repo_id}/chunks` | List chunks (`language`, `limit`, `offset`) |
| POST | `/api/repositories/{repo_id}/embed` | Generate Gemini embeddings |
| GET | `/api/repositories/{repo_id}/embeddings/status` | Embedding progress |
| GET | `/api/repositories/{repo_id}/embeddings` | List embedding records |
| POST | `/api/repositories/{repo_id}/search` | Semantic search (`query`, `top_k`, `threshold`) |
| GET | `/api/repositories/{repo_id}/search` | Semantic search (`q`, `top_k`, `threshold`) |
| POST | `/api/repositories/{repo_id}/chat` | RAG assistant (`question`, `top_k`, `stream`, `provider`, `conversation_history`) |
| GET | `/api/llm/providers` | Available providers and the active one |
| GET | `/api/llm/health` | Active provider health check |

Example (PowerShell, local):

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://localhost:8000/api/repositories/1/search" `
  -ContentType "application/json" `
  -Body '{"query": "where are files encrypted", "top_k": 5}' | ConvertTo-Json -Depth 5
```

Search responses contain `results` with `file_path`, `symbol_name`, `start_line`, `end_line`, `content`, `similarity` and `distance`. Chat responses contain `answer`, `model_provider`, `model_name`, `sources` and `metrics`.

## Testing and evaluation

```powershell
# Backend (from backend\, virtual environment active)
python -m pytest

# Frontend (from frontend\)
npm run lint
npx tsc --noEmit
npm run build
npm test            # repository state logic; needs Node 22.6+
```

The backend tests use mocks for Gemini and the database, so they need no API key. `tests/test_live_repository_stats.py` only runs when `REPOMIND_LIVE_API_URL` points at a running backend. `tests/test_symlink_security.py` creates symbolic links and is skipped where the operating system does not allow that (on Windows, enable Developer Mode or use an administrator shell).

**Retrieval evaluation.** `backend/eval/retrieval_gold.json` holds 44 questions about RepoMind with expected files and symbols. The read-only CLI scores search against it (HitRate@k, Recall@k and MRR at symbol and file level). It needs the RepoMind repository itself to be imported, parsed and embedded in your database:

```powershell
python scripts/eval_retrieval.py --check-gold                         # no database needed
python scripts/eval_retrieval.py --list-repositories
python scripts/eval_retrieval.py --repository-id <N> --label baseline
```

No benchmark numbers are published here; run the evaluation against your own deployment.

## Deployment architecture

| Component | Host | Configuration |
|---|---|---|
| Frontend | Vercel, [repomind-iota.vercel.app](https://repomind-iota.vercel.app) | Next.js project in `frontend/`; `NEXT_PUBLIC_API_URL` set to the Render backend URL |
| Backend | Render, [repomind-backend-d2mr.onrender.com](https://repomind-backend-d2mr.onrender.com) | Root directory `backend`; build `pip install -r requirements.txt`; start `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Database | Neon PostgreSQL with pgvector | Tables created once with `python create_tables.py` |

Required environment variables on Render: `DATABASE_URL` and `GEMINI_API_KEY`. Optional overrides include `LLM_PROVIDER`, `GEMINI_MODEL` and `BACKEND_CORS_ORIGINS`. Secrets are set in the Render dashboard and are never committed.

The browser calls the Render backend directly using `NEXT_PUBLIC_API_URL`, so every frontend origin must be listed in `BACKEND_CORS_ORIGINS`. Because the Gemini embedding API runs remotely, the backend loads no local ML model, which keeps memory use low and startup fast.

To set up Neon yourself: create a database, enable the `vector` extension, copy the **direct** (non-pooled) connection string into `DATABASE_URL`, then run `python create_tables.py` once from `backend`.

## Known limitations

- **No authentication or rate limiting.** Anyone with the URL can import repositories and use the Gemini quota. Do not use sensitive data, and consider restricting access before wider sharing.
- **Public GitHub repositories only**; files over 1 MB and repositories over 5,000 files are not fully imported.
- **Languages:** only Python, JavaScript and TypeScript are parsed. Other files are discovered but not searchable.
- **Embedding input** is capped at 2,000 characters of code per chunk, so very long functions are only partly represented in their vectors.
- **Gemini quotas and latency** apply to indexing, search and answers; large repositories take longer to embed, and rate limits surface as HTTP 429 errors.
- **Free-tier hosting** may cause slow first requests after idle periods.
- **Exact vector search** (no approximate index) will slow down on very large collections.
- **No database migrations tool**; schema changes need a manual step.

## Future improvements

These are ideas, not implemented features:

- Authentication, per-user repositories and rate limiting.
- Background job queue for parsing and embedding with progress reporting.
- Approximate vector indexes (HNSW) for larger repositories.
- Hybrid keyword and vector search, and reranking.
- More Tree-sitter languages and notebook support.
- Support for private repositories via GitHub OAuth.
- Continuous integration for tests and builds.

## Contributing

Issues and pull requests are welcome.

1. Fork the repository and create a branch from `redesign/frontend-ui`.
2. Keep changes focused, and add or update tests for backend behaviour.
3. Run `python -m pytest` in `backend` and `npm run lint`, `npx tsc --noEmit` and `npm run build` in `frontend`.
4. Never commit `.env` files or API keys.
5. Open a pull request describing the change and how you tested it.

## License

No license has been specified for this repository yet, so all rights are reserved by default. Add a `LICENSE` file (for example MIT) to allow reuse.
