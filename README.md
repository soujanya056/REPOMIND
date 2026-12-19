# RepoMind 🧠⚡
### AI-Powered GitHub Repository Intelligence Platform

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI_0.165-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Frontend-Next.js_16-000000.svg?logo=nextdotjs&logoColor=white)](https://nextjs.org)
[![PostgreSQL pgvector](https://img.shields.io/badge/Database-PostgreSQL_16_+_pgvector-336791.svg?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![Tailwind CSS](https://img.shields.io/badge/Styling-Tailwind_CSS_v4-38B2AC.svg?logo=tailwindcss&logoColor=white)](https://tailwindcss.com)
[![Docker](https://img.shields.io/badge/Infra-Docker_Compose-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white)](https://python.org)

RepoMind is an advanced developer intelligence platform that connects to GitHub repositories, analyzes source code structure using **Tree-sitter AST parsing**, stores dense code embeddings in **PostgreSQL with pgvector**, and enables conversational codebase exploration via **Retrieval-Augmented Generation (RAG)**.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Client ["Frontend Layer (Next.js 16 + Tailwind CSS)"]
        UI["RepoMind Dashboard\nhttp://localhost:3000"]
        HealthMonitor["Live Health & Status Monitor"]
    end

    subgraph Server ["Backend Layer (FastAPI + Uvicorn)"]
        API["FastAPI App\nhttp://localhost:8000"]
        HealthEndpoint["GET /api/health"]
        APIRouter["Modular API Router (/api)"]
        DBSession["SQLAlchemy 2.0 Session Pool"]
    end

    subgraph DataStore ["Database Layer (Docker Compose)"]
        PG["PostgreSQL 16 (pgvector/pgvector:pg16)"]
        VectorExt["pgvector Extension (vector)"]
        Volume[("Persistent Storage (repomind_data)")]
    end

    subgraph AI ["AI & Vector Pipeline"]
        Ingestion["GitHub Repo Ingestion"]
        Parser["Tree-sitter AST Chunking"]
        Embedder["Gemini Embeddings\n(gemini-embedding-001, 384-d)"]
        RAG["RAG Query Engine"]
    end

    UI -->|HTTP / CORS| API
    HealthMonitor -->|Polls GET /api/health| HealthEndpoint
    API --> APIRouter
    API --> DBSession
    DBSession -->|psycopg 3 / port 5432| PG
    PG --- VectorExt
    PG --- Volume

    APIRouter -.-> Ingestion
    Ingestion -.-> Parser
    Parser -.-> Embedder
    Embedder -.-> VectorExt
    APIRouter -.-> RAG
    RAG -.-> VectorExt
```

---

## Project Structure

```
RepoMind/
├── docker-compose.yml           # Multi-container orchestration (PostgreSQL 16 + pgvector)
├── .env.example                 # Root environment template
├── .gitignore                   # Multi-stack git ignore (Python, Node, Docker, Secrets)
├── README.md                    # Platform documentation and developer guide
│
├── docker/
│   └── init.sql                 # Database init script: enables 'vector' extension
│
├── backend/
│   ├── requirements.txt         # Pinned backend dependencies
│   ├── .env.example             # Backend-specific environment variables
│   ├── venv/                    # Python virtual environment
│   └── app/
│       ├── __init__.py          # App package root
│       ├── main.py              # FastAPI application initialization & CORS
│       ├── core/
│       │   ├── __init__.py
│       │   └── config.py        # Pydantic Settings & environment manager
│       ├── api/
│       │   ├── __init__.py
│       │   └── routes.py        # Modular API router & health endpoints
│       ├── models/
│       │   └── __init__.py      # SQLAlchemy ORM models (repository, chunk, embedding)
│       ├── schemas/
│       │   ├── __init__.py
│       │   └── health.py        # Pydantic response models
│       ├── services/
│       │   └── __init__.py      # Core business logic & AI orchestration
│       └── db/
│           ├── __init__.py
│           └── session.py       # SQLAlchemy engine & session dependency
│
└── frontend/
    ├── package.json             # Next.js 16, React 19, Tailwind CSS dependencies
    ├── tsconfig.json            # TypeScript configuration
    ├── next.config.ts           # Next.js build configuration
    ├── eslint.config.mjs        # ESLint configuration
    ├── .env.example             # Frontend environment variables
    ├── public/                  # Static SVG assets & icons
    └── app/
        ├── layout.tsx           # Dark theme root layout
        ├── globals.css          # Tailwind CSS styles
        └── page.tsx             # Interactive RepoMind dashboard with live health monitor
```

---

## Prerequisites

Before starting, ensure you have the following installed on Windows:
1. **Python 3.11+**: [python.org](https://www.python.org/)
2. **Node.js 18+ / 20+ / 24+**: [nodejs.org](https://nodejs.org/)
3. **Docker Desktop** (with Docker Compose enabled): [docker.com](https://www.docker.com/)
4. **PowerShell 5.1+ or PowerShell 7+**

---

## Quickstart Guide (Windows PowerShell)

Run these commands in Windows PowerShell from the `RepoMind` root directory.

### 1. Configure Environment Variables

```powershell
# In RepoMind root directory
Copy-Item .env.example .env
Copy-Item backend\.env.example backend\.env
Copy-Item frontend\.env.example frontend\.env.local
```

### 2. Start PostgreSQL with pgvector (Docker)

```powershell
# Launch pgvector container in the background
docker-compose up -d db

# Verify the database container is running and healthy
docker-compose ps
```

The database initializes with the `vector` extension automatically via `docker/init.sql`.

### 3. Start the FastAPI Backend

Open a PowerShell terminal:

```powershell
# Navigate to backend
Set-Location backend

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# (Optional) Verify or install dependencies
pip install -r requirements.txt

# Start the FastAPI development server
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Verify backend in your browser:
- Homepage API: [http://localhost:8000/](http://localhost:8000/)
- Health Check: [http://localhost:8000/api/health](http://localhost:8000/api/health)
- Database Health: [http://localhost:8000/api/health/db](http://localhost:8000/api/health/db)
- Import Repository: `POST http://localhost:8000/api/repositories/import`
- List Repositories: [http://localhost:8000/api/repositories](http://localhost:8000/api/repositories)
- Interactive OpenAPI Docs: [http://localhost:8000/docs](http://localhost:8000/docs)

### 4. Start the Next.js Frontend

Open a second PowerShell terminal:

```powershell
# Navigate to frontend
Set-Location frontend

# (Optional) Install dependencies if needed
npm install

# Start the Next.js development server
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) to view the RepoMind dashboard.

---

## Independent Execution & Health Monitoring

The frontend and backend are completely decoupled and can run independently:

- **When the backend is running:** The frontend status indicator pulses green with latency (e.g. `Online (14ms)`) and displays service health metadata.
- **When the backend is offline:** The frontend remains fully responsive, highlights the offline state with a red badge, and displays troubleshooting commands and a manual retry button.
- **Backend without frontend:** All API endpoints and OpenAPI documentation (`/docs`, `/redoc`) are independently accessible via curl, Postman, or any HTTP client.

---

## Environment Variables Reference

| Variable | Default Value | Description |
|---|---|---|
| `POSTGRES_USER` | `repomind` | PostgreSQL database superuser |
| `POSTGRES_PASSWORD` | `repomind_dev_password` | PostgreSQL development password |
| `POSTGRES_DB` | `repomind` | Target database name |
| `POSTGRES_HOST` | `localhost` | Database host |
| `POSTGRES_PORT` | `5432` | Database port mapped to host |
| `BACKEND_HOST` | `0.0.0.0` | FastAPI server host bind |
| `BACKEND_PORT` | `8000` | FastAPI server port |
| `ENVIRONMENT` | `development` | Deployment environment (`development` / `production`) |
| `BACKEND_CORS_ORIGINS` | `["http://localhost:3000"]` | Allowed CORS origins for Next.js frontend |
| `DATABASE_URL` | `postgresql+psycopg://...` | SQLAlchemy connection URI using psycopg 3 driver |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Backend URL used by Next.js client |

---

## Common PowerShell Commands

### Database Management
```powershell
# View logs from database container
docker-compose logs -f db

# Open an interactive psql shell inside the container
docker-compose exec db psql -U repomind -d repomind

# Verify pgvector extension inside psql
# SELECT * FROM pg_extension WHERE extname = 'vector';

# Stop database container
docker-compose down

# Stop container and remove persistent volume (destructive: resets database)
docker-compose down -v
```

### Backend Commands
```powershell
# Run backend tests
cd backend
.\venv\Scripts\Activate.ps1
python -m pytest

# Test FastAPI imports
python -c "from app.main import app; print('FastAPI loaded successfully!')"
```

### Frontend Commands
```powershell
cd frontend

# Run ESLint linter
npm run lint

# Run TypeScript typecheck
npx tsc --noEmit

# Create production build
npm run build
```

### Semantic Code Search (Phase 6)
```powershell
# Perform semantic search via POST
Invoke-RestMethod -Method Post `
  -Uri "http://localhost:8000/api/repositories/3/search" `
  -ContentType "application/json" `
  -Body '{"query": "encrypt files with AES algorithm", "top_k": 5, "threshold": 0.20}' | ConvertTo-Json -Depth 5

# Perform semantic search via GET
Invoke-RestMethod -Method Get `
  -Uri "http://localhost:8000/api/repositories/3/search?query=encrypt+files&top_k=3" | ConvertTo-Json -Depth 5
```

---

## Semantic Code Search Architecture (Phase 6)

RepoMind's semantic code search pipeline executes real-time semantic retrieval over vector embeddings stored in PostgreSQL with pgvector:

```mermaid
flowchart LR
    A["User Natural Language Query\n('encrypt files with AES')"] --> B["Gemini Embeddings\ngemini-embedding-001 (384-d)\nL2 Normalized Vector"]
    B --> C["PostgreSQL 16 + pgvector\nCosine Distance Operator <=>\nJOIN CodeChunk & File"]
    C --> D["Similarity Filter & Rank\nsimilarity = 1.0 - distance\nsimilarity >= threshold (0.20)"]
    D --> E["Ranked Result List\nSymbol, File Path, Lines,\nScore & Full Code Chunk"]
```

### Cosine Similarity Metric
- Stored vectors and query vectors are $L_2$-normalized unit vectors ($\|\mathbf{u}\| = 1, \|\mathbf{v}\| = 1$).
- pgvector's cosine distance operator `<=>` computes:
  $$\text{dist}(\mathbf{u}, \mathbf{v}) = 1.0 - \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|} = 1.0 - \cos(\theta)$$
- RepoMind translates this directly to a bounded $[0, 1]$ cosine similarity score:
  $$\text{similarity} = \max(0.0, \min(1.0, 1.0 - \text{distance}))$$
- Chunks are sorted in descending order of similarity (`distance ASC`).
- Results falling below `threshold` (default `0.20`, customizable up to `1.00`) are automatically filtered out.

### Search API Endpoints

#### 1. `POST /api/repositories/{id}/search`
Accepts a JSON body with validation:
```json
{
  "query": "ransomware file encryption key generation",
  "top_k": 5,
  "threshold": 0.20
}
```

#### 2. `GET /api/repositories/{id}/search`
Accepts query parameters for quick debugging:
`GET /api/repositories/3/search?query=file+encryption&top_k=5&threshold=0.20`

#### Example Response
```json
{
  "repository_id": 3,
  "repository_name": "Ransomware-Simulation",
  "query": "encrypt files with AES algorithm",
  "total_results": 3,
  "top_k": 5,
  "threshold": 0.2,
  "results": [
    {
      "chunk_id": 21,
      "file_id": 14,
      "file_path": "modules/encryptor.py",
      "language": "python",
      "symbol_name": "encrypt_file",
      "start_line": 28,
      "end_line": 62,
      "content": "def encrypt_file(file_path: str, key: bytes):\n    ...",
      "similarity": 0.6842,
      "distance": 0.3158
    }
  ]
}
```

---

## Configurable LLM-Based RAG Assistant (Phase 7)

RepoMind's RAG Code Assistant enables natural-language developer exploration of codebases, answering questions strictly grounded in retrieved AST code chunks with structured file and line citations.

```mermaid
flowchart TD
    Q["Developer Question\n('Explain scholarship filtering logic')"] --> Ret["Semantic Code Search (Phase 6)\npgvector Cosine Distance <=>\nTop-K Chunks"]
    Ret --> Ctx["Compact Context Formatter\n[1] File: auth.py | Symbol: login | L20-45\nCode Content"]
    Ctx --> Prompt["System Prompt Enforcer\n- Strictly grounded in context\n- Anti-hallucination rules\n- Cite sources [1], [2]"]
    Prompt --> Factory{"LLM Provider Factory\n(Lazy Resolution)"}
    
    Factory -->|LLM_PROVIDER=gemini| P_Gemini["Google Gemini\ngemini-2.5-flash / official SDK"]
    Factory -->|LLM_PROVIDER=openai| P_OpenAI["OpenAI\ngpt-4o-mini / AsyncOpenAI"]
    Factory -->|LLM_PROVIDER=ollama| P_Ollama["Ollama (Local)\nllama3 / HTTP REST"]
    
    P_Gemini & P_OpenAI & P_Ollama --> Stream["Streaming Response (SSE)\nTokens + Grounded Citations"]
```

### Provider Configuration Instructions

Configure your desired provider in `backend/.env`. The application loads only the active provider dynamically:

#### 1. Google Gemini API (Default)
```ini
LLM_PROVIDER=gemini
GEMINI_API_KEY=AIzaSy...
GEMINI_MODEL=gemini-2.5-flash
```

#### 2. OpenAI API
```ini
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-proj-...
OPENAI_MODEL=gpt-4o-mini
```

#### 3. Ollama (Local Offline Models)
```ini
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3
```

#### RAG retrieval settings, evidence labelling and debugging

- Thresholds live in `backend/app/core/config.py`; `backend/.env.example` mirrors those defaults
  (`RAG_SIMILARITY_THRESHOLD=0.10`, `RAG_BROAD_QUERY_THRESHOLD=0.04`, `RAG_FALLBACK_MIN_SIMILARITY=0.05`).
  If you copied an older `.env.example` (it used `0.20`), update your `backend/.env`. The effective values are
  logged at startup.
- Search and the RAG assistant only use embeddings stored under `EMBEDDING_MODEL_NAME`. If a repository was embedded
  with a different model name, the assistant says so instead of reporting "no matching chunks".
- For broad questions (overview, architecture, tech stack, how to run) the context is labelled as: source code
  chunks `[n]` (verified code), README (fetched from GitHub at query time; set `RAG_README_FETCH_ENABLED=false` to
  disable) and repository metadata / file structure (names only). Specific questions still require retrieved code
  chunks, otherwise the assistant answers with the insufficient-evidence message without calling the LLM.
- Earlier refusals and error messages are removed from the conversation history sent to the LLM.
- Set `LOG_LEVEL=DEBUG` to log every retrieved chunk (id, file, symbol, lines, similarity). Prompts, chunk contents
  and API keys are never logged.

---

### RAG API Endpoints

#### 1. Ask Repository AI Assistant (`POST /api/repositories/{id}/chat`)
Supports both Server-Sent Events (SSE) streaming and standard non-streaming responses:

```powershell
# Non-streaming JSON answer
Invoke-RestMethod -Method Post `
  -Uri "http://localhost:8000/api/repositories/5/chat" `
  -ContentType "application/json" `
  -Body '{"question": "How does scholarship eligibility filtering work?", "top_k": 5, "stream": false}' | ConvertTo-Json -Depth 6

# Streaming SSE answer
Invoke-RestMethod -Method Post `
  -Uri "http://localhost:8000/api/repositories/5/chat" `
  -ContentType "application/json" `
  -Body '{"question": "Explain the architecture of this repository", "top_k": 5, "stream": true}'
```

##### Example Non-Streaming JSON Response:
```json
{
  "repository_id": 5,
  "repository_name": "ScholarPath-AI",
  "question": "How does scholarship eligibility filtering work?",
  "answer": "Based on [1], the scholarship filtering logic in `filterScholarships()` checks student GPA against merit criteria...",
  "model_provider": "gemini",
  "model_name": "gemini-2.5-flash",
  "sources": [
    {
      "chunk_id": 42,
      "file_path": "frontend/lib/scholarships.js",
      "symbol_name": "filterScholarships",
      "start_line": 35,
      "end_line": 68,
      "language": "javascript",
      "similarity": 0.672
    }
  ],
  "metrics": {
    "retrieval_ms": 32.4,
    "generation_ms": 580.1,
    "total_chunks_retrieved": 1
  }
}
```

#### 2. List LLM Providers (`GET /api/llm/providers`)
Returns supported providers, active provider, model identifiers, and availability without exposing secrets:
```powershell
Invoke-RestMethod -Method Get -Uri "http://localhost:8000/api/llm/providers" | ConvertTo-Json -Depth 5
```

#### 3. Provider Health Check (`GET /api/llm/health`)
Performs a lightweight availability check on the active LLM provider:
```powershell
Invoke-RestMethod -Method Get -Uri "http://localhost:8000/api/llm/health" | ConvertTo-Json -Depth 5
```

---

## Project Roadmap

- [x] **Phase 1: Project Foundation & Development Environment**
  - [x] Modular FastAPI structure (`core`, `api`, `models`, `schemas`, `services`, `db`)
  - [x] Dark-themed Next.js 16 dashboard with real-time backend health monitor
  - [x] Docker Compose setup with `pgvector/pgvector:pg16` and automated `vector` extension
  - [x] Multi-stack `.gitignore` and safe environment templates
- [x] **Phase 2: Database Model Design**
  - [x] SQLAlchemy ORM models (`Repository`, `File`, `CodeChunk`, `Embedding`)
  - [x] pgvector `Vector(384)` column support & cascading deletions
- [x] **Phase 3: GitHub Repository Ingestion**
  - [x] Shallow git clone engine with branch detection and safe temp storage
  - [x] Multi-language source file scanner excluding binaries, build artifacts, and dependencies
  - [x] `POST /api/repositories/import` and repository catalog APIs
  - [x] Full Next.js frontend integration with loading, success, and error states
- [x] **Phase 4: Tree-sitter AST Parsing & Code Chunking**
  - [x] Multi-language syntax tree parsing (Python, JavaScript, TypeScript, TSX)
  - [x] AST symbol chunking (functions, classes, methods, top-level blocks)
  - [x] Deduplication and safe idempotency during re-parsing
- [x] **Phase 5: Dense Vector Embeddings & pgvector Storage**
  - [x] Gemini embedding pipeline (`gemini-embedding-001`, 384 dimensions, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`)
  - [x] pgvector storage with uniqueness constraints (`chunk_id`, `model_name`)
  - [x] Batch vector generation and re-embedding support
- [x] **Phase 6: Semantic Code Search**
  - [x] Real-time query vector embedding with normalization
  - [x] pgvector cosine distance database queries (`Embedding.vector.cosine_distance`)
  - [x] Cosine similarity formula: `similarity = 1.0 - cosine_distance`
  - [x] Parameterized top_k ranking and similarity threshold filtering
  - [x] Next.js semantic search dashboard with repository selector, query chips, score badges, and copy code
- [x] **Phase 7: Configurable LLM-Based RAG Assistant**
  - [x] Extensible LLM Provider Abstraction (`BaseLLMProvider`, `LLMResponse`, `ProviderHealthStatus`)
  - [x] Multi-provider support: Google Gemini API, OpenAI API, and Ollama local models
  - [x] RAG pipeline: pgvector semantic retrieval + compact context generation + anti-hallucination system prompt
  - [x] Server-Sent Events (SSE) streaming endpoint (`POST /api/repositories/{id}/chat`)
  - [x] Provider discovery and lightweight health check endpoints (`GET /api/llm/providers`, `GET /api/llm/health`)
  - [x] Strict source citations with file paths, symbol names, line numbers, and similarity metrics
  - [x] Interactive Next.js dark-themed AI Code Assistant dashboard with streaming tokens, stop generation, and suggested questions
