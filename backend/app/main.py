import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.api.routes import api_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("repomind")
# Child loggers (repomind.rag, repomind.search, repomind.llm.gemini, ...) inherit this level.
logger.setLevel(getattr(logging, str(settings.LOG_LEVEL).upper(), logging.INFO))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Warms up the SentenceTransformer embedding model at startup so user
    queries do not suffer from cold-start PyTorch model loading latency.
    """
    effective = settings.describe_retrieval_config()
    logger.info("Effective retrieval/LLM configuration: %s", effective)
    if effective["rag_broad_threshold"] > effective["rag_threshold"]:
        logger.warning(
            "RAG_BROAD_QUERY_THRESHOLD (%.2f) is higher than RAG_SIMILARITY_THRESHOLD (%.2f); "
            "broad questions will be stricter than specific ones.",
            effective["rag_broad_threshold"], effective["rag_threshold"],
        )
    try:
        from app.services.embedding_service import get_embedding_model
        logger.info("Warming up SentenceTransformer embedding model (%s)...", settings.EMBEDDING_MODEL_NAME)
        get_embedding_model(settings.EMBEDDING_MODEL_NAME)
        logger.info("Embedding model pre-loaded successfully. Ready for low-latency retrieval.")
    except Exception as exc:
        logger.warning("Could not warm up embedding model on startup: %s", exc)
    yield


# Initialize FastAPI application
app = FastAPI(
    title=settings.PROJECT_NAME,
    description=settings.DESCRIPTION,
    version=settings.VERSION,
    lifespan=lifespan,
)

# Configure frontend-backend communication (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Homepage API
@app.get("/", tags=["General"])
def home():
    return {
        "message": f"Welcome to {settings.PROJECT_NAME}",
        "status": "running",
        "version": settings.VERSION
    }


# Include modular API routers (exposes /api/health and /api/health/db)
app.include_router(api_router, prefix=settings.API_V1_STR)
