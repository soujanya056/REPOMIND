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
    The embedding model loads on demand when first needed,
    allowing the API server to start without waiting for model initialization.
    """
    effective = settings.describe_retrieval_config()
    logger.info("Effective retrieval/LLM configuration: %s", effective)

    if effective["rag_broad_threshold"] > effective["rag_threshold"]:
        logger.warning(
            "RAG_BROAD_QUERY_THRESHOLD (%.2f) is higher than RAG_SIMILARITY_THRESHOLD (%.2f); "
            "broad questions will be stricter than specific ones.",
            effective["rag_broad_threshold"], effective["rag_threshold"],
        )

    logger.info("Embedding model will be loaded on demand.")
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
