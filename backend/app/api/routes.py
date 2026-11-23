from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.llm import router as llm_router
from app.api.repositories import router as repositories_router
from app.db.session import get_db
from app.schemas.health import DatabaseHealthResponse, HealthResponse

api_router = APIRouter()


@api_router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Return health status of the RepoMind backend service."""
    return HealthResponse(
        status="healthy",
        service="RepoMind Backend"
    )


@api_router.get("/health/db", response_model=DatabaseHealthResponse, tags=["Health"])
def db_health_check(db: Session = Depends(get_db)) -> DatabaseHealthResponse:
    """Check database connectivity using SQLAlchemy text('SELECT 1')."""
    try:
        result = db.execute(text("SELECT 1")).scalar()
        if result == 1:
            return DatabaseHealthResponse(
                status="healthy",
                database="connected",
                result=result,
                error=None
            )
        return DatabaseHealthResponse(
            status="unhealthy",
            database="unexpected_result",
            result=result,
            error=f"Expected 1 but received {result}"
        )
    except Exception as exc:
        return DatabaseHealthResponse(
            status="unhealthy",
            database="disconnected",
            result=None,
            error=str(exc)
        )


# Include repository management & ingestion routes
api_router.include_router(repositories_router)
# Include LLM provider & health routes
api_router.include_router(llm_router)
