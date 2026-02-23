import logging
from datetime import datetime, timezone
from fastapi import APIRouter

from Ingestion.schemas.schemas import ApiResponse
from Ingestion.database.mongo import mongodb

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health")
async def health_check():
    """
    Health check endpoint.
    Verifies the API is running and MongoDB is reachable.
    """
    health = {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "services": {},
    }

    # Check MongoDB connectivity
    try:
        await mongodb.db.command("ping")
        health["services"]["mongodb"] = "connected"
    except Exception as e:
        health["status"] = "degraded"
        health["services"]["mongodb"] = f"error: {str(e)}"
        logger.warning(f"MongoDB health check failed: {e}")

    status_code = 200 if health["status"] == "healthy" else 503

    return ApiResponse(
        status_code=status_code,
        message=health["status"],
        data=health,
    )
