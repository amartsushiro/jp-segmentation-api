"""Health and readiness probe endpoints for the application."""

from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, status

from app.llm.client import check_gcp_status

router = APIRouter()


@router.get("/health", status_code=status.HTTP_200_OK)
async def liveness_check() -> dict[str, str]:
    """Verify that the application process is alive and responding.

    Returns:
        Liveness status and the current UTC timestamp in ISO 8601 format.
    """
    return {"status": "alive", "timestamp": datetime.now(UTC).isoformat()}


@router.get("/ready", status_code=status.HTTP_200_OK)
async def readines_check() -> dict[str, Any]:
    """Verify that required external dependencies are ready to serve traffic.

    Raises:
        HTTPException: If the GCP dependency is not in a ready. (HTTP 503).

    Returns:
        Readiness status along with diagnostic details for dependencies.
    """
    gcp_status = check_gcp_status()

    if gcp_status.get("status") != "ready":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "message": "GCP Service connection failed",
                "dependency_diagnostic": gcp_status,
            },
        )

    return {"status": "ready", "dependencies": {"GCP": gcp_status}}
