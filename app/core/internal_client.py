"""Internal shared client with header key."""

import httpx

from app.core.config import settings

internal_client = httpx.AsyncClient(
    base_url=settings.internal_base_url,
    headers={"X-Internal-Key": settings.internal_api_key},
    timeout=60.0,
)
