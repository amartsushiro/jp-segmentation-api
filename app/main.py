"""Main application entry point.

This module initializes the FastAPI application instance, loads global
configurations, and mounts the primary API routers.
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI

from app.api.internal.v1.api import api_router as internal_api_router
from app.api.public.v1.api import api_router as public_api_router
from app.core.config import settings
from app.core.database import Base, engine


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize database tables and preload LLM model on startup."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    
    try:
        from app.api.internal.v1.endpoints.model import parser_service
        parser_service.llm.get_llm()
    except Exception as e:
        print(f"Warning: Failed to preload LLM model on startup: {e}")

    yield


app = FastAPI(title=settings.app_title, lifespan=lifespan)

# Public API v1 router
app.include_router(public_api_router, prefix="/api/v1")

# Internal api v1 routes
app.include_router(
    internal_api_router,
    prefix="/api/internal/v1",
    include_in_schema=False,
)
