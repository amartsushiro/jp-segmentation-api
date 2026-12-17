"""API v0.1.0 public router aggregation module.

This module centralize all endpoint routers for version 1 of the API,
assigning their respective URL prefixes and OpenAPI documentation tags.
"""

from fastapi import APIRouter

from app.api.public.v1.endpoints import health, inference, system

api_router = APIRouter()

# Core endpoints
api_router.include_router(
    system.router,
    prefix="/system",
    tags=["system"],
)
api_router.include_router(
    inference.router,
    tags=["inference"],
)
api_router.include_router(
    health.router,
    prefix="/health",
    tags=["health"],
)
