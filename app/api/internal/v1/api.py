"""API v0.1.0 internal router aggregation module.

This module centralize all endpoint routers for version 1 of the API,
assigning their respective URL prefixes and OpenAPI documentation tags.
"""

from fastapi import APIRouter

from app.api.internal.v1.endpoints import model

api_router = APIRouter()

api_router.include_router(
    model.router,
    prefix="/model",
    tags=["model"],
    include_in_schema=False,
)
