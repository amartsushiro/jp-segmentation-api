"""Security validation from internal api key."""

import secrets

from fastapi import Header, HTTPException, status

from app.core.config import settings


def verify_internal_key(x_internal_key: str = Header(...)) -> None:
    """Validate the internal key header."""
    if not secrets.compare_digest(
        x_internal_key,
        settings.internal_api_key,
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden",
        )
