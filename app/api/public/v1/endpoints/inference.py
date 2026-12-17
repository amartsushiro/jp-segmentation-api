"""Public HTTP endpoints for asynchronous inference."""

import uuid
from typing import Literal, cast

from fastapi import APIRouter, Depends, Header, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.internal_client import internal_client
from app.repositories.jobs import jobs_repo
from app.schemas.jobs import JobCreated, JobStatus
from app.schemas.parser import BatchSentenceRequest, SentenceRequest

router = APIRouter()


def validate_idempotency_key(
    idempotency_key: str = Header(..., alias="Idempotency-Key"),
) -> str:
    """Validate that Idempotency-Key header is present and valid UUID."""
    if not idempotency_key or not idempotency_key.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Idempotency-Key header cannot be empty",
        )
    try:
        uuid.UUID(idempotency_key)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Idempotency-Key header must be a valid UUID",
        )
    return idempotency_key


@router.post(
    "/inference",
    response_model=JobCreated,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Create single sentence segmentation job",
)
async def create_job(
    payload: SentenceRequest,
    db: AsyncSession = Depends(get_db),
    idempotency_key: str = Depends(validate_idempotency_key),
) -> JobCreated:
    """Create a new single sentence inference job."""
    existing = await jobs_repo.get_by_idempotency_key(db, idempotency_key)
    if existing:
        return JobCreated(
            job_id=existing.id,
            status=cast(
                Literal["pending", "running", "completed", "failed"],
                existing.status,
            ),
        )

    job = await jobs_repo.create(
        db,
        input_data=payload.model_dump(),
        idempotency_key=idempotency_key,
        status="running",
        stage="processing",
    )

    try:
        response = await internal_client.post(
            "/api/internal/v1/model/infer",
            json=payload.model_dump(),
        )
        if response.status_code == 200:
            await jobs_repo.update(
                db,
                job,
                status="completed",
                stage="finished",
                result=response.json(),
            )
        else:
            await jobs_repo.update(
                db,
                job,
                status="failed",
                stage="error",
                error=response.text,
            )
    except Exception as e:
        await jobs_repo.update(
            db,
            job,
            status="failed",
            stage="error",
            error=str(e),
        )

    return JobCreated(
        job_id=job.id,
        status=cast(
            Literal["pending", "running", "completed", "failed"],
            job.status,
        ),
    )


@router.get(
    "/inference/{job_id}",
    response_model=JobStatus,
    summary="Get single or batch job status",
)
async def get_job(
    job_id: str,
    db: AsyncSession = Depends(get_db),
) -> JobStatus:
    """Retrieve job status, stage, and result by job ID."""
    job = await jobs_repo.get(db, job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found",
        )
    return JobStatus(
        job_id=job.id,
        status=cast(
            Literal["pending", "running", "completed", "failed"],
            job.status,
        ),
        stage=job.stage,
        result=job.result,
        error=job.error,
    )


@router.post(
    "/inference-batch",
    response_model=JobCreated,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Create batch sentence segmentation job",
)
async def create_job_batch(
    payload: BatchSentenceRequest,
    db: AsyncSession = Depends(get_db),
    idempotency_key: str = Depends(validate_idempotency_key),
) -> JobCreated:
    """Create a new batch sentence inference job."""
    existing = await jobs_repo.get_by_idempotency_key(db, idempotency_key)
    if existing:
        return JobCreated(
            job_id=existing.id,
            status=cast(
                Literal["pending", "running", "completed", "failed"],
                existing.status,
            ),
        )

    job = await jobs_repo.create(
        db,
        input_data=payload.model_dump(),
        idempotency_key=idempotency_key,
        status="running",
        stage="processing",
    )

    try:
        response = await internal_client.post(
            "/api/internal/v1/model/infer-batch",
            json=payload.model_dump(),
        )
        if response.status_code == 200:
            await jobs_repo.update(
                db,
                job,
                status="completed",
                stage="finished",
                result=response.json(),
            )
        else:
            await jobs_repo.update(
                db,
                job,
                status="failed",
                stage="error",
                error=response.text,
            )
    except Exception as e:
        await jobs_repo.update(
            db,
            job,
            status="failed",
            stage="error",
            error=str(e),
        )

    return JobCreated(
        job_id=job.id,
        status=cast(
            Literal["pending", "running", "completed", "failed"],
            job.status,
        ),
    )
