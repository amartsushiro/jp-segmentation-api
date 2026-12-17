"""Repository for creating, reading, and updating job records."""

from typing import Any
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from app.models.jobs import Job


class JobsRepository:
    """Repository methods for Job CRUD operations."""

    async def get(self, db: AsyncSession, job_id: str) -> Job | None:
        """Retrieve a job by its unique ID."""
        result = await db.execute(select(Job).where(Job.id == job_id))
        return result.scalars().first()

    async def get_by_idempotency_key(
        self, db: AsyncSession, idempotency_key: str
    ) -> Job | None:
        """Retrieve a job by idempotency key."""
        result = await db.execute(
            select(Job).where(Job.idempotency_key == idempotency_key)
        )
        return result.scalars().first()

    async def create(
        self,
        db: AsyncSession,
        input_data: dict[str, Any],
        idempotency_key: str | None = None,
        status: str = "pending",
        stage: str = "queued",
    ) -> Job:
        """Create and persist a new job record."""
        job_id = str(uuid4())
        job = Job(
            id=job_id,
            status=status,
            stage=stage,
            input=input_data,
            idempotency_key=idempotency_key,
        )
        db.add(job)
        await db.commit()
        await db.refresh(job)
        return job

    async def update(
        self,
        db: AsyncSession,
        job: Job,
        status: str | None = None,
        stage: str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> Job:
        """Update job attributes and commit changes."""
        if status is not None:
            job.status = status
        if stage is not None:
            job.stage = stage
        if result is not None:
            job.result = result
        if error is not None:
            job.error = error
        await db.commit()
        await db.refresh(job)
        return job


jobs_repo = JobsRepository()
