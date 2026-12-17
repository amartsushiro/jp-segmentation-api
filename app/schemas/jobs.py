"""Pydantic schemas for asynchronous jobs."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class JobCreated(BaseModel):
    """Schema returned upon successful job creation."""

    job_id: str = Field(
        ..., description="Unique job identifier (UUID)"
    )
    status: Literal[
        "pending", "running", "completed", "failed"
    ] = Field(..., description="Current job status")


class JobStatus(BaseModel):
    """Schema representing detailed job status and results."""

    job_id: str = Field(
        ..., description="Unique job identifier (UUID)"
    )
    status: Literal[
        "pending", "running", "completed", "failed"
    ] = Field(..., description="Current execution status")
    stage: str | None = Field(
        None, description="Current processing stage"
    )
    result: dict[str, Any] | None = Field(
        None, description="Segmentation result output"
    )
    error: str | None = Field(
        None, description="Error message if failed"
    )
