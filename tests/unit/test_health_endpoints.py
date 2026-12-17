"""Unit tests for health check API endpoints."""

import pytest
from fastapi.testclient import TestClient


def test_health_liveness_returns_200(client: TestClient) -> None:
    """Verify liveness endpoint returns 200."""
    response = client.get("/api/v1/health/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "alive"
    assert "timestamp" in body


def test_ready_returns_200_when_gcp_check_succeeds(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ready endpoint returns 200 on success."""
    expected_gcp_status = {
        "status": "ready",
        "model": "gemini-2.5-flash",
        "project": "test-project",
        "location": "us-central1",
        "auth_type": "Google Auth / ADC",
        "latency_ms": 12.5,
        "error": None,
    }
    monkeypatch.setattr(
        "app.api.public.v1.endpoints.health.check_gcp_status",
        lambda: expected_gcp_status,
    )

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "dependencies": {
            "GCP": expected_gcp_status,
        },
    }


def test_ready_returns_503_when_gcp_check_fails(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ready endpoint returns 503 on failure."""
    monkeypatch.setattr(
        "app.api.public.v1.endpoints.health.check_gcp_status",
        lambda: {
            "status": "failed",
            "model": "gemini-2.5-flash",
            "project": "test-project",
            "location": "us-central1",
            "latency_ms": 5.0,
            "error": "Credentials not found",
        },
    )

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
