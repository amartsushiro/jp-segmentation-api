"""Unit tests for inference and jobs API endpoints."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.schemas.parser import JapaneseSentenceAnalysis, SegmentItem


def _sample_analysis(
    sentence: str = "これは猫です",
) -> JapaneseSentenceAnalysis:
    """Build a valid schema instance for unit test stubs."""
    return JapaneseSentenceAnalysis(
        original_sentence=sentence,
        segments=[
            SegmentItem(
                element="これ",
                role="Subject",
                meaning="This",
            ),
            SegmentItem(
                element="は",
                role="Particle",
                meaning="Topic marker",
            ),
            SegmentItem(
                element="猫",
                role="Noun",
                meaning="Cat",
            ),
            SegmentItem(
                element="です",
                role="Copula",
                meaning="Is",
            ),
        ],
        segmentation_explanation="Sample morphological explanation",
    )


def test_create_job_and_get_job_success(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify creating a single inference job and retrieving its status."""
    analysis = _sample_analysis("これは猫です")
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = analysis.model_dump()

    monkeypatch.setattr(
        "app.api.public.v1.endpoints.inference.internal_client.post",
        AsyncMock(return_value=mock_response),
    )

    response = client.post(
        "/api/v1/inference",
        json={"sentence": "これは猫です"},
        headers={"Idempotency-Key": "550e8400-e29b-41d4-a716-446655440000"},
    )

    assert response.status_code == 202
    data = response.json()
    assert "job_id" in data
    assert data["status"] == "completed"

    job_id = data["job_id"]
    status_response = client.get(f"/api/v1/inference/{job_id}")
    assert status_response.status_code == 200
    status_data = status_response.json()
    assert status_data["job_id"] == job_id
    assert status_data["status"] == "completed"
    assert status_data["result"]["original_sentence"] == "これは猫です"


def test_create_job_idempotency_reuse(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify a request with the same Idempotency-Key returns existing job."""
    analysis = _sample_analysis("テスト")
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = analysis.model_dump()

    post_mock = AsyncMock(return_value=mock_response)
    monkeypatch.setattr(
        "app.api.public.v1.endpoints.inference.internal_client.post",
        post_mock,
    )

    key = "123e4567-e89b-12d3-a456-426614174000"

    response1 = client.post(
        "/api/v1/inference",
        json={"sentence": "テスト"},
        headers={"Idempotency-Key": key},
    )
    assert response1.status_code == 202
    job_id_1 = response1.json()["job_id"]

    # Second request with same idempotency key should reuse existing
    # job without calling internal client again.
    response2 = client.post(
        "/api/v1/inference",
        json={"sentence": "テスト"},
        headers={"Idempotency-Key": key},
    )
    assert response2.status_code == 202
    job_id_2 = response2.json()["job_id"]

    assert job_id_1 == job_id_2
    assert post_mock.call_count == 1
