"""Unit tests for system metadata API endpoints."""

from fastapi.testclient import TestClient


def test_model_info_returns_200_and_metadata(client: TestClient) -> None:
    """Verify model-info endpoint returns 200 with engine stats."""
    response = client.get("/api/v1/system/model-info")

    assert response.status_code == 200
    body = response.json()
    assert "llm_provider" in body
    assert "model_path" in body
    assert "n_gpu_layers" in body
    assert "n_ctx" in body
    assert "backend_details" in body
    assert "cache_stats" in body
    assert "currsize" in body["cache_stats"]
    assert "maxsize" in body["cache_stats"]
    assert body["cache_stats"]["maxsize"] == 256
