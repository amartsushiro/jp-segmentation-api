"""Integration tests for Japanese segmentation pipeline."""

import os
from collections.abc import Generator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM

from app.api.internal.v1.endpoints.model import parser_service
from app.core.config import settings
from app.llm.client import LLMClient
from app.llm.constants import LLMTemperature


class _StubChatModel(LLM):
    """Minimal chat model stand-in returning structured JSON payload.

    Captures the last prompt to verify template variable injection.
    """

    content: str
    last_prompt: Any = None

    @property
    def _llm_type(self) -> str:
        """Return stub LLM type identifier."""
        return "stub"

    def _call(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        """Record the incoming prompt and return mock model response."""
        self.last_prompt = prompt
        return self.content


@pytest.fixture
def clear_llm_cache() -> Generator[None, None, None]:
    """Clear cached LLM instances, parser chain, and LRU cache."""
    parser_service.chain = None
    parser_service._cache.clear()
    cache_clear = getattr(LLMClient.get_llm, "cache_clear", None)
    if callable(cache_clear):
        cache_clear()
    yield
    parser_service.chain = None
    parser_service._cache.clear()
    if callable(cache_clear):
        cache_clear()


def test_single_segmentation_pipeline_wiring(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    clear_llm_cache: None,
) -> None:
    """Verify endpoint -> service -> prompt -> parser -> JSON response."""
    valid_json_payload = (
        """
    {
        "original_sentence": "これはあお車です",
        "segments": [
          {"element": "これ", "role": "Pronoun", "meaning": "This"},
          {"element": "は", "role": "Particle", "meaning": "Topic marker"},
          {"element": "あお", "role": "Adjective", "meaning": "Blue"},
          {"element": "車", "role": "Noun", "meaning": "Car"},
          {"element": "です", "role": "Copula", "meaning": "Is"}
        ],
        "segmentation_explanation": "Broken down into """
        + "pronoun, particle, "
        + """adjective, noun, and copula."
    }
    """
    )
    stub_llm = _StubChatModel(content=valid_json_payload)
    monkeypatch.setattr(
        LLMClient,
        "get_llm",
        lambda self, temperature=LLMTemperature.GREEDY: stub_llm,
    )

    response = client.post(
        "/api/internal/v1/model/infer",
        json={"sentence": "これはあお車です"},
        headers={"X-Internal-Key": settings.internal_api_key},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["original_sentence"] == "これはあお車です"
    assert len(body["segments"]) == 5
    assert body["segments"][1]["role"] == "Particle"
    assert stub_llm.last_prompt is not None


def test_single_segmentation_rejects_malformed_llm_output(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    clear_llm_cache: None,
) -> None:
    """Verify invalid or non-JSON LLM output fails schema parsing."""
    stub_llm = _StubChatModel(content="not valid json at all")
    monkeypatch.setattr(
        LLMClient,
        "get_llm",
        lambda self, temperature=LLMTemperature.GREEDY: stub_llm,
    )

    response = client.post(
        "/api/internal/v1/model/infer",
        json={"sentence": "これは猫です"},
        headers={"X-Internal-Key": settings.internal_api_key},
    )

    assert response.status_code == 422


def test_batch_segmentation_preserves_order_across_pipeline(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    clear_llm_cache: None,
) -> None:
    """Verify batch endpoint runs pipeline for sentences in order."""
    sentences = ["これは猫です", "日本語を勉強しています"]

    class _OrderedStubChatModel(_StubChatModel):
        """Return sentence-specific payload based on prompt."""

        def _call(
            self,
            prompt: str,
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> str:
            prompt_text = str(prompt)
            matched = next(
                (s for s in sentences if s in prompt_text),
                sentences[0],
            )
            payload = (
                f'{{"original_sentence": "{matched}", '
                '"segments": [{"element": '
                f'"{matched}", "role": "Noun", '
                '"meaning": "test"}], '
                f'"segmentation_explanation": "Parsed {matched}"}}'
            )
            return payload

    stub_ordered = _OrderedStubChatModel(content="")
    monkeypatch.setattr(
        LLMClient,
        "get_llm",
        lambda self, temperature=LLMTemperature.GREEDY: stub_ordered,
    )

    response = client.post(
        "/api/internal/v1/model/infer-batch",
        json={"sentences": sentences},
        headers={"X-Internal-Key": settings.internal_api_key},
    )

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 2
    assert [item["original_sentence"] for item in results] == sentences


@pytest.mark.live_llm
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_LLM_TESTS") != "1",
    reason="Set RUN_LIVE_LLM_TESTS=1 for live LLM backend testing.",
)
def test_live_backend_segmentation_smoke(client: TestClient) -> None:
    """Optional smoke test against configured real LLM backend."""
    response = client.post(
        "/api/internal/v1/model/infer",
        json={"sentence": "これは猫です"},
        headers={"X-Internal-Key": settings.internal_api_key},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["original_sentence"] == "これは猫です"
    assert isinstance(body["segments"], list)
    assert len(body["segments"]) > 0
