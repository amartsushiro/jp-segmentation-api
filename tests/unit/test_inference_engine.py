"""Unit tests for ModelWrapper singleton and concurrency locking."""

import asyncio
import threading
from unittest.mock import MagicMock, patch

import pytest

from app.llm.inference_engine import ModelWrapper
from app.schemas.llm import BodyResponse


@pytest.fixture(autouse=True)
def reset_model_wrapper_instance() -> None:
    """Reset the singleton instance between tests."""
    ModelWrapper._instance = None
    ModelWrapper._initialized = False
    if not hasattr(ModelWrapper, "_lock"):
        ModelWrapper._lock = threading.Lock()


@patch("app.llm.inference_engine.Llama")
def test_model_wrapper_singleton(
    mock_llama_cls: MagicMock,
) -> None:
    """Verify ModelWrapper singleton pattern and parameter validation."""
    mock_llama_instance = MagicMock()
    mock_llama_cls.return_value = mock_llama_instance

    instance1 = ModelWrapper(
        model_path="test-model.gguf",
        n_gpu_layers=-1,
    )
    instance2 = ModelWrapper(
        model_path="test-model.gguf",
        n_gpu_layers=-1,
    )
    assert instance1 is instance2

    with pytest.raises(
        ValueError,
        match="ModelWrapper already implemented with other params",
    ):
        ModelWrapper(
            model_path="other-model.gguf",
            n_gpu_layers=-1,
        )


@patch("app.llm.inference_engine.Llama")
def test_model_wrapper_concurrency_and_generation(
    mock_llama_cls: MagicMock,
) -> None:
    """Verify generate concurrently with thread locking using llama.cpp."""
    mock_llama_instance = MagicMock()
    sample_json = (
        '{"original_sentence": "テスト", "segments": [], '
        '"segmentation_explanation": "test"}'
    )
    mock_llama_instance.return_value = {"choices": [{"text": sample_json}]}
    mock_llama_cls.return_value = mock_llama_instance

    wrapper = ModelWrapper(
        model_path="test-model.gguf",
        n_gpu_layers=-1,
    )

    params = BodyResponse(prompt="テスト", max_new_tokens=50)

    async def run_concurrent() -> tuple[str, str]:
        return await asyncio.gather(
            asyncio.to_thread(wrapper.generate, params),
            asyncio.to_thread(wrapper.generate, params),
        )

    results = asyncio.run(run_concurrent())

    assert len(results) == 2
    assert "テスト" in results[0]
    assert "テスト" in results[1]
    assert mock_llama_instance.call_count == 2
