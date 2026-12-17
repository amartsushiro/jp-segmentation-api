"""Unit tests for JapaneseParserService and retry logic."""

from unittest.mock import MagicMock, patch

import pytest

from app.schemas.parser import JapaneseSentenceAnalysis, SegmentItem
from app.services.parser_service import JapaneseParserService


@patch("app.services.parser_service.LLMClient")
def test_japanese_parser_service_analyze_success(
    mock_llm_client_cls: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify JapaneseParserService analyze successfully returns analysis."""
    mock_client = MagicMock()
    mock_llm_client_cls.return_value = mock_client

    mock_chain = MagicMock()
    analysis = JapaneseSentenceAnalysis(
        original_sentence="これは車です",
        segments=[SegmentItem(element="これ", role="Pronoun", meaning="This")],
        segmentation_explanation="Test explanation",
    )
    mock_chain.invoke.return_value = analysis

    service = JapaneseParserService()
    monkeypatch.setattr(
        service,
        "_run_chain",
        lambda t: setattr(service, "chain", mock_chain),
    )

    result = service.analyze("これは車です")
    assert result == analysis
    mock_chain.invoke.assert_called_once_with({"sentence": "これは車です"})


@patch("app.services.parser_service.LLMClient")
def test_japanese_parser_service_analyze_uninitialized_chain(
    mock_llm_client_cls: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RuntimeError is raised if chain is not initialized."""
    service = JapaneseParserService()
    service.chain = None
    monkeypatch.setattr(
        service,
        "_run_chain",
        lambda t: setattr(service, "chain", None),
    )

    with pytest.raises(RuntimeError, match="chain has not initialized"):
        service.analyze("test")
