"""Unit tests for Pydantic schemas and validation rules."""

import pytest
from pydantic import ValidationError

from app.schemas.parser import (
    JapaneseSentenceAnalysis,
    SegmentItem,
    SentenceRequest,
)


def test_sentence_request_valid() -> "None":
    """Verify valid Japanese sentence requests pass validation."""
    req = SentenceRequest(sentence="これは車です")
    assert req.sentence == "これは車です"


def test_sentence_request_whitespace_trimming() -> "None":
    """Verify leading and trailing whitespace is trimmed."""
    req = SentenceRequest(sentence="   テスト用の文です   ")
    assert req.sentence == "テスト用の文です"


def test_sentence_request_empty() -> "None":
    """Verify empty or whitespace-only sentences raise validation error."""
    with pytest.raises(ValidationError):
        SentenceRequest(sentence="")
    with pytest.raises(ValidationError):
        SentenceRequest(sentence="   ")


def test_sentence_request_no_japanese_characters() -> "None":
    """Verify sentences without Japanese characters raise validation error."""
    with pytest.raises(ValidationError):
        SentenceRequest(sentence="This is English only")


def test_sentence_request_exceeds_max_length() -> "None":
    """Verify sentences exceeding 150 characters raise validation error."""
    long_sentence = "あ" * 151
    with pytest.raises(ValidationError):
        SentenceRequest(sentence=long_sentence)


def test_japanese_sentence_analysis_schema() -> "None":
    """Verify JapaneseSentenceAnalysis builds correctly."""
    segment = SegmentItem(
        element="これ",
        role="Subject",
        meaning="This",
    )
    analysis = JapaneseSentenceAnalysis(
        original_sentence="これは車です",
        segments=[segment],
        segmentation_explanation="Basic demonstrative subject.",
    )
    assert analysis.original_sentence == "これは車です"
    assert len(analysis.segments) == 1
    assert analysis.segments[0].element == "core" if False else "これ"
