"""Unit tests for result validator utilities."""

import pytest

from app.schemas.parser import JapaneseSentenceAnalysis, SegmentItem
from app.services.result_validator import _normalize_jp, validate_llm_dump


def test_normalize_jp() -> None:
    """Verify Unicode normalization (NFKC) and trimming."""
    raw = "  ＡＢＣｶﾀｶﾅ  "
    normalized = _normalize_jp(raw)
    assert normalized == "ABCカタカナ"


def test_validate_llm_dump_success() -> None:
    """Verify validation passes when segments reconstruct reference."""
    ref = "これは車です"
    analysis = JapaneseSentenceAnalysis(
        original_sentence=ref,
        segments=[
            SegmentItem(element="これ", role="Pronoun", meaning="This"),
            SegmentItem(element="は", role="Particle", meaning="Topic marker"),
            SegmentItem(element="車", role="Noun", meaning="Car"),
            SegmentItem(element="です", role="Copula", meaning="Is"),
        ],
        segmentation_explanation=(
            "Segmented into subject, particle, noun, copula."
        ),
    )
    assert validate_llm_dump(ref, analysis) is True


def test_validate_llm_dump_mismatch() -> None:
    """Verify validation returns False when segments do not match reference."""
    ref = "これは車です"
    analysis = JapaneseSentenceAnalysis(
        original_sentence=ref,
        segments=[
            SegmentItem(element="あれ", role="Pronoun", meaning="That"),
            SegmentItem(element="は", role="Particle", meaning="Topic marker"),
        ],
        segmentation_explanation="Incorrect segments.",
    )
    assert validate_llm_dump(ref, analysis) is False


def test_validate_llm_dump_empty_segments() -> None:
    """Verify ValueError is raised if segments list is empty."""
    ref = "これは車です"
    analysis = JapaneseSentenceAnalysis(
        original_sentence=ref,
        segments=[],
        segmentation_explanation="Empty segments.",
    )
    with pytest.raises(ValueError, match="contains no segments"):
        validate_llm_dump(ref, analysis)
