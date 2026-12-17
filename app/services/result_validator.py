"""Result validation services for Japanese text analysis pipeline.

This module provides validation utilities to ensure that structured LLM
analysis outputs correctly reconstruct the original reference sentences
after appropiate Japanese text normalization.
"""

import unicodedata
from typing import Literal

from loguru import logger

from app.schemas.parser import JapaneseSentenceAnalysis


def _normalize_jp(
    text: str,
    form: Literal["NFC", "NFD", "NFKC", "NFKD"] = "NFKC",
) -> str:
    """Normalize Japanese text and strip surrounding whitespace.

    Applies Unicode normalization to the input so that visually equivalent
    characters (for example, full-width and half-width forms) compare as
    equal. Leading and trailing whitespace is removed from the result.

    Args:
        text: The Japanese text to normalize.
        form: The Unicode normalization form to apply. Must be one of
            ``"NFC"``, ``"NFD"``, ``"NFKC"``, or ``"NFKD"``. Defaults to
            ``"NFKC"``.

    Returns:
        The normalized text with leading and trailing whitespace removed.
    """
    return unicodedata.normalize(form, text).strip()


def validate_llm_dump(
    reference: str,
    llm_out: JapaneseSentenceAnalysis,
) -> bool:
    """Check that the segments produced by the LLM reconstruct the reference.

    Concatenates the ``element`` field of every segment in the LLM output
    and compares the result with the reference sentence after both have
    been normalized. If the output has no segments, an error is raised.
    If the texts differ, the LLM output is printed and an error is logged.

    Args:
        reference: The original Japanese sentence that the LLM was asked
            to analyze.
        llm_out: The structured analysis returned by the LLM, containing
            a list of segments.

    Returns:
        ``True`` if the normalized reference matches the concatenated
        segment elements, ``False`` otherwise.

    Raises:
        ValueError: If ``llm_out`` contains no segments.
    """
    out_dict = llm_out.model_dump()
    out_sentence = []

    if not out_dict["segments"]:
        raise ValueError("The LLM output contains no segments to validate.")

    for segment in out_dict["segments"]:
        out_sentence.append(segment["element"])

    cleaned_sent = "".join(out_sentence)

    if _normalize_jp(reference) != _normalize_jp(cleaned_sent):
        logger.error(
            "Reconstructed sentence does not match the reference. "
            "reference={!r}, reconstructed={!r}",
            reference,
            cleaned_sent,
        )
        return False
    return True
