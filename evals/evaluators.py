"""Evaluation prediction matchers."""

import json
from typing import Any
from sudachipy import Dictionary, SplitMode

_sudachi_tokenizer = None


def get_sudachi_tokenizer() -> Any:
    """Get or initialize the shared SudachiPy tokenizer instance."""
    global _sudachi_tokenizer
    if _sudachi_tokenizer is None:
        _sudachi_tokenizer = Dictionary().create()
    return _sudachi_tokenizer


def get_boundaries(tokens: list[str]) -> set[int]:
    """Get cumulative end character indices for a list of tokens."""
    bounds = set()
    curr = 0
    for t in tokens:
        curr += len(t)
        bounds.add(curr)
    return bounds


def compute_boundary_f1(
    sudachi_tokens: list[str], pred_tokens: list[str]
) -> float:
    """Compute F1-score of word boundaries between Sudachi and prediction."""
    b_gold = get_boundaries(sudachi_tokens)
    b_pred = get_boundaries(pred_tokens)

    if not b_gold or not b_pred:
        return 0.0

    intersection = b_gold.intersection(b_pred)
    precision = len(intersection) / len(b_pred) if b_pred else 0.0
    recall = len(intersection) / len(b_gold) if b_gold else 0.0

    if precision + recall == 0:
        return 0.0
    return 2.0 * (precision * recall) / (precision + recall)


def evaluate_prediction(
    prediction_str: str, golden: dict[str, Any]
) -> dict[str, Any]:
    """Evaluate prediction against golden sample."""
    result: dict[str, Any] = {
        "valid_json": False,
        "exact_match": False,
        "segments_match": False,
        "reconstruction_match": False,
        "segment_score": 0.0,
        "sudachi_score": 0.0,
    }

    try:
        pred_json = json.loads(prediction_str)
        result["valid_json"] = True
    except json.JSONDecodeError:
        return result

    pred_segments = pred_json.get("segments", [])
    gold_segments = golden.get("segments", [])

    # Verify original sentence reconstruction
    pred_reconstructed = "".join(
        seg.get("element", "") for seg in pred_segments
    )
    gold_reconstructed = "".join(
        seg.get("element", "") for seg in gold_segments
    )
    if pred_reconstructed == gold_reconstructed and gold_reconstructed != "":
        result["reconstruction_match"] = True

    # Flexible segment matching based on element overlap
    pred_elements = [p.get("element", "") for p in pred_segments]
    gold_elements = [g.get("element", "") for g in gold_segments]

    common_elements = set(pred_elements).intersection(set(gold_elements))
    total_elements = set(pred_elements).union(set(gold_elements))

    if total_elements:
        result["segment_score"] = len(common_elements) / len(total_elements)
    else:
        result["segment_score"] = 0.0

    # SudachiPy morphological boundary F1 evaluation (Mode B)
    original_sentence = golden.get("original_sentence", pred_reconstructed)
    if original_sentence and pred_elements:
        try:
            tokenizer = get_sudachi_tokenizer()
            morphemes = tokenizer.tokenize(original_sentence, SplitMode.B)
            sudachi_words = [m.surface() for m in morphemes]

            result["sudachi_score"] = compute_boundary_f1(
                sudachi_words, pred_elements
            )
        except Exception:
            result["sudachi_score"] = 0.0

    # Flexible segment match if coverage >= 70% and reconstruction matches
    if result["reconstruction_match"] and result["segment_score"] >= 0.7:
        result["segments_match"] = True

    if (
        result["valid_json"]
        and result["segments_match"]
        and result["reconstruction_match"]
    ):
        result["exact_match"] = True

    return result
