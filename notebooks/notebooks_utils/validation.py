"""Benchmark result schema validation utilities."""

from typing import List, Optional
import pandas as pd


def validate_benchmark_schema(
    df: pd.DataFrame,
    required_columns: Optional[List[str]] = None,
) -> bool:
    """Validate that the benchmark DataFrame contains required columns."""
    if df.empty:
        raise ValueError("DataFrame is empty.")

    if required_columns is None:
        required_columns = [
            "config",
            "tokens_per_s",
            "json_valid_pct",
            "segmentation_valid_pct",
            "sudachi_score_pct",
            "vram_gen_mb",
        ]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns in DataFrame: {missing}"
        )
    return True
