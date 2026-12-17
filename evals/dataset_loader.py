"""Dataset loader for evaluation."""

import json
from pathlib import Path
from typing import Any

from evals.config import GOLDEN_DATASET_PATH


def load_golden_dataset(
    path: Path | str = GOLDEN_DATASET_PATH,
) -> list[dict[str, Any]]:
    """Load golden dataset for evaluation."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Golden dataset not found at: {path}"
        )

    samples: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples
