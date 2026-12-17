"""Evaluation configuration constants."""

from pathlib import Path
from app.core.config import settings

BASE_DIR = Path(__file__).resolve().parent.parent
GOLDEN_DATASET_PATH = BASE_DIR / "evals" / "golden_dataset.jsonl"

_raw_model_path = Path(settings.model_path)
MODEL_PATH = (
    BASE_DIR / _raw_model_path
    if not _raw_model_path.is_absolute()
    else _raw_model_path
)
model_path = MODEL_PATH
