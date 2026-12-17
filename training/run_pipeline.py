"""Run fine-tuning pipeline utility."""

import subprocess
import sys
from pathlib import Path

from loguru import logger

TRAINING_DIR = Path(__file__).resolve().parent

STEPS = [
    "01_prepare_dataset.py",
    "02_train_lora.py",
    "03_fuse_model.py",
    "04_export_gguf.py",
]


def main() -> None:
    """Entry point for pipeline."""
    logger.info("=== Running Fine-Tunning ===")
    for step in STEPS:
        script_path = TRAINING_DIR / step
        logger.info(f"=== Starting {step} ===")
        result = subprocess.run([sys.executable, str(script_path)])
        if result.returncode != 0:
            logger.error(f"Failed {step}. Pipeline stopped.")
            sys.exit(result.returncode)
    logger.info("Pipeline finished.")


if __name__ == "__main__":
    main()
