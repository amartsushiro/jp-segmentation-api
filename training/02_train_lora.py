"""LoRA finetuning using MLX_LM."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from training.utils import (
    load_config,
    validate_jsonl_dataset,
)


def next_version(versions_dir: Path) -> int:
    """Calculate next available version number under models/versions."""
    versions_dir.mkdir(parents=True, exist_ok=True)
    versions = []
    for d in versions_dir.iterdir():
        if not d.is_dir():
            continue
        m = re.fullmatch(r"v(\d+)", d.name)
        if m:
            versions.append(int(m.group(1)))
    return max(versions, default=0) + 1


def resolve_output_dirs(cfg: dict[str, Any]) -> tuple[Path, Path, int]:
    """Resolve versioned output directory paths under models/versions/vN/.

    Returns:
        version_dir: Path to models/versions/vN
        adapter_dir: Path to models/versions/vN/adapters
        version: Integer version number
    """
    versions_base = Path("models") / "versions"
    version = next_version(versions_base)
    version_dir = versions_base / f"v{version}"
    adapter_dir = version_dir / "adapters"
    return version_dir, adapter_dir, version


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def write_meta_json(
    version_dir: Path,
    version: int,
    model_id: str,
    train_path: str,
    cfg: dict[str, Any],
) -> None:
    """Write training metadata to meta.json in the version directory."""
    version_dir.mkdir(parents=True, exist_ok=True)
    dataset_hash = compute_file_sha256(train_path)
    meta_data = {
        "version": f"v{version}",
        "date": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "dataset": {
            "train_path": train_path,
            "hash_sha256": dataset_hash,
        },
        "hyperparameters": {
            "lora": cfg.get("lora", {}),
            "trainer": cfg.get("trainer", {}),
            "data": cfg.get("data", {}),
        },
    }
    meta_path = version_dir / "meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_data, f, indent=2, ensure_ascii=False)
    logger.info("Metadata saved to {}", meta_path)


def ensure_valid_jsonl(data_dir: Path, val_path: Path) -> None:
    """Ensure valid.jsonl exists for dataset loading."""
    valid_path = data_dir / "valid.jsonl"
    if val_path.exists() and not valid_path.exists():
        try:
            valid_path.symlink_to(val_path.name)
        except OSError:
            valid_path.write_text(
                val_path.read_text(encoding="utf-8"), encoding="utf-8"
            )


def train_mlx(
    cfg: dict[str, Any], model_id: str, train_path: str, adapter_dir: Path
) -> None:
    """Train model using MLX Metal acceleration."""
    data_dir = Path(train_path).parent
    ensure_valid_jsonl(data_dir, Path(cfg["data"]["val_path"]))
    adapter_dir.mkdir(parents=True, exist_ok=True)

    epochs = cfg["trainer"].get("num_train_epochs", 3)
    iters = max(200, epochs * 150)  # antes (200, epochs * 150)

    logger.info(
        "Starting MLX training (Metal/MPS) for model: {}",
        model_id,
    )
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        model_id,
        "--data",
        str(data_dir),
        "--train",
        "--batch-size",
        "1",
        "--iters",
        str(iters),
        "--learning-rate",
        str(cfg["trainer"].get("learning_rate", 2e-4)),
        "--steps-per-eval",
        "100",
        "--save-every",
        "100",
        "--max-seq-length",
        str(cfg["data"].get("max_length", 1024)),
        "--adapter-path",
        str(adapter_dir),
        "--seed",
        "0",
        "--num-layers",
        "-1",
        "--fine-tune-type",
        "lora",
        "--optimizer",
        "adamw",
        "--grad-checkpoint",
    ]
    subprocess.run(cmd, check=True)
    logger.info("MLX adapter saved to {}", adapter_dir)


def main(config_path: str) -> None:
    """Run LoRA training pipeline."""
    cfg = load_config(config_path)
    train_path = cfg["data"]["train_path"]
    validate_jsonl_dataset(train_path)

    model_id = cfg["model_id"]
    version_dir, adapter_dir, version = resolve_output_dirs(cfg)
    logger.info("Automatic version: v{} (Path: {})", version, version_dir)

    # Ensure version subdirectories exist
    version_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (version_dir / "fused").mkdir(parents=True, exist_ok=True)
    (version_dir / "gguf").mkdir(parents=True, exist_ok=True)

    # Write meta.json
    write_meta_json(version_dir, version, model_id, train_path, cfg)

    use_mlx = (
        sys.platform == "darwin"
        and os.getenv("TRAINING_DEVICE", "").lower() != "cpu"
    )
    if use_mlx:
        logger.info(
            "macOS detected: using Apple MLX with Metal/MPS acceleration."
        )
        train_mlx(cfg, model_id, train_path, adapter_dir)
    else:
        logger.error("macOS not detected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="training/config.yaml")
    args = parser.parse_args()
    main(args.config)
