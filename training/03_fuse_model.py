"""Fuse MLX LoRA adapters into base model."""

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from loguru import logger

from training.utils import fix_tokenizer_config, load_config


def get_latest_adapter_dir(cfg: dict[str, Any]) -> Path:
    """Get the latest adapter directory for fusion.

    Adapter directory for fusion under models/versions/vN/adapters
    Scans versioned directories (v1, v2, etc.).

    Args:
        cfg: Configuration dictionary.

    Returns:
        Path to the latest adapters directory.
    """
    versions_base = Path("models") / "versions"
    versions_base.mkdir(parents=True, exist_ok=True)

    versions = []
    for d in versions_base.iterdir():
        if not d.is_dir():
            continue
        m = re.fullmatch(r"v(\d+)", d.name)
        if m:
            versions.append((int(m.group(1)), d))

    if not versions:
        adpt = Path(cfg["output"]["adapter_dir"])
        return adpt

    versions.sort(key=lambda x: x[0])
    latest_version_dir = versions[-1][1]
    adapter_dir = latest_version_dir / "adapters"
    return adapter_dir


def fuse_mlx_adapter(model_id: str, adapter_dir: Path) -> None:
    """Fuse MLX LoRA adapters into the base model.

    Uses mlx_lm.

    Args:
        model_id: Identifier or path of the base model.
        adapter_dir: Path to the trained LoRA adapter directory
            (models/versions/vN/adapters).
    """
    version_dir = adapter_dir.parent
    fused_dir = version_dir / "fused"
    fused_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Fusing adapter {} into base model {}...",
        adapter_dir,
        model_id,
    )
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "fuse",
        "--model",
        model_id,
        "--adapter-path",
        str(adapter_dir),
        "--save-path",
        str(fused_dir),
    ]
    subprocess.run(cmd, check=True)
    logger.info("Fused model saved to {}", fused_dir)

    # Normalize tokenizer config at the root fusion stage
    fix_tokenizer_config(fused_dir)


def main(config_path: str) -> None:
    """Run model fusion pipeline.

    Args:
        config_path: Path to the configuration YAML file.
    """
    cfg = load_config(config_path)
    model_id = cfg["model_id"]
    adapter_dir = get_latest_adapter_dir(cfg)

    if not adapter_dir.exists():
        logger.error("Adapter directory not found: {}", adapter_dir)
        sys.exit(1)

    logger.info("Using adapter directory: {}", adapter_dir)
    fuse_mlx_adapter(model_id, adapter_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fuse MLX LoRA adapters into base model."
    )
    parser.add_argument(
        "--config",
        default="training/config.yaml",
        help="Path to config YAML file",
    )
    args = parser.parse_args()
    main(args.config)
