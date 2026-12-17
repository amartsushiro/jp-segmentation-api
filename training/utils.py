"""Training utility functions."""

import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

import yaml
from loguru import logger

VERSIONS = Path("models/versions")


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a YAML mapping in {config_path}, got {type(data)}"
        )
    return data


def validate_jsonl_dataset(jsonl_path: str | Path) -> None:
    """Validate JSONL dataset format and reconstruction consistency."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            messages = row["messages"]
            _ = next(m["content"] for m in messages if m["role"] == "user")
            assistant_raw = next(
                m["content"] for m in messages if m["role"] == "assistant"
            )

            parsed = json.loads(assistant_raw)
            reconstructed = "".join(
                seg["element"] for seg in parsed["segments"]
            )
            original_sentence = parsed.get("original_sentence")
            if reconstructed != original_sentence:
                raise ValueError(
                    f"Line {line_num}: invalid reconstruction. "
                    f"Expected '{original_sentence}', got '{reconstructed}'."
                )


def build_chat_formatter(
    tokenizer: Any,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build chat formatter function using tokenizer chat template."""

    def format_chat(example: dict[str, Any]) -> dict[str, Any]:
        example["text"] = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return example

    return format_chat


def fix_tokenizer_config(src: Path | str) -> None:
    """Fix extra_special_tokens list/dict mismatch in tokenizer_config.

    Args:
        src: Path to the model directory containing tokenizer_config.json.
    """
    path = Path(src) / "tokenizer_config.json"
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if "extra_special_tokens" in data and isinstance(
            data["extra_special_tokens"], list
        ):
            tokens = data["extra_special_tokens"]
            if all(isinstance(t, str) for t in tokens):
                data["extra_special_tokens"] = {t: t for t in tokens}
            elif all(isinstance(t, dict) and "content" in t for t in tokens):
                data["extra_special_tokens"] = {
                    t["content"]: t for t in tokens
                }
            path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
    except Exception:
        pass


def latest_version() -> Path:
    """Locate the latest model version directory under models/versions/.

    Returns:
        Path to the latest version directory (e.g., models/versions/v2).
    """
    if not VERSIONS.exists():
        logger.error("Versions directory not found: {}", VERSIONS)
        sys.exit(1)

    dirs = [
        d
        for d in VERSIONS.iterdir()
        if d.is_dir() and re.fullmatch(r"v\d+", d.name)
    ]
    if not dirs:
        logger.error("No version directories (vN) found in {}", VERSIONS)
        sys.exit(1)

    latest = max(dirs, key=lambda d: int(d.name[1:]))
    logger.info("Discovered latest version directory: {}", latest)
    return latest
