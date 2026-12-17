"""Dataset preparation module for Japanese segmentation training.

This module loads raw sentences and their expected parsing outputs, transforms
them into structured chat messages using the parser prompt template, and splits
them into training and validation JSONL datasets.
"""

import json
import random
from pathlib import Path

from app.llm.prompts import get_parser_prompt

RAW_PATH = Path("data/raw/sentences.json")
TRAIN_OUT = Path("data/processed/train.jsonl")
VAL_OUT = Path("data/processed/val.jsonl")


def build_datasets(val_ratio: float = 0.2, seed: int = 42) -> None:
    """Build and save training and validation datasets.

    Loads raw sentence items, formats them into system/user/assistant
    message structures using the parser prompt, shuffles the rows with
    a fixed seed, and writes out the train and validation splits.

    Args:
        val_ratio: Proportion of dataset to allocate for
            validation. Defaults to 0.2.
        seed: Random seed for reproducible shuffling.
            Defaults to 42.
    """
    prompt_template = get_parser_prompt()
    raw_items = json.loads(RAW_PATH.read_text(encoding="utf-8"))

    formatted_rows = []
    for item in raw_items:
        sentence = item["sentence"]
        expected_json = json.dumps(item["output"], ensure_ascii=False)

        prompt_value = prompt_template.invoke({"sentence": sentence})
        lc_messages = prompt_value.to_messages()

        system_content = lc_messages[0].content
        user_content = lc_messages[1].content

        formatted_rows.append(
            {
                "messages": [
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": expected_json},
                ]
            }
        )

    random.seed(seed)
    random.shuffle(formatted_rows)

    split_idx = max(1, int(len(formatted_rows) * (1 - val_ratio)))
    train_rows = formatted_rows[:split_idx]
    val_rows = formatted_rows[split_idx:]

    TRAIN_OUT.parent.mkdir(parents=True, exist_ok=True)
    with TRAIN_OUT.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with VAL_OUT.open("w", encoding="utf-8") as f:
        for row in val_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Generated {len(train_rows)} train samples -> {TRAIN_OUT}")
    print(f"Generated {len(val_rows)} val samples -> {VAL_OUT}")


if __name__ == "__main__":
    build_datasets()
