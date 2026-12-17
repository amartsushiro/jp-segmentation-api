#!/usr/bin/env bash
set -e

echo "[INFO] Starting LoRA fine-tuning pipeline..."
uv run python -m training.02_train_lora --config training/config.yaml
