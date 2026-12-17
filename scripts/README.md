# Scripts

This directory contains utility shell scripts for managing model versions and executing the training pipeline.

## Available Scripts

### 1. `train.sh`
Executes the LoRA fine-tuning pipeline using the configuration defined in `training/config.yaml`.

```bash
./scripts/train.sh
```

### 2. `list_versions.sh`
Inspects the `models/versions/` directory and prints a summary of all trained model versions along with their metadata (`meta.json`).

```bash
./scripts/list_versions.sh
```
