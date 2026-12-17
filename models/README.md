# Model Artifacts (`models/`)

This directory stores trained models, adapters, fused checkpoints, and GGUF binaries. As specified in `.gitignore`, **binary model weights (`.safetensors`, `.gguf`, checkpoints) are not versioned in Git**. Only metadata (`meta.json`), configuration, and datasets are tracked.

---

## Directory Structure

```text
models/
├── versions/                # Hierarchical directory containing model training versions
│   ├── v1/
│   │   ├── meta.json        # Hyperparameters, timestamp, dataset SHA-256 hash, and model ID
│   │   ├── adapters/        # Raw LoRA adapter weights and configuration
│   │   ├── fused/           # Base model with fused LoRA weights (HuggingFace format)
│   │   └── gguf/            # Final optimized .gguf binary file for llama.cpp
│   └── v2/
└── current -> versions/v1   # Symbolic link pointing to the active production version
```

---

## Creating a New Training Version

To execute the training pipeline, LoRA fine-tuning, weight fusion, GGUF conversion, and inference validation, run:

```bash
uv run python -m training.run_pipeline
```

This will automatically create a new version directory under `models/versions/vN/`, generate the training metadata in `meta.json`, store adapters and fused models, and export the `.gguf` binary using `uv` ephemeral environments.

---

## Promoting a Version to Production

Once you have verified the results of a new training version, promote it to production by updating the `models/current` symbolic link:

```bash
ln -sfn versions/v2 models/current
```

---

## Rollback Procedure

If an issue arises with the active production model, you can instantly roll back to a previous stable version:

```bash
ln -sfn versions/v1 models/current
```

---

## Usage from API / Environment

Always point your `MODEL_PATH` environment variable in `.env` to `models/current/` rather than a hardcoded version path, ensuring transparent production updates:

```env
MODEL_PATH=models/versions/v2/gguf/qwen-qwen2.5-1.5b-instruct-v2-f16.gguf
# Or using the symbolic link:
MODEL_PATH=models/current/gguf/qwen-qwen2.5-1.5b-instruct-v2-f16.gguf
```

---

## Technical Note: F16 vs BF16 on Apple Silicon (Metal)

When exporting GGUF models for Apple Silicon (Metal), **F16 is preferred over BF16**:

- **F16 (half in Metal) is native and central to Apple's GPU:** Apple Silicon graphics and matrix cores are historically optimized for half (FP16), which is also the standard shading type in Metal.
- **BF16 (bfloat16) is newer in Metal and has fewer accelerated paths:** Although Metal added support for bfloat16 in recent macOS/GPU versions, not all shader paths or matrix multiplications have the same level of maturity or uniform support across all generations and versions of the Metal SDK (and issues have arisen when compiling BF16 shaders on certain macOS versions / GGUF models).

---

## Notes & Best Practices

- **Reproducibility:** Each `meta.json` file records hyperparameters, training timestamp, and the dataset SHA-256 hash to ensure exact reproducibility.
- **Disk Management:** Model weights (`.safetensors` and `.gguf`) occupy significant disk space. When deleting an old version, remove its entire folder under `models/versions/vN/`. Ensure `models/current` never points to a deleted version.
