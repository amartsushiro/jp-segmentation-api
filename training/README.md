# Training and MLOps Pipeline - Japanese Segmentation API

This module manages the training lifecycle, LoRA fine-tuning, weight fusion, and export to GGUF format for optimized inference with `llama.cpp` in the API.

---

## 1. Training Workflow (MLOps)

The training pipeline is designed for Apple Silicon hardware:
- **macOS (Apple Silicon):** Uses **Apple MLX** (`mlx_lm`) with hardware acceleration (Metal/MPS) for efficient fine-tuning on Mac.

### Pipeline Steps:
1. **Dataset Validation & Hash:** The script validates the JSONL dataset (`data/processed/train.jsonl` and `val.jsonl`), calculates its SHA-256 hash for reproducibility, and stores it in metadata.
2. **Hierarchical Versioning (`models/versions/vN/`):** Output directories are automatically structured under `models/versions/vN/` with automatic version incrementing (v1, v2, ...).
3. **LoRA Fine-Tuning:** Fine-tuning iterations are executed on the base model configured in `training/config.yaml`, storing raw adapters in `adapters/`.
4. **Fusion & Normalization:** Merges LoRA weights into the base model and normalizes `tokenizer_config.json` compatibility, storing outputs in `fused/`.
5. **Automated GGUF Export (`uv` ephemeral):** Converts the fused model into optimized GGUF binaries (`.gguf`) using `uv run --with-requirements` without manually managing virtualenvs, storing outputs in `gguf/`.

---

## 2. Usage / Execution

To execute the full training pipeline (dataset preparation, training, fusion, GGUF export), run:

```bash
uv run python -m training.run_pipeline
```

To export a specific GGUF quantization type (e.g. `f16`, `q8_0`, `q4_k_m`), run:

```bash
uv run python -m training.04_export_gguf --outtype f16
```

---

## 3. Technical Note: F16 vs BF16 on Apple Silicon (Metal)

When exporting GGUF models for Apple Silicon (Metal), **F16 is preferred over BF16**:

- **F16 (half in Metal) is native and central to Apple's GPU:** Apple Silicon graphics and matrix cores are historically optimized for half (FP16), which is also the standard shading type in Metal.
- **BF16 (bfloat16) is newer in Metal and has fewer accelerated paths:** Although Metal added support for bfloat16 in recent macOS/GPU versions, not all shader paths or matrix multiplications have the same level of maturity or uniform support across all generations and versions of the Metal SDK (and issues have arisen when compiling BF16 shaders on certain macOS versions / GGUF models).

---

## 4. Resulting Hierarchical Model Structure

Once training and export are complete, the structure generated under `@models/` is as follows:

```text
models/
└── versions/
    └── v1/
        ├── meta.json     # Hyperparameters, date, dataset hash (SHA-256), and metadata
        ├── adapters/     # Raw LoRA adapter weights and configuration
        ├── fused/        # Fused HuggingFace model (Base + LoRA)
        └── gguf/         # Final optimized .gguf binary file for llama.cpp (e.g. f16, q8_0, q4_k_m)
```

To use the generated model in the API, configure `MODEL_PATH` in your `.env` file pointing to the generated `.gguf` file:
```env
MODEL_PATH=models/versions/v1/gguf/qwen-qwen2.5-1.5b-instruct-v1-f16.gguf
```

---

## 5. Note on `convert_hf_to_gguf.py` (License and Maintenance)

> **Attribution Notice:**
> The `convert_hf_to_gguf.py` script and its associated dependencies were obtained directly from the official **llama.cpp** repository under the terms of the **MIT License**.
> 
> **Maintenance:** It is kept strictly **unmodified in formatting and structure** within the source tree to facilitate direct synchronization and upstream updates when needed.
