# Data Management & Processing

This directory manages the raw and processed datasets used for training and evaluating the Japanese Segmentation LLM pipeline.

---

## 1. Directory Structure

```text
data/
├── README.md
├── raw/
│   └── sentences.json
└── processed/
    ├── train.jsonl
    └── val.jsonl
```

---

## 2. Description of Folders and Files

- **`raw/`**: Contains raw, unprocessed source data files.
  - **`sentences.json`**: The primary raw dataset containing Japanese sentences paired with their expected structured segmentation outputs.
- **`processed/`**: Contains cleaned, split, and formatted JSONL datasets ready for LLM fine-tuning (ChatML message format).
  - **`train.jsonl`**: Training dataset partition (default 80% of data).
  - **`val.jsonl`**: Validation dataset partition (default 20% of data).

---

## 3. How to Generate Datasets

To transform the raw JSON sentences into formatted ChatML training and validation JSONL splits using the dataset preparation script, run:

```bash
uv run python -m training.01_prepare_dataset
```

This script reads `data/raw/sentences.json`, applies the prompt templates from `app.llm.prompts`, shuffles the data deterministically (with a fixed random seed), and outputs the resulting `.jsonl` files into `data/processed/`.

---

## 4. Expected Output

Upon successful execution, the script will output confirmation logs indicating the number of generated training and validation samples:

```text
Generated 800 train samples -> data/processed/train.jsonl
Generated 200 val samples -> data/processed/val.jsonl
```

---

## 5. Notes

- **Prompt Alignment:** The dataset generation process automatically integrates the system and user prompts defined in `app.llm.prompts.get_parser_prompt()`, ensuring exact alignment between fine-tuning data and inference-time prompts.
- **Reproducibility:** Splitting is performed with a fixed random seed (`seed=42`) and configurable validation ratio (`val_ratio=0.2`), ensuring consistent experimental splits across training runs.
