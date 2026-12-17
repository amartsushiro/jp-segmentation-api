# Evaluation Framework

This directory contains the evaluation pipeline and golden dataset for validating the Japanese segmentation and parsing quality of GGUF models against reference data.

## Structure

```text
evals/
├── config.py              # Configuration resolving MODEL_PATH from .env
├── dataset_loader.py      # Golden dataset loader utility
├── evaluators.py          # Deterministic metrics and segmentation matchers
├── golden_dataset.jsonl   # Reference dataset containing sentences and expected grammatical structures
├── README.md              # Evaluation documentation
└── run_evals.py           # CLI script running GGUF evaluations with Rich live UI & progress bar
```

## Golden Dataset Format (`golden_dataset.jsonl`)

Each line in `golden_dataset.jsonl` is a JSON object representing a ground truth sample:

```json
{
  "original_sentence": "これはあお車です",
  "segments": [
    { "element": "これ", "role": "Pronoun", "meaning": "This" },
    { "element": "は", "role": "Particle", "meaning": "Topic marker" },
    { "element": "あお", "role": "Noun", "meaning": "Blue" },
    { "element": "車", "role": "Noun", "meaning": "Car" },
    { "element": "です", "role": "Copula", "meaning": "Is (polite copula)" }
  ],
  "segmentation_explanation": "The sentence is segmented into..."
}
```

## Configuration (`config.py`)

- Reads `MODEL_PATH` from `.env` via `app.core.config.settings`.
- Provides `MODEL_PATH` / `model_path` and `GOLDEN_DATASET_PATH` constants.

## Running Evaluations

Execute the evaluation script via Python / uv:

```bash
uv run python -m evals.run_evals
```

The runner initializes the local GGUF model via `ModelWrapper` and `JapaneseParserService`, displaying a live Rich table and progress bar during evaluation, followed by an aggregate summary report.

## Evaluators (`evaluators.py`)

- **Deterministic Metrics:** Token boundary alignment, exact match ratio, reconstruction match, and segment overlap score.
