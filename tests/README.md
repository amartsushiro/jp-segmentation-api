# Test Suite Documentation

This directory contains the automated test suite for the Japanese Segmentation API backend.

## Structure

```text
tests/
├── conftest.py           # Shared pytest fixtures, mock LLM providers, and test configurations
├── unit/                 # Unit tests for individual modules and services
│   ├── test_health_endpoints.py
│   ├── test_inference_engine.py
│   ├── test_parser_service.py
│   ├── test_result_validator.py
│   ├── test_schemas.py
│   └── test_segmentor_endpoints.py
└── integration/          # Integration tests for end-to-end flows and pipelines
    └── test_segmentation_pipeline.py
```

## Running Tests

Ensure your virtual environment is active (managed via `uv`), then run pytest:

```bash
# Run all tests
uv run pytest

# Run only unit tests
uv run pytest tests/unit

# Run only integration tests
uv run pytest tests/integration

# Run with verbose output and coverage
uv run pytest -v --cov=app
```

## Writing Tests

- Place unit tests under `tests/unit/` mirroring the `app/` module structure.
- Place end-to-end pipeline and multi-component tests under `tests/integration/`.
- Utilize shared fixtures defined in `tests/conftest.py` for mocking LLM responses, database/state fixtures, and FastAPI test clients.
