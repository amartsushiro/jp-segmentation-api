# API Reference

Base URL (local development): `http://127.0.0.1:8000`  
API prefix: `/api/v1`

Interactive OpenAPI documentation is available automatically when the server is running:
* Swagger UI: `/docs`
* ReDoc: `/redoc`

---

## Endpoints Overview

| Method | Endpoint | Purpose | Success Status |
| :--- | :--- | :--- | :--- |
| `POST` | `/inference` | Create single sentence segmentation job | `202 Accepted` |
| `GET` | `/inference/{job_id}` | Retrieve job status, stage, and result by job ID | `200 OK` |
| `POST` | `/inference-batch` | Create batch sentence segmentation job | `202 Accepted` |
| `GET` | `/system/model-info` | Retrieve current inference engine and model wrapper metadata | `200 OK` |
| `GET` | `/health/health` | Check process liveness and current UTC timestamp | `200 OK` |
| `GET` | `/health/ready` | Verify external dependency (GCP) readiness | `200 OK` (`503` if unready) |

---

## Inference Endpoints

All stateful creation requests require a valid `Idempotency-Key` HTTP header containing a UUID. Repeating a request with the same `Idempotency-Key` returns the existing job without re-executing inference.

> **Tip: Generating an Idempotency Key**
> Since this application runs on Python 3.12, you can generate a valid UUID v4 for testing the `Idempotency-Key` header using Python's built-in `uuid` module:
> ```bash
> uv run python -c "import uuid; print(uuid.uuid4())"
> ```

### 1. Create Single Sentence Segmentation Job

`POST /inference`

Queues a single Japanese sentence for analysis and returns a job reference. Requires the `Idempotency-Key` header.

#### Request Headers
* `Content-Type`: `application/json`
* `Idempotency-Key`: `string` (UUID v4 format required)

#### Request Body
* `sentence` (`str`, required): Japanese sentence to analyze (1 to 150 characters, must contain Japanese script characters).

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/inference" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: 550e8400-e29b-41d4-a716-446655440000" \
  -d '{"sentence": "これは猫です"}'
```

#### Response (`202 Accepted`)

```json
{
  "job_id": "3b1f5e2d-4c8a-4b9e-8a1c-7f6e5d4c3b2a",
  "status": "running"
}
```

---

### 2. Retrieve Job Status & Result

`GET /inference/{job_id}`

Retrieves the current execution status, processing stage, and result (or error message) for a given job ID.

#### Request
```bash
curl -X GET "http://127.0.0.1:8000/api/v1/inference/3b1f5e2d-4c8a-4b9e-8a1c-7f6e5d4c3b2a"
```

#### Response (`200 OK`)

```json
{
  "job_id": "3b1f5e2d-4c8a-4b9e-8a1c-7f6e5d4c3b2a",
  "status": "completed",
  "stage": "finished",
  "result": {
    "original_sentence": "これは猫です",
    "segments": [
      {
        "element": "これ",
        "role": "Pronoun",
        "meaning": "This"
      },
      {
        "element": "は",
        "role": "Particle",
        "meaning": "Topic marker"
      },
      {
        "element": "猫",
        "role": "Noun",
        "meaning": "Cat"
      },
      {
        "element": "です",
        "role": "Copula",
        "meaning": "Is"
      }
    ],
    "segmentation_explanation": "The sentence is broken down into the demonstrative pronoun 'これ', the topic marker particle 'は', the noun '猫' (cat), and the polite copula 'です' (is)."
  },
  "error": null
}
```

---

### 3. Create Batch Sentence Segmentation Job

`POST /inference-batch`

Queues a batch of Japanese sentences for analysis and returns a job reference. Requires the `Idempotency-Key` header.

#### Request Headers
* `Content-Type`: `application/json`
* `Idempotency-Key`: `string` (UUID v4 format required)

#### Request Body
* `sentences` (`list[str]`, required): Non-empty list of Japanese sentences to analyze.

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/inference-batch" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: 123e4567-e89b-12d3-a456-426614174000" \
  -d '{
    "sentences": [
      "これは猫です",
      "日本語を勉強しています"
    ]
  }'
```

#### Response (`202 Accepted`)
```json
{
  "job_id": "9f8e7d6c-5b4a-3c2b-1a0f-9e8d7c6b5a4f",
  "status": "running"
}
```

---

## System Endpoints

### 4. Model & Engine Metadata

`GET /system/model-info`

Exposes the current inference engine state, model configuration (model path, GPU layers, context window), active backend provider, and LRU cache statistics.

#### Request
```bash
curl -X GET "http://127.0.0.1:8000/api/v1/system/model-info"
```

#### Response (`200 OK`)
```json
{
  "llm_provider": "local",
  "model_path": "models/qwen-1.5b-japanese-parser.gguf",
  "n_gpu_layers": -1,
  "n_ctx": 2048,
  "backend_details": "llama.cpp (Metal + GBNF Grammar)",
  "cache_stats": {
    "currsize": 12,
    "maxsize": 256
  }
}
```

---

## Health & Readiness Endpoints

### 5. Liveness Probe

`GET /health/health`

Confirms the application process is running and responsive. Does not check external LLM or cloud credentials.

#### Request
```bash
curl -X GET "http://127.0.0.1:8000/api/v1/health/health"
```

#### Response (`200 OK`)
```json
{
  "status": "alive",
  "timestamp": "2026-12-14T18:53:00.123456+00:00"
}
```

---

### 6. Readiness Probe

`GET /health/ready`

Checks Google Cloud Application Default Credentials (ADC) and token refresh connectivity before reporting the service ready to accept traffic.

#### Request
```bash
curl -X GET "http://127.0.0.1:8000/api/v1/health/ready"
```

#### Response (`200 OK` — Ready)
```json
{
  "status": "ready",
  "dependencies": {
    "GCP": {
      "status": "ready",
      "model": "gemini-3.8-flash",
      "project": "your-gcp-project-id",
      "location": "us-central1",
      "auth_type": "Google Auth / ADC",
      "latency_ms": 142.85,
      "error": null
    }
  }
}
```

#### Response (`503 Service Unavailable` — GCP Check Failed)
```json
{
  "detail": {
    "message": "GCP Service connection failed",
    "dependency_diagnostic": {
      "status": "failed",
      "model": "gemini-3.8-flash",
      "project": "your-gcp-project-id",
      "location": "us-central1",
      "latency_ms": 18.4,
      "error": "Could not automatically determine credentials."
    }
  }
}
```

---

## Common Error Responses

* **`400 Bad Request`:** Returned when the `Idempotency-Key` header is missing, empty, or not a valid UUID.
* **`404 Not Found`:** Returned when a requested `job_id` does not exist.
* **`422 Unprocessable Entity`:** Returned by FastAPI when request types or Pydantic schema fields fail validation, or when LLM output fails structured parsing.
* **`503 Service Unavailable`:** Returned by `GET /health/ready` when GCP credential resolution or token refresh fails.
