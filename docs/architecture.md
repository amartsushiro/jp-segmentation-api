# API: System Architecture

This service exposes a FastAPI REST interface for morphological parsing and structured segmentation of Japanese sentences. It explains every part of the sentence in detail, achieving **100% JSON schema validity and up to 81.4 Sudachi boundary alignment score** via a fine-tuned Qwen causal model (using LoRA) and native `llama.cpp` GBNF grammar constraints. The architecture decouples HTTP routing, prompt orchestration, asynchronous job coordination, internal model execution, LLM provider selection, and Pydantic schema enforcement into distinct layers so models and validation rules can evolve independently.

## Component Responsibilities

| Layer | Module | Responsibility |
| :--- | :--- | :--- |
| **API / Routing (Public & Internal)** | `app/api/public/v1/endpoints/`, `app/api/internal/v1/endpoints/` | Exposes versioned public endpoints (`/inference`, `/inference/{job_id}`, `/inference-batch` with `Idempotency-Key` validation, `/system/model-info`, `/health/health`, `/health/ready`) and secure internal model execution endpoints (`/api/internal/v1/model/infer`, `/infer-batch` secured via `verify_internal_key`). |
| **Jobs & Database** | `app/repositories/jobs.py`, `app/models/jobs.py`, `app/core/database.py` | Manages asynchronous job creation, idempotency tracking (via UUID `Idempotency-Key`), status updates (`pending`, `running`, `completed`, `failed`), and PostgreSQL persistence via SQLAlchemy async. |
| **Service** | `app/services/parser_service.py` | Coordinates prompt construction, thread-safe LRU caching (`cachetools.LRUCache`, maxsize=256), LCEL chain execution (`prompt \| llm \| parser`), temperature-based retry logic, and post-generation reconstruction validation (`validate_llm_dump`). |
| **LLM & Prompts** | `app/llm/client.py`, `app/llm/inference_engine.py`, `app/llm/adapter.py`, `app/llm/prompts.py` | Manages cached model initialization (`gcp` via Google GenAI or `local` via `llama-cpp-python` GGUF execution with Metal acceleration), native GBNF grammar constraints generated from `JapaneseSentenceAnalysis.model_json_schema()`, and `ChatPromptTemplate` formatting. |
| **Contracts** | `app/schemas/parser.py`, `app/schemas/jobs.py` | Defines strict Pydantic v2 request/response models (`JapaneseSentenceAnalysis`, `SentenceRequest`, `BatchSentenceRequest`, `JobCreated`, `JobStatus`) used for API serialization, validation, and LLM structured decoding. |
| **Configuration** | `app/core/config.py` | Centralizes environment-driven settings (`LLM_PROVIDER`, GCP project/location, model path, GPU layers, context size, `DATABASE_URL`) with startup validation. |

---

## Request Lifecycle & Sequence

The diagram below traces an asynchronous single-sentence inference request from initial HTTP ingress, idempotency check, database job creation, internal pipeline execution, to final result persistence.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant PublicAPI as Public API Endpoint<br/>(POST /inference)
    participant HeaderVal as Idempotency Validator<br/>(Idempotency-Key Header)
    participant JobsRepo as Jobs Repository<br/>(PostgreSQL / SQLAlchemy)
    participant InternalClient as Internal HTTP Client<br/>(internal_client.py)
    participant InternalAPI as Internal Model Endpoint<br/>(/api/internal/v1/model/infer)
    participant Service as Parser Service<br/>(parser_service.py)
    participant LLM as LLM Backend<br/>(llama-cpp-python / GBNF Grammar)

    User->>PublicAPI: POST /inference (sentence, Idempotency-Key header)

    PublicAPI->>HeaderVal: Validate Idempotency-Key (non-empty, valid UUID)
    alt Invalid Idempotency-Key
        HeaderVal-->>PublicAPI: ValueError / Missing
        PublicAPI-->>User: 400 Bad Request
    else Valid Idempotency-Key
        PublicAPI->>JobsRepo: get_by_idempotency_key(idempotency_key)
        alt Existing Job Found (Idempotent Reuse)
            JobsRepo-->>PublicAPI: Existing Job Record
            PublicAPI-->>User: 202 Accepted (Existing Job ID & Status)
        else New Job
            JobsRepo->>JobsRepo: Create Job Record (status="running")
            PublicAPI->>InternalClient: POST /api/internal/v1/model/infer (JSON payload)
            InternalClient->>InternalAPI: Internal request with security key
            InternalAPI->>Service: analyze_with_retry(cleaned_sentence)
            Service->>LLM: Generate with GBNF constraint
            LLM-->>Service: Structured JSON analysis
            Service-->>InternalAPI: JapaneseSentenceAnalysis
            InternalAPI-->>InternalClient: 200 OK (Segmentation Result)
            
            alt Success
                InternalClient-->>JobsRepo: Update job status="completed", result=JSON
            else Failure
                InternalClient-->>JobsRepo: Update job status="failed", error=details
            end
            
            PublicAPI-->>User: 202 Accepted (job_id, status)
        end
    end
```

---

## Key Design Decisions

### 1. Asynchronous Job Orchestration & Idempotency (`Idempotency-Key`)
To ensure high resilience during heavy LLM inference and network unreliability:
* **Idempotency-Key Header:** Every client creation request (`POST /inference`, `POST /inference-batch`) requires an `Idempotency-Key` header containing a valid UUID.
* **Deduplication:** The service checks PostgreSQL for an existing job matching the idempotency key. If found, it instantly returns the existing job reference without re-executing inference, preventing duplicate cost or race conditions on client retries.
* **Asynchronous Jobs (`202 Accepted`):** Heavy LLM processing is decoupled from synchronous HTTP blocking by creating database-backed jobs (`pending`, `running`, `completed`, `failed`) that can be polled via `GET /inference/{job_id}`.

### 2. Public vs. Internal API Separation
The service implements a clean boundary between external-facing endpoints and internal model execution logic:
* **Public API (`/api/v1`):** Exposes public inference job creation, status retrieval, system metadata, and health/readiness probes.
* **Internal API (`/api/internal/v1`):** Houses raw execution endpoints (`/model/infer`, `/model/infer-batch`) protected by internal security verification (`verify_internal_key`), enabling secure service-to-service orchestration between the public gateway and internal model workers.

### 3. Real-Time Structured Decoding via Shared Pydantic Contracts & GBNF Grammar
`JapaneseSentenceAnalysis` serves as the single source of truth across the stack:
* **Local Backend (`local`):** Automatically generates a native GBNF grammar (`LlamaGrammar.from_json_schema`) from `JapaneseSentenceAnalysis.model_json_schema()`. This constrains token generation at the C++ level in `llama.cpp` to guarantee structurally valid JSON outputs matching the schema.
* **Cloud Backend (`gcp`):** Relies on Google GenAI structured output / Pydantic integration.
* **Validation & Contracts:** The same Pydantic model validates output structures before returning them through FastAPI's `response_model`.

### 4. Multi-Layered Guardrails & Reconstruction Validation
Input and output reliability is enforced through a two-stage guardrail system:
* **Pre-LLM Input Guardrails (`SentenceRequest`):** Enforces length bounds (`1` to `150` characters), whitespace normalization, Japanese script detection (Hiragana, Katakana, Kanji via regex), and punctuation removal before incurring LLM inference latency or token costs.
* **Post-Generation Reconstruction Validation (`validate_llm_dump`):** Verifies that the concatenated `element` fields across all generated segments match the normalized reference sentence, catching structural hallucinations and triggering temperature retries when discrepancies occur.

### 5. Dual LLM Backend Support (`gcp` | `local`)
The LLM factory isolates provider details behind `LLM_PROVIDER`:
* **Cloud (`gcp`):** Uses `ChatGoogleGenerativeAI` with Application Default Credentials (ADC) and `lru_cache` reuse across requests.
* **Local (`local`):** Uses GGUF causal language models executed via **`llama-cpp-python`** with Metal hardware acceleration on Apple Silicon (`n_gpu_layers = -1`).

### 6. Liveness vs. Readiness Probes
Health checks are split into two endpoints following Kubernetes and Cloud Run conventions:
* **`GET /health/health`:** Lightweight liveness check confirming the FastAPI process is responsive without touching external dependencies.
* **`GET /health/ready`:** Verifies GCP ADC token refresh connectivity and measures round-trip latency, returning `HTTP 503` with diagnostic details if credentials or network access fail so traffic is drained cleanly.

### 7. Thread-Safe Model Singleton, LRU Caching & Concurrency Control
To prevent redundant memory loading of large GGUF causal language models and protect non-thread-safe C++ inference backends (`llama.cpp`), components implement:
* **Strict Singleton Pattern (`ModelWrapper`):** Managed via `__new__` and initialization flags (`_initialized`), ensuring the model is loaded into hardware memory exactly once. Re-instantiating with differing parameters raises a `ValueError`.
* **Thread-Safe Concurrency Control (`ModelWrapper`):** Uses `threading.Lock` within `generate()` to serialize concurrent inference requests across threads.
* **Thread-Safe LRU Caching (`JapaneseParserService`):** Maintains a thread-safe `LRUCache` (maxsize=256) protected by `_cache_lock` to memoize linguistic analyses across identical input sentences and temperatures.
* **Lazy Initialization:** `ModelWrapper` initializes configuration on startup and lazily loads the GGUF model upon first inference request, preventing startup or test blocking when model files are not present.

### 8. MLX LoRA Fine-Tuning & Automated GGUF Export
To bridge high-performance native training on Apple Silicon via MLX (`mlx_lm`) with production inference running on `llama.cpp`:
* **MLX Training & Automated Fusion (`training/train_lora.py`):** Efficiently fine-tunes the base model on Apple Silicon, automatically merges LoRA adapters, and exports optimized GGUF binaries (`.gguf`) for high-speed local inference via `llama-cpp-python`.

### 9. LCEL Chain Composition (`prompt | llm | parser`)
To maintain clean separation of concerns and robust typing across the execution pipeline:
* **Declarative Pipeline (`prompt | llm | parser`):** `JapaneseParserService` leverages LangChain Expression Language (LCEL) to compose `ChatPromptTemplate`, the LLM inference engine runnable, and the output parser into a unified, type-safe execution chain.
* **Temperature Retries & Error Recovery:** The chain execution is wrapped in retry logic that dynamically adjusts sampling temperature upon schema or parsing discrepancies.

### 10. System Metadata & Diagnostics (`/system/model-info`)
Complementing health probes, system diagnostic endpoints provide full operational visibility:
* **Model & Engine Metadata (`GET /system/model-info`):** Exposes runtime model parameters (model path, GPU layers count `n_gpu_layers`, context window size `n_ctx`, active LLM provider `llm_provider`), underlying backend execution details, and live thread-safe LRU cache statistics (`currsize`, `maxsize`).
