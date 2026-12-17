# Japanese Morphological Parsing & Structured Segmentation Engine API

![Python Version](https://img.shields.io/badge/python-3.12%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.163%2B-green)
![License](https://img.shields.io/badge/license-MIT-yellow)

A high-performance FastAPI service for morphological parsing and structured segmentation of Japanese sentences. It explains every part of the sentence in detail, leveraging local GGUF causal Qwen models fine-tuned via LoRA on Apple Silicon to achieve **100% JSON schema validity and up to 81.4 Sudachi boundary alignment score**, with real-time JSON schema-constrained decoding via `llama.cpp` grammars (`GBNF`).

---

## Table of contents
- [Features](#features)
- [Architecture & Workflow](#architecture--workflow)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [PostgreSQL Database Setup (macOS)](#postgresql-database-setup-macos)
- [Usage & API Endpoints](#usage--api-endpoints)
- [Quantization & Performance Benchmarks](#quantization--performance-benchmarks)
- [License](#license)

## Features

- **High-Precision Japanese Sentence Segmentation & Explanation:** Fine-tuned Qwen causal language model using MLX LoRA specifically optimized to segment Japanese sentences and explain every morphological part with robust validation (100% GBNF schema validity and high Sudachi boundary alignment).
- **Real-Time Structured Decoding via Llama Grammars:** Employs `llama.cpp` native GBNF grammar constraints generated from Pydantic schemas to guarantee token-level valid JSON structures matching `JapaneseSentenceAnalysis`.
- **Optimized Memory Footprint:** Runs Qwen models locally using GGUF quantization and Metal (MPS) acceleration on Apple Silicon.
- **RESTful Interface:** Clean, asynchronous FastAPI endpoints with Pydantic v2 validation schemas and pre-LLM input guardrails.
- **Asynchronous Jobs & PostgreSQL:** Asynchronous inference orchestration with job creation, idempotency keys, and PostgreSQL storage.
- **MLX LoRA Fine-Tuning & GGUF Export:** Native training on Apple Silicon via MLX, easily converted to GGUF for high-performance production inference via `llama-cpp-python`.

## Architecture & Workflow

### 1. MLOps: Training & Automated GGUF Export
This stage covers the training lifecycle on Apple Silicon using MLX (`mlx_lm.lora`), which automatically fine-tunes, fuses adapters, and exports optimized GGUF binaries (`.gguf`) ready for high-performance inference via `llama-cpp-python`.

```mermaid
flowchart LR
    Dataset["Raw Sentences & Golden Dataset"] --> Train["MLX LoRA Training & Fusion<br/>training/train_lora.py"]
    Train --> GGUF["Automated GGUF Export<br/>(.gguf file)"]
    GGUF --> LlamaCpp["llama.cpp (Metal Engine)<br/>Ready for Inference"]
```

### 2. Application Inference & Parsing Pipeline
This stage outlines the end-to-end request handling within the FastAPI application. Incoming Japanese sentences pass through input guardrails, are formatted via prompt templates, and are processed by the `llama-cpp-python` inference engine with native GBNF grammar constraints. Results are validated before returning structured JSON responses to the client.

```mermaid
flowchart TD
    Client(["Client"]) -->|POST /inference| API["FastAPI Endpoint"]
    API --> Job["Create Job in PostgreSQL"]
    Job --> Internal["Internal Model Endpoint<br/>/api/internal/v1/model/infer"]
    Internal --> Engine["ModelWrapper / llama.cpp<br/>GBNF Grammar Constraints"]
    Engine --> Output["Structured JSON Output"]
    Output --> Update["Update Job Status & Result"]
    Update --> Success(["202 Accepted · Job Created / Completed"])
```

## Prerequisites

- **Tested Environment:** Developed and fully tested natively on **Apple Silicon** (Metal / MPS acceleration).
- **Python:** 3.12 or higher.
- **Package Manager:** [Astral uv](https://github.com/astral-sh/uv) installed on your system.
- **Database:** PostgreSQL (running locally on macOS).

---

## Installation

1. **Clone the repository:**
```bash
   git clone https://github.com/amartsushiro/jp-seg-api.git
   cd jp-seg-api/backend
```

This project uses [Astral's uv](https://github.com/astral-sh/uv) for fast environment and dependency management.

2. **Initialize and sync dependencies:**
```bash
   uv sync
```

---

## Configuration

Create a `.env` file in the root directory and configure your environment variables:

```env
INTERNAL_API_KEY=your-secure-internal-api-key
DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/grammar_jobs
LLM_PROVIDER=local
GCP_PROJECT=your-project-id
LOCATION_LLM=us-central1
MODEL_PATH=models/qwen-1.5b-japanese-parser.gguf
N_GPU_LAYERS=-1
N_CTX=2048
```

> **Generating a Secure Internal API Key:**
> You can generate a cryptographically secure random token for `INTERNAL_API_KEY` using Python's built-in `secrets` module:
> ```bash
> uv run python -c "import secrets; print(secrets.token_hex(32))"
> ```

---

## PostgreSQL Database Setup (macOS)

This project runs natively on **Apple Silicon** using Metal Performance Shaders (MPS) for maximum LLM performance and connects to a native PostgreSQL instance on macOS.

1. **Install PostgreSQL via Homebrew:**
   ```bash
   brew install postgresql
   ```

2. **Start the PostgreSQL service:**
   ```bash
   brew services start postgresql
   ```

3. **Create the database:**
   ```bash
   createdb grammar_jobs
   ```

---

## Usage & API Endpoints

Start the server locally:
```bash
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Endpoints Overview

#### Public API Endpoints (`/api/v1`)

| Method | Endpoint | Auth | Description | Success Status |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/inference` | No | Create single sentence segmentation job (Asynchronous) | `202 Accepted` |
| `GET` | `/api/v1/inference/{job_id}` | No | Retrieve job status, stage, and result | `200 OK` |
| `POST` | `/api/v1/inference-batch` | No | Create batch sentence segmentation job (Asynchronous) | `202 Accepted` |
| `GET` | `/api/v1/system/model-info` | No | Retrieve current inference engine and model wrapper metadata | `200 OK` |
| `GET` | `/api/v1/health/health` | No | Check process liveness and current UTC timestamp | `200 OK` |
| `GET` | `/api/v1/health/ready` | No | Verify external dependency readiness | `200 OK` (`503` if unready) |

#### Internal Model Endpoints (`/api/internal/v1/model`)

*Requires `Internal-Api-Key` or configured internal authentication header.*

| Method | Endpoint | Auth | Description | Success Status |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/api/internal/v1/model/infer` | Yes (`INTERNAL_API_KEY`) | Execute direct single Japanese sentence segmentation | `200 OK` |
| `POST` | `/api/internal/v1/model/infer-batch` | Yes (`INTERNAL_API_KEY`) | Execute direct batch Japanese sentence segmentation | `200 OK` |

For detailed request/response payload examples, see [API Reference](docs/api_reference.md).

---

## Quantization & Performance Benchmarks
 
An evaluation of quantization schemes (`F16`, `Q4_K_M`, `Q5_K_M`, and `Q8_0`) was conducted on Apple Silicon (M1 Pro, 16 GB unified memory) for `Qwen/Qwen2.5-1.5B-Instruct` (roughly 1.5 billion parameters, fine-tuned with LoRA), using MLflow experiment tracking and Pandas aggregation. Every configuration was run on the same 100 prompts, in its own independent process, with a context window of 2048 tokens (`n_ctx=2048`). The goal is to determine how quantization affects generation throughput (`tokens_per_s`), time to first token (`ttft_p50_ms`, `ttft_p95_ms`), memory footprint and estimated peak power, and output quality, measured on three separate checks: validity under the GBNF grammar that enforces the `JapaneseSentenceAnalysis` schema (`json_valid_pct`), reassembly of the segments into the input sentence (`segmentation_valid_pct`), and Boundary F1 against SudachiPy in split mode B (`sudachi_score_pct`).
 
### Summary of Results
 
| Config | Load Time (`load_s`) | Throughput (`tokens_per_s`) | Decode P50 (`decode_tok_s_p50`) | TTFT P50 (`ttft_p50_ms`) | TTFT P95 (`ttft_p95_ms`) | Normalized Throughput (`tok/s/GB`) | Peak Power (`peak_power_w`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `F16` | 21.2s | 20.5 | 20.7 | 434.6 ms | 595.5 ms | 9.45 | 18.8 W |
| `Q4_K_M` | 27.3s | 26.7 | 26.7 | 336.5 ms | 466.0 ms | **18.35** | 18.3 W |
| `Q5_K_M` | 31.1s | **28.8** | **28.9** | **308.8 ms** | **442.8 ms** | 17.86 | 18.9 W |
| `Q8_0` | 29.7s | 25.3 | 25.4 | 355.1 ms | 488.5 ms | 11.56 | 19.4 W |
 
<p align="center"><em>Table 1. Load time, throughput, latency, normalized throughput, and estimated peak power for each configuration.</em></p>
 
| Config | Weights (`weights_mb`) | Peak RSS (`peak_rss_mb`) | Runtime Overhead (`runtime_overhead_mb`) | JSON Validity (`json_valid_pct`) | Segmentation Validity (`segmentation_valid_pct`) | Sudachi Score (`sudachi_score_pct`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `F16` | 2,950.4 MB | 2,220.9 MB | 0.0 MB | 100.0% | **79.0%** | **81.4** |
| `Q4_K_M` | 786.0 MB | **1,489.6 MB** | 703.6 MB | 100.0% | 67.0% | 79.1 |
| `Q5_K_M` | 896.8 MB | 1,651.4 MB | 754.6 MB | 100.0% | 75.0% | 79.9 |
| `Q8_0` | 1,570.3 MB | 2,241.3 MB | 671.0 MB | 100.0% | 78.0% | 81.0 |
 
<p align="center"><em>Table 2. Memory footprint and output quality for each configuration.</em></p>
 
JSON validity is 100% for all four configurations, so the quality differences show up in the other two metrics, and both decline as the bit width shrinks: segmentation validity is 79%, 78%, 75%, and 67%, and the Sudachi score is 81.4, 81.0, 79.9, and 79.1 for `F16`, `Q8_0`, `Q5_K_M`, and `Q4_K_M`. `Q8_0` is the default choice for this project: it stays within one point of `F16` on segmentation validity and 0.4 points on the Sudachi score, while being 23.4% faster, cutting the median time to first token by 18.3%, and reducing the weights by 46.8%. Its peak memory (2,241.3 MB) is on par with `F16` (2,220.9 MB) in this run, so it buys speed and latency and not memory headroom.
 
`Q5_K_M` is the alternative when throughput, latency, and footprint matter more than a few points of quality. It is the fastest configuration (28.8 tokens per second) with the lowest median time to first token (308.8 ms), and its peak memory is 569.5 MB (25.6%) below `F16`, at the cost of 3 points of segmentation validity and 1.1 points of Sudachi score relative to `Q8_0`. `Q4_K_M` has the smallest footprint, but it is only 161.8 MB below `Q5_K_M` at peak, it is slower, and it has the lowest quality on both metrics, which makes it hard to justify.
 
The trade-off depends on the metric. Normalized by memory, `Q4_K_M` leads at 18.35 tokens per second per GB, followed by `Q5_K_M` at 17.86, while `Q8_0` reaches 11.56 and `F16` 9.45. Raw speed and latency favor `Q5_K_M`, and quality favors `F16` and `Q8_0`. Memory was not a binding constraint on a 16 GB machine: the largest footprint, `Q8_0` at 2,241.3 MB, is about 14% of the available memory, and estimated peak power stays within 1.1 W across all four configurations.
 
It is also worth being precise about the quality metrics. `json_valid_pct` confirms that the output is well formed under the grammar, `segmentation_valid_pct` checks that the segments reassemble into the input sentence, and `sudachi_score_pct` compares the word boundaries against the SudachiPy reference, averaged over the prompt suite.
 
![Throughput vs. VRAM & Validity](notebooks/plots/01_throughput_vram_validity.png)
 
<p align="center"><em>Figure 1: Throughput, generation-time VRAM, and validity across quantization schemes.</em></p>
 
The natural next step is to repeat the runs to estimate variance and to extend the prompt suite, so that the differences between configurations can be tested rather than only observed. For complete methodology, formal metric definitions, memory decomposition breakdowns, and additional plots, read the full [Japanese Segmentation Quantization Benchmark Article](docs/japanese-segmentation-quantization-benchmark.md).

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
