# Benchmark Suite

This directory contains benchmarking tools and execution scripts for evaluating numerical consistency, quantization performance, memory usage, and structural JSON validation rates of the Japanese segmentation model.

---

## Benchmark Scripts

### 1. `gguf_numerics.py`
Measures numerical noise, kernel determinism, and inference consistency across GGUF / Metal / CPU execution.
- **Microtests:** Runs repeated matmul kernels to check device determinism.
- **Consistency Evaluation:** Evaluates repeated inference runs on prompts with specific quantization configurations.

**Usage:**
```bash
uv run python -m benchmarks.gguf_numerics kernel
uv run python -m benchmarks.gguf_numerics run <quant> [--prompt "..."]
uv run python -m benchmarks.gguf_numerics compare <a.json> <b.json>
```

---

### 2. `quant_gate.py`
Comprehensive Quantization & Temperature Prompt Benchmark Runner. Evaluates prompts across quantization configurations and multi-temperature sampling (`LLMTemperature`), featuring live Rich progress visualization, real-time tracking, and structured validation.

**Usage:**
```bash
uv run python -m benchmarks.quant_gate
```

---

### 3. `quant_perf.py`
Benchmark runner for LLM quantization configurations with MLflow tracking. Executes syntactically diverse test prompts, measures performance (tokens/sec, load time), resource consumption, and JSON validation rates with detailed error taxonomy. Logs results to timestamped JSONL files and MLflow (`results/mlflow.db`).

**Usage:**
```bash
uv run python -m benchmarks.quant_perf
```

---

## Utilities (`benchmarks/utils/`)

- **`diagnostics.py`:** Numerical diagnostic helpers (`max_abs_diff`, `step_stats`).
- **`memory.py`:** Memory profiling and resource snapshots (`snapshot`).

---

## Accessing MLflow & Metrics Analysis

When you execute performance benchmarks (`quant_perf.py`), all runs, parameters, metrics, and JSONL artifacts are automatically logged to a local **MLflow** tracking database.

### Storage & Configuration
- **Database / Backend Store:** `results/mlflow.db` (SQLite)
- **Artifact Store:** `results/mlruns`
- **Experiment Name:** `llm_quantization_benchmark`

### Metrics Recorded
- **Performance:** Load time (`load_s`), generation throughput (`tokens_per_s`).
- **Memory Footprint:** Model weights size (`weights_mb`), MPS allocation delta, peak RSS (`peak_rss_mb`).
- **Reliability:** JSON validation percentage (`json_valid_pct`), validation errors, decoding errors, and failed prompt counts.

### How to Access the MLflow UI
To inspect metrics, compare quantization runs, and view artifacts locally, run:

```bash
uv run mlflow ui --backend-store-uri sqlite:///results/mlflow.db
```
