# Benchmarking & Analysis Notebooks

This directory contains Jupytext notebooks designed for analyzing GGUF quantization performance, throughput efficiency, memory decomposition, and architectural trade-offs using data logged via **MLflow** (`results/mlflow.db`).

## Notebook Structure

1. **`01_benchmark_analysis.py`**
   - **Focus:** General throughput vs. VRAM usage and JSON validity rates across quantization configurations (`F16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`).
   - **Key Metrics:** `tokens_per_s`, `json_valid_pct`, `vram_gen_mb`.

2. **`02_throughput_and_load.py`**
   - **Focus:** Initial load time (`load_s`) and throughput efficiency normalized by memory footprint (`tokens_per_s_per_gb_mps`).
   - **Key Metrics:** `load_s`, `tokens_per_s_per_gb_mps`.

3. **`03_memory_decomposition_and_verdict.py`**
   - **Focus:** Complete memory footprint breakdown (`weights_mb` and runtime/KV cache overhead derived from process `peak_rss_mb`, accommodating `llama.cpp` Metal backend allocations) and architectural verdict comparing precision vs. compression trade-offs (`F16` vs. `Q8_0` vs. K-quants).

---

## Utility Modules (`notebooks_utils/`)

- **`data.py`**: Connects to the MLflow SQLite tracking database (`results/mlflow.db`), extracts experiment runs, and includes robust fallback computations for efficiency metrics.
- **`plots.py`**: Reusable plotting functions using Matplotlib and Seaborn with consistent visual styling.
- **`validation.py`**: Schema validation for benchmark DataFrames.

---

## Usage

These files are structured as **Jupytext** Python scripts (`.py`), allowing seamless editing as plain text and execution as interactive notebooks:

- **VS Code / Zed:** Open directly in the editor with the Jupytext extension / paired notebook view, using your configured virtual environment kernel (`.venv`).
- **Jupyter Lab:** Run `uv run jupyter lab` with Jupytext installed to view and execute them as standard notebooks.
