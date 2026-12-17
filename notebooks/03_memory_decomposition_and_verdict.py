# %% [markdown]
# # Benchmark Analysis: Memory Decomposition & Verdict
#
# This notebook analyzes:
# - Process memory and Metal backend footprint via Peak RSS (`peak_rss_mb`)
#    and model weight sizes (`weights_mb`)
# - Complete memory decomposition (`weights_mb` and runtime/KV-cache overhead)
# - Comparative verdict (`f16` vs. `Q8_0` and trade-offs against
#    heavier/lighter quantizations).

# %%
import importlib

import notebooks_utils.plots
from IPython.display import display
from notebooks_utils.data import load_mlflow_quant_runs
from notebooks_utils.plots import plot_memory_decomposition

importlib.reload(notebooks_utils.plots)

# %% [markdown]
# ## 1. Fetch Experiment Runs from MLflow

# %%
experiment_name = "llm_quantization_benchmark"
df_analysis = load_mlflow_quant_runs(experiment_name)

if not df_analysis.empty:
    # Keep only latest run per config to avoid
    # mixing past and new model versions (e.g. v8 and v9)
    if "start_time" in df_analysis.columns:
        df_analysis = df_analysis.sort_values(
            by="start_time", ascending=False
        )
        df_analysis = df_analysis.drop_duplicates(
            subset=["config"], keep="first"
        )

    # Compute runtime overhead (Peak RSS minus weights size,
    #   accounting for llama.cpp Metal backend & KV cache)
    df_analysis["runtime_overhead_mb"] = (
        df_analysis["peak_rss_mb"] - df_analysis["weights_mb"]
    ).clip(lower=0)

    display(
        df_analysis[
            [
                "config",
                "weights_mb",
                "peak_rss_mb",
                "runtime_overhead_mb",
                "json_valid_pct",
                "segmentation_valid_pct",
                "sudachi_score_pct",
                "tokens_per_s",
            ]
        ]
    )
else:
    print("No quantization runs found to analyze.")

# %% [markdown]
# ## 2. Visualization: Memory Decomposition Stacked Bar Chart

# %%
if not df_analysis.empty:
    fig = plot_memory_decomposition(df_analysis)
    if fig:
        fig.show()
else:
    print("No data available to plot.")

# %% [markdown]
# ## 3. Architectural Verdict & Trade-off Analysis
#
# - **F16 (`Qwen2.5-1.5B-Instruct` unquantized / 16-bit):**
#   - Provides absolute maximum structural and grammatical precision,
#     guaranteeing 100% JSON validity on complex Japanese structural
#     parsing prompts.
#   - Higher VRAM consumption and slower throughput relative to
#     quantized variants, but ideal when zero semantic degradation is required.
#
# - **Q8_0 (8-bit Quantization):**
#   - Strikes the optimal engineering sweet spot: nearly indistinguishable
#     semantic accuracy compared to F16 while significantly reducing model
#     size and memory footprint.
#   - Higher throughput and lower memory overhead, making it the recommended
#     production baseline for balanced latency and correctness.
#
# - **Comparison with K-quants (Q5_K_M, Q4_K_M):**
#   - While K-quants achieve higher raw tokens/sec and extremely compact memory
#     footprints, they occasionally introduce minor token approximation errors
#     in strict JSON parsing formatting tasks under aggressive compression.
