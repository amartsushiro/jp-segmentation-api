# %% [markdown]
# # Benchmark Analysis: LLM Quantization Performance
#
# This notebook extracts quantization benchmark runs from MLflow,
# processes the metrics into a Pandas DataFrame, validates schema,
# and generates comparative visualizations.

# %%
from IPython.display import display
from notebooks_utils.data import load_mlflow_quant_runs
from notebooks_utils.plots import plot_throughput_vram_and_validity
from notebooks_utils.validation import validate_benchmark_schema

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

    display(
        df_analysis[
            [
                "config",
                "tokens_per_s",
                "json_valid_pct",
                "segmentation_valid_pct",
                "sudachi_score_pct",
                "vram_gen_mb",
                "ttft_p50_ms",
                "ttft_p95_ms",
                "context_size_min",
                "context_size_mean",
                "context_size_max",
            ]
        ]
    )
else:
    print("No quantization runs found to analyze.")

# %% [markdown]
# ## 2. Validate DataFrame Schema

# %%
if not df_analysis.empty:
    validate_benchmark_schema(df_analysis)
    print("DataFrame schema validated successfully.")

# %% [markdown]
# ## 3. Comparative Visualizations

# %%
if not df_analysis.empty:
    fig = plot_throughput_vram_and_validity(df_analysis)
    if fig:
        fig.show()
else:
    print("No data available to plot.")
