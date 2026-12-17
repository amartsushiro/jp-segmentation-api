# %% [markdown]
# # Benchmark Analysis: Throughput & Initial Load Time
#
# This notebook analyzes:
# - Throughput per GB of memory (`tokens_per_s_per_gb_mps`)
# - Initial load time (`load_s`) across quantization configurations.

# %%
import importlib

import notebooks_utils.plots
from IPython.display import display
from notebooks_utils.data import load_mlflow_quant_runs
from notebooks_utils.plots import plot_throughput_and_load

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

    display(
        df_analysis[
            [
                "config",
                "load_s",
                "tokens_per_s",
                "decode_tok_s_p50",
                "ttft_p50_ms",
                "peak_power_w",
                "tokens_per_s_per_gb_mps",
            ]
        ]
    )
else:
    print("No quantization runs found to analyze.")

# %% [markdown]
# ## 2. Visualization: Initial Load Time vs. Throughput per GB

# %%
if not df_analysis.empty:
    fig = plot_throughput_and_load(df_analysis)
    if fig:
        fig.show()
else:
    print("No data available to plot.")
