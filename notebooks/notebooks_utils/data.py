"""Data loading utilities for benchmark runs from MLflow and JSONL."""

from pathlib import Path
from typing import List
import mlflow
from loguru import logger
import pandas as pd


def get_results_dir() -> Path:
    """Return the resolved results directory path."""
    results_dir = Path("results")
    if not results_dir.exists():
        results_dir = Path("../results")
    return results_dir


def load_mlflow_quant_runs(
    experiment_name: str = "llm_quantization_benchmark",
) -> pd.DataFrame:
    """Load quantization benchmark runs from the MLflow tracking database."""
    results_dir = get_results_dir()
    db_path = (results_dir / "mlflow.db").resolve()
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    logger.info(f"Connected to MLflow tracking database: {db_path}")

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if not experiment:
        logger.error(
            f"Experiment '{experiment_name}' not found in {db_path}."
        )
        return pd.DataFrame()

    df_runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
    )
    if df_runs.empty:
        logger.warning(
            f"No runs found in experiment '{experiment_name}'."
        )
        return pd.DataFrame()

    if "tags.mlflow.runName" in df_runs.columns:
        df_analysis = df_runs[
            df_runs["tags.mlflow.runName"].str.startswith(
                "quant_", na=False
            )
        ].copy()
    else:
        return pd.DataFrame()

    if not df_analysis.empty:
        df_analysis["config"] = df_analysis["params.quant_type"]
        df_analysis["tokens_per_s"] = df_analysis.get(
            "metrics.tokens_per_s", 0
        )
        df_analysis["json_valid_pct"] = df_analysis.get(
            "metrics.json_valid_pct", 0
        )
        df_analysis["segmentation_valid_pct"] = df_analysis.get(
            "metrics.segmentation_valid_pct", df_analysis["json_valid_pct"]
        )
        df_analysis["sudachi_score_pct"] = df_analysis.get(
            "metrics.sudachi_score_pct", df_analysis["segmentation_valid_pct"]
        )
        df_analysis["ttft_p50_ms"] = df_analysis.get("metrics.ttft_p50_ms", 0)
        df_analysis["ttft_p95_ms"] = df_analysis.get("metrics.ttft_p95_ms", 0)
        df_analysis["decode_tok_s_p50"] = df_analysis.get(
            "metrics.decode_tok_s_p50", 0
        )
        df_analysis["context_size_mean"] = df_analysis.get(
            "metrics.context_size_mean", 0
        )
        df_analysis["context_size_min"] = df_analysis.get(
            "metrics.context_size_min", 0
        )
        df_analysis["context_size_max"] = df_analysis.get(
            "metrics.context_size_max", 0
        )
        df_analysis["peak_power_w"] = df_analysis.get(
            "metrics.peak_power_w", 0
        )

        df_analysis["load_s"] = df_analysis.get("metrics.load_s", 0)
        df_analysis["weights_mb"] = df_analysis.get(
            "metrics.weights_mb", 0
        )
        df_analysis["mps_after_load_mb"] = df_analysis.get(
            "metrics.mps_after_load_mb", 0
        )
        df_analysis["mps_after_gen_mb"] = df_analysis.get(
            "metrics.mps_after_gen_mb", 0
        )
        df_analysis["peak_rss_mb"] = df_analysis.get(
            "metrics.peak_rss_mb", 0
        )

        # Robust fallback for vram_gen_mb if mps_after_gen_mb is 0
        vram_raw = df_analysis.get(
            "metrics.mps_after_gen_mb",
            pd.Series([0] * len(df_analysis)),
        )
        if vram_raw is None or (vram_raw == 0).all():
            df_analysis["vram_gen_mb"] = df_analysis.get(
                "metrics.peak_rss_mb", df_analysis["weights_mb"]
            )
        else:
            df_analysis["vram_gen_mb"] = vram_raw

        # Robust fallback for tokens_per_s_per_gb_mps
        logged_eff = df_analysis.get(
            "metrics.tokens_per_s_per_gb_mps",
            pd.Series([0] * len(df_analysis)),
        )
        if logged_eff is None or (logged_eff == 0).all():
            mem_gb = df_analysis["vram_gen_mb"].replace(0, pd.NA)
            if mem_gb.isna().all():
                mem_gb = (
                    df_analysis["weights_mb"].replace(0, 1024) / 1024.0
                )
            else:
                mem_gb = mem_gb.fillna(df_analysis["weights_mb"]) / 1024.0
            df_analysis["tokens_per_s_per_gb_mps"] = (
                df_analysis["tokens_per_s"] / mem_gb
            ).round(2)
        else:
            df_analysis["tokens_per_s_per_gb_mps"] = logged_eff

        df_analysis = df_analysis.sort_values(
            by="tokens_per_s", ascending=True
        )

    return df_analysis


def load_jsonl_benchmark_runs(
    pattern: str = "*_quant_bench.jsonl",
) -> List[pd.DataFrame]:
    """Load benchmark run logs from JSONL files matching pattern."""
    results_dir = get_results_dir()
    results_files = sorted(results_dir.glob(pattern), reverse=True)
    dfs = [pd.read_json(f, lines=True) for f in results_files]
    return dfs
