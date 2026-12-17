"""Plotting utilities for visualization of benchmark results."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd
import seaborn as sns


def _save_and_show_fig(
    fig: Optional[Figure], filename: str
) -> Optional[Figure]:
    """Save matplotlib figure to plots directory and return it."""
    if fig is None:
        return None
    plots_dir = Path("plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    out_path = plots_dir / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    return fig


def plot_throughput_vram_and_validity(
    df_analysis: pd.DataFrame,
) -> Optional[Figure]:
    """Plot throughput vs VRAM usage and JSON validity percentage."""
    if df_analysis.empty:
        print("No data available to plot.")
        return None

    sns.set_theme(style="whitegrid", palette="muted")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: Throughput vs VRAM
    sc = ax1.scatter(
        df_analysis["vram_gen_mb"],
        df_analysis["tokens_per_s"],
        s=df_analysis["segmentation_valid_pct"] * 15,
        c=df_analysis["segmentation_valid_pct"],
        cmap="viridis",
        alpha=0.8,
        edgecolors="k",
    )
    ax1.set_title(
        "Throughput vs. VRAM Usage (Size = Segmentation Validity %)",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    ax1.set_xlabel(
        "VRAM / Memory Usage (MB)", fontsize=10, fontweight="semibold"
    )
    ax1.set_ylabel(
        "Tokens per Second (tok/s)", fontsize=10, fontweight="semibold"
    )

    # Smooth X-axis limits to prevent abrupt scaling jumps
    vram_vals = df_analysis["vram_gen_mb"]
    v_min, v_max = vram_vals.min(), vram_vals.max()
    v_pad = (
        max((v_max - v_min) * 0.15, 20) if v_max != v_min else 50
    )
    ax1.set_xlim(v_min - v_pad, v_max + v_pad)
    cbar = plt.colorbar(sc, ax=ax1)
    cbar.set_label("Segmentation Valid %")

    for _, row in df_analysis.iterrows():
        ax1.annotate(
            row["config"].split(".")[-1],
            (row["vram_gen_mb"], row["tokens_per_s"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            fontweight="semibold",
        )

    # Plot 2: Segmentation Validity Percentage per Configuration
    ax2.barh(
        df_analysis["config"].apply(lambda x: x.split(".")[-1]),
        df_analysis["segmentation_valid_pct"],
        color="#4c72b0",
        alpha=0.85,
    )
    ax2.set_title(
        "Segmentation Validity Rate by Quantization Scheme",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    ax2.set_xlabel(
        "Segmentation Valid (%)", fontsize=10, fontweight="semibold"
    )
    ax2.set_xlim(0, 105)

    for bar in ax2.patches:
        ax2.annotate(
            f"{bar.get_width():.1f}%",
            (
                bar.get_width() - 8,
                bar.get_y() + bar.get_height() / 2,
            ),
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=9,
        )

    sns.despine(top=True, right=True)
    plt.tight_layout()
    return _save_and_show_fig(
        fig, "01_throughput_vram_validity.png"
    )


def plot_throughput_and_load(
    df_analysis: pd.DataFrame,
) -> Optional[Figure]:
    """Plot initial load time and memory-normalized throughput."""
    if df_analysis.empty:
        print("No data available to plot.")
        return None

    sns.set_theme(style="whitegrid", palette="muted")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    configs = df_analysis["config"].apply(lambda x: x.split(".")[-1])

    # Plot 1: Initial Load Time (load_s)
    load_vals = df_analysis["load_s"]
    max_load = load_vals.max() if not load_vals.empty else 10

    ax1.barh(
        configs, load_vals, color="#3498db", alpha=0.85, height=0.55
    )
    ax1.set_title(
        "Initial Load Time (load_s) by Quantization",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    ax1.set_xlabel(
        "Load Time (seconds)", fontsize=10, fontweight="semibold"
    )
    ax1.set_xlim(0, max_load * 1.2)

    for bar in ax1.patches:
        w = bar.get_width()
        ax1.text(
            w + (max_load * 0.02),
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}s",
            va="center",
            ha="left",
            fontweight="bold",
            fontsize=9,
            color="#333333",
        )

    # Plot 2: Throughput per GB MPS Memory
    eff_vals = df_analysis["tokens_per_s_per_gb_mps"]
    max_eff = eff_vals.max() if not eff_vals.empty else 10

    ax2.barh(
        configs, eff_vals, color="#2ecc71", alpha=0.85, height=0.55
    )
    ax2.set_title(
        "Throughput Efficiency (Tok/s per GB)",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    ax2.set_xlabel(
        "Tokens / sec / GB", fontsize=10, fontweight="semibold"
    )
    ax2.set_xlim(0, max_eff * 1.2)

    for bar in ax2.patches:
        w = bar.get_width()
        ax2.text(
            w + (max_eff * 0.02),
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}",
            va="center",
            ha="left",
            fontweight="bold",
            fontsize=9,
            color="#333333",
        )

    sns.despine(top=True, right=True)
    plt.tight_layout()
    return _save_and_show_fig(fig, "02_throughput_and_load.png")


def plot_memory_decomposition(
    df_analysis: pd.DataFrame,
) -> Optional[Figure]:
    """Plot memory footprint decomposition (weights vs runtime overhead)."""
    if df_analysis.empty:
        print("No data available to plot.")
        return None

    sns.set_theme(style="whitegrid", palette="muted")
    fig, ax = plt.subplots(figsize=(10, 6))

    configs = df_analysis["config"].apply(lambda x: x.split(".")[-1])
    weights = df_analysis["weights_mb"]
    overhead = df_analysis["runtime_overhead_mb"]
    totals = weights + overhead

    ax.bar(
        configs,
        weights,
        label="Model Weights (MB)",
        color="#2b5c8f",
        alpha=0.9,
        width=0.55,
    )
    ax.bar(
        configs,
        overhead,
        bottom=weights,
        label="Runtime & KV Cache Overhead (MB)",
        color="#55a868",
        alpha=0.9,
        width=0.55,
    )

    ax.set_title(
        "Memory Footprint Decomposition by Quantization (llama.cpp / Metal)",
        fontsize=13,
        fontweight="bold",
        pad=15,
    )
    ax.set_ylabel("Memory (MB)", fontsize=11, fontweight="semibold")
    ax.set_xlabel("Quantization Scheme", fontsize=11, fontweight="semibold")

    max_total = totals.max() if not totals.empty else 1000
    ax.set_ylim(0, max_total * 1.15)
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="none",
    )

    for i, config in enumerate(configs):
        total = totals.iloc[i]
        ax.text(
            i,
            total + (max_total * 0.02),
            f"{total:.1f} MB",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9,
            color="#333333",
        )

    sns.despine(top=True, right=True)
    plt.tight_layout()
    return _save_and_show_fig(fig, "03_memory_decomposition.png")
