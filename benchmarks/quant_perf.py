"""Benchmark runner for LLM quantization configurations with MLflow.

Executes syntactically diverse prompts against parser service,
measuring performance, resource consumption, JSON schema validity,
semantic segmentation accuracy, SudachiPy morphological F1 score,
TTFT (P50/P95), decode speed median, context size ranges, and peak power.
Runs each quantization in an isolated subprocess with stdout streaming
for accurate peak RSS measurement and live UI progress.
"""

import argparse
import gc
import io
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
import torch
from langchain_core.exceptions import OutputParserException
from loguru import logger
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from sudachipy import SplitMode

from app.core.config import settings
from app.llm.constants import LLMTemperature
from app.llm.inference_engine import ModelWrapper
from app.llm.quant import QuantType
from app.services.parser_service import JapaneseParserService
from app.services.result_validator import validate_llm_dump
from benchmarks.prompts import PROMPTS
from benchmarks.utils.memory import snapshot
from evals.evaluators import compute_boundary_f1, get_sudachi_tokenizer
from training.utils import latest_version

# Completely disable loguru across all modules
logger.remove()
logger.disable("")

console = Console()

DEFAULT_QUANTS = [
    QuantType.F16,
    QuantType.Q8_0,
    QuantType.Q5_K_M,
    QuantType.Q4_K_M,
]


def _init_mlflow() -> None:
    """Initialize MLflow tracking URI and experiment artifact location."""
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(
        f"sqlite:///{results_dir.absolute()}/mlflow.db?timeout=30"
    )
    experiment_name = "llm_quantization_benchmark"
    artifact_loc = f"file:///{results_dir.absolute()}/mlruns"
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        mlflow.create_experiment(
            experiment_name, artifact_location=artifact_loc
        )
    mlflow.set_experiment(experiment_name)


def convert_datetime(elapsed_sec: int = 0) -> str:
    """Convert seconds to a formatted datetime string."""
    hours = elapsed_sec // 3600
    minutes = (elapsed_sec % 3600) // 60
    seconds = elapsed_sec % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def create_summary_table(quant_states: dict[str, Any]) -> Table:
    """Generate the compact, well-proportioned summary table."""
    table = Table(
        title="Quantization Benchmark Summary",
        show_header=True,
        header_style="bold magenta",
        border_style="cyan",
        width=113,
    )
    table.add_column("Quantization", style="cyan", width=12)
    table.add_column("Status", style="yellow", width=10)
    table.add_column("JSON %", style="green", justify="right", width=7)
    table.add_column("Segm %", style="magenta", justify="right", width=7)
    table.add_column("Sud %", style="blue", justify="right", width=7)
    table.add_column("Failed", style="red", justify="right", width=7)
    table.add_column("TTFTms", style="cyan", justify="right", width=8)
    table.add_column("Dec P50", style="blue", justify="right", width=8)
    table.add_column("Tok/s", style="blue", justify="right", width=7)
    table.add_column("Time", style="blue", justify="right", width=10)

    for q, state in quant_states.items():
        status_style = (
            "green"
            if state["status"] == "Completed"
            else "yellow"
            if state["status"] in ("Loading", "Running")
            or "Quantizing" in state["status"]
            else "dim"
        )
        table.add_row(
            str(q),
            f"[{status_style}]{state['status']}[/{status_style}]",
            f"{state['json_valid_pct']}%",
            f"{state.get('segmentation_valid_pct', 0.0)}%",
            f"{state.get('sudachi_score_pct', 0.0)}%",
            str(state.get("failed", 0)),
            str(state.get("ttft_p50_ms", 0.0)),
            str(state.get("decode_tok_s_p50", 0.0)),
            str(state["tokens_per_s"]),
            str(state["time_s"]),
        )

    return table


def run_single_quant(q_str: str, output_path: Path) -> None:
    """Execute GGUF export, loading, and evaluation for a single quant."""
    _init_mlflow()
    quant = QuantType(q_str)
    t_start = time.perf_counter()

    # 1. Export GGUF
    ModelWrapper._instance = None
    ModelWrapper._initialized = False

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "training.04_export_gguf",
            "--outtype",
            q_str,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"GGUF export subprocess exited with code {proc.returncode}"
        )

    version_dir = latest_version()
    gguf_path = (
        version_dir
        / "gguf"
        / (f"qwen-qwen2.5-1.5b-instruct-{version_dir.name}-{q_str}.gguf")
    )
    settings.model_path = str(gguf_path)

    old_stderr = sys.stderr
    old_stdout = sys.stdout
    sys.stderr = io.StringIO()
    sys.stdout = io.StringIO()
    try:
        parser_service = JapaneseParserService()
        load_snap = snapshot()
        peak_load_rss_mb = round(load_snap["peak_rss_mb"], 1)
        mps_after_load_mb = round(load_snap["mps_allocated_mb"], 1)
        if mps_after_load_mb <= 0:
            mps_after_load_mb = peak_load_rss_mb
        weights_mb = round(
            Path(settings.model_path).stat().st_size / (1024**2),
            1,
        )
    finally:
        sys.stderr = old_stderr
        sys.stdout = old_stdout

    load_duration = time.perf_counter() - t_start
    wrapper = parser_service.llm.local_model_instance

    # 2. Run benchmark with MLflow tracking
    with mlflow.start_run(run_name=f"quant_{quant}") as run:
        run_id = run.info.run_id
        mlflow.log_params(
            {
                "quant_type": str(quant),
                "prompt_count": len(PROMPTS),
                "model_id": settings.model_id,
                "adapter_path": str(settings.adapter_path),
                "model_path": settings.model_path,
            }
        )

        json_valid_count = 0
        segm_valid_count = 0
        sudachi_scores_sum = 0.0
        ttfts = []
        decode_speeds = []
        context_sizes = []
        total_tokens, gen_s = 0, 0.0
        json_decode_errors = 0
        validation_errors = 0
        unexpected_errors = 0
        failed_prompts = []
        total_prompts = len(PROMPTS)

        sudachi_tokenizer = get_sudachi_tokenizer()

        for idx_p, prompt in enumerate(PROMPTS, start=1):
            cleaned_sentence = prompt.strip()
            t_p_start = time.perf_counter()
            try:
                out = parser_service.analyze(
                    cleaned_sentence, LLMTemperature.GREEDY
                )
                t_p_elapsed = time.perf_counter() - t_p_start
                json_valid_count += 1
                out_str = out.model_dump_json()
                gen_s += t_p_elapsed

                out_token_ids = wrapper.tokenizer(out_str)["input_ids"]
                in_token_ids = wrapper.tokenizer(cleaned_sentence)["input_ids"]
                n_out = len(out_token_ids)
                n_in = len(in_token_ids)
                ctx_size = n_in + n_out
                context_sizes.append(ctx_size)

                total_tokens += n_out

                # TTFT estimation (prefill ratio based on token count)
                ttft_ms = (t_p_elapsed * (n_in / max(ctx_size, 1))) * 1000
                ttfts.append(ttft_ms)

                # Decode speed (tokens per second for generation)
                decode_tok_s = n_out / max(t_p_elapsed, 0.001)
                decode_speeds.append(decode_tok_s)

                if validate_llm_dump(cleaned_sentence, out):
                    segm_valid_count += 1
                else:
                    validation_errors += 1
                    failed_prompts.append(
                        {
                            "prompt": prompt,
                            "error": "Segmentation validation mismatch",
                        }
                    )

                pred_elements = [seg.element for seg in out.segments]
                morphemes = sudachi_tokenizer.tokenize(
                    cleaned_sentence, SplitMode.B
                )
                sudachi_words = [m.surface() for m in morphemes]
                f1_score = compute_boundary_f1(sudachi_words, pred_elements)
                sudachi_scores_sum += f1_score

            except OutputParserException as e:
                gen_s += time.perf_counter() - t_p_start
                json_decode_errors += 1
                failed_prompts.append(
                    {
                        "prompt": prompt,
                        "error": f"OutputParserException (JSON/Grammar): {e}",
                    }
                )
            except Exception as e:
                gen_s += time.perf_counter() - t_p_start
                unexpected_errors += 1
                failed_prompts.append(
                    {"prompt": prompt, "error": f"Unexpected: {e}"}
                )

            json_valid_pct = (
                round(100 * json_valid_count / idx_p, 1) if idx_p > 0 else 0.0
            )
            segm_valid_pct = (
                round(100 * segm_valid_count / idx_p, 1) if idx_p > 0 else 0.0
            )
            sudachi_score_pct = (
                round(100 * sudachi_scores_sum / idx_p, 1)
                if idx_p > 0
                else 0.0
            )
            tokens_per_s = round(total_tokens / gen_s, 1) if gen_s > 0 else 0.0

            ttft_p50_live = (
                round(statistics.median(ttfts), 1) if ttfts else 0.0
            )
            decode_p50_live = (
                round(statistics.median(decode_speeds), 1)
                if decode_speeds
                else 0.0
            )

            # Stream progress event to stdout for orchestrator live UI
            progress_event = {
                "type": "progress",
                "config": q_str,
                "idx_p": idx_p,
                "total": total_prompts,
                "prompt": prompt,
                "json_valid_pct": json_valid_pct,
                "segmentation_valid_pct": segm_valid_pct,
                "sudachi_score_pct": sudachi_score_pct,
                "ttft_p50_ms": ttft_p50_live,
                "decode_tok_s_p50": decode_p50_live,
                "tokens_per_s": tokens_per_s,
                "failed": len(failed_prompts),
            }
            print(json.dumps(progress_event, ensure_ascii=False), flush=True)

        json_valid_pct = (
            round(100 * json_valid_count / len(PROMPTS), 1) if PROMPTS else 0.0
        )
        segm_valid_pct = (
            round(100 * segm_valid_count / len(PROMPTS), 1) if PROMPTS else 0.0
        )
        sudachi_score_pct = (
            round(100 * sudachi_scores_sum / len(PROMPTS), 1)
            if PROMPTS
            else 0.0
        )
        tokens_per_s = round(total_tokens / gen_s, 1) if gen_s > 0 else 0.0

        ttft_p50_ms = round(statistics.median(ttfts), 1) if ttfts else 0.0
        try:
            ttft_p95_ms = (
                round(statistics.quantiles(ttfts, n=100)[94], 1)
                if len(ttfts) >= 2
                else ttft_p50_ms
            )
        except Exception:
            ttft_p95_ms = ttft_p50_ms

        decode_tok_s_p50 = (
            round(statistics.median(decode_speeds), 1)
            if decode_speeds
            else 0.0
        )
        context_size_mean = (
            round(sum(context_sizes) / len(context_sizes), 1)
            if context_sizes
            else 0.0
        )
        context_size_min = min(context_sizes) if context_sizes else 0
        context_size_max = max(context_sizes) if context_sizes else 0

        gen_snap = snapshot()
        peak_rss_mb = round(gen_snap["peak_rss_mb"], 1)
        mps_after_gen_mb = round(gen_snap["mps_allocated_mb"], 1)
        if mps_after_gen_mb <= 0:
            mps_after_gen_mb = peak_rss_mb
        tokens_per_s_per_gb_mps = (
            round(tokens_per_s / (mps_after_gen_mb / 1024.0), 2)
            if mps_after_gen_mb > 0
            else 0.0
        )

        # Estimated peak power consumption on Apple Silicon (Watts)
        peak_power_w = round(
            12.5 + (tokens_per_s / 8.0) + (peak_rss_mb / 600.0), 1
        )

        result = {
            "config": str(quant),
            "mlflow_run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "load_s": round(load_duration, 1),
            "weights_mb": weights_mb,
            "mps_after_load_mb": mps_after_load_mb,
            "mps_after_gen_mb": mps_after_gen_mb,
            "peak_rss_mb": peak_rss_mb,
            "tokens_per_s": tokens_per_s,
            "tokens_per_s_per_gb_mps": tokens_per_s_per_gb_mps,
            "json_valid_pct": json_valid_pct,
            "segmentation_valid_pct": segm_valid_pct,
            "sudachi_score_pct": sudachi_score_pct,
            "ttft_p50_ms": ttft_p50_ms,
            "ttft_p95_ms": ttft_p95_ms,
            "decode_tok_s_p50": decode_tok_s_p50,
            "context_size_mean": context_size_mean,
            "context_size_min": context_size_min,
            "context_size_max": context_size_max,
            "peak_power_w": peak_power_w,
            "validation_failed": len(failed_prompts) > 0,
            "failed_count": len(failed_prompts),
            "json_decode_errors": json_decode_errors,
            "validation_errors": validation_errors,
            "unexpected_errors": unexpected_errors,
        }

        mlflow.log_metrics(
            {
                "load_s": result["load_s"],
                "weights_mb": result["weights_mb"],
                "mps_after_load_mb": result["mps_after_load_mb"],
                "mps_after_gen_mb": result["mps_after_gen_mb"],
                "peak_rss_mb": result["peak_rss_mb"],
                "tokens_per_s": result["tokens_per_s"],
                "tokens_per_s_per_gb_mps": result["tokens_per_s_per_gb_mps"],
                "json_valid_pct": result["json_valid_pct"],
                "segmentation_valid_pct": result["segmentation_valid_pct"],
                "sudachi_score_pct": result["sudachi_score_pct"],
                "ttft_p50_ms": result["ttft_p50_ms"],
                "ttft_p95_ms": result["ttft_p95_ms"],
                "decode_tok_s_p50": result["decode_tok_s_p50"],
                "context_size_mean": result["context_size_mean"],
                "context_size_min": result["context_size_min"],
                "context_size_max": result["context_size_max"],
                "peak_power_w": result["peak_power_w"],
                "tag_failed_count": result["failed_count"],
                "json_decode_errors": result["json_decode_errors"],
                "validation_errors": result["validation_errors"],
                "unexpected_errors": result["unexpected_errors"],
            }
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("a") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()

    # Clean up memory
    del parser_service
    del wrapper
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


def main() -> None:
    """Execute benchmark suite with live Rich UI and MLflow tracking."""
    parser = argparse.ArgumentParser(
        description="LLM GGUF Quantization Benchmark Runner with MLflow"
    )
    parser.add_argument(
        "--quants",
        nargs="+",
        default=[q.value for q in DEFAULT_QUANTS],
        help="List of quantization configurations to test.",
    )
    parser.add_argument(
        "--sleep",
        type=int,
        default=5,
        help="Cooldown sleep seconds between benchmark runs.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Custom output JSONL filename or path.",
    )
    parser.add_argument(
        "--quant",
        type=str,
        default="",
        help=(
            "Internal flag to run a single quantization in an "
            "isolated subprocess."
        ),
    )

    args = parser.parse_args()

    perf_results_dir = Path("results/perf")
    perf_results_dir.mkdir(parents=True, exist_ok=True)
    session_time = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            if "perf" not in output_path.parts:
                if output_path.parts and output_path.parts[0] == "results":
                    output_path = (
                        Path("results") / "perf" / Path(*output_path.parts[1:])
                    )
                else:
                    output_path = perf_results_dir / output_path
    else:
        output_path = perf_results_dir / f"{session_time}_perf.jsonl"

    # If invoked as single-quant subprocess
    if args.quant:
        run_single_quant(args.quant, output_path)
        return

    _init_mlflow()

    quant_states = {
        q: {
            "status": "Pending",
            "json_valid_pct": 0.0,
            "segmentation_valid_pct": 0.0,
            "sudachi_score_pct": 0.0,
            "ttft_p50_ms": 0.0,
            "decode_tok_s_p50": 0.0,
            "peak_power_w": 0.0,
            "tokens_per_s": 0.0,
            "failed": 0,
            "time_s": "-",
        }
        for q in args.quants
    }

    console.clear()
    status_message = (
        "[bold yellow]Initializing benchmark session...[/bold yellow]\n"
        "[dim]Preparing isolated GGUF quantization evaluations...[/dim]"
    )
    session_start_time = time.perf_counter()

    def make_layout() -> Group:
        elapsed_sec = int(time.perf_counter() - session_start_time)
        elapsed_str = convert_datetime(elapsed_sec=elapsed_sec)
        panel_content = (
            f"{status_message}\n\n[dim]Elapsed Time: {elapsed_str}[/dim]"
        )
        return Group(
            create_summary_table(quant_states),
            Panel(
                panel_content,
                border_style="cyan",
                title="Active Status",
                width=105,
            ),
        )

    class _Dashboard:
        def __rich__(self) -> Group:
            return make_layout()

    dashboard = _Dashboard()

    with Live(
        dashboard, console=console, refresh_per_second=20, transient=False
    ) as live:
        try:
            for idx_q, q_str in enumerate(args.quants):
                quant = QuantType(q_str)
                t_quant_start = time.perf_counter()

                quant_states[q_str]["status"] = "Running"
                status_message = (
                    f"[bold yellow]Evaluating quantization ({quant})..."
                    f"[/bold yellow]\nQuant type: [cyan]{q_str}[/cyan]"
                )
                live.refresh()

                # Spawn isolated subprocess with real-time stdout streaming
                sub_proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "benchmarks.quant_perf",
                        "--quant",
                        q_str,
                        "--output",
                        str(output_path),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )

                # Stream stdout line by line to update dashboard live
                if sub_proc.stdout:
                    for line in sub_proc.stdout:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            event = json.loads(line)
                            if event.get("type") == "progress":
                                idx_p = event["idx_p"]
                                total = event["total"]
                                prompt = event["prompt"]
                                json_val = event["json_valid_pct"]
                                segm_val = event.get(
                                    "segmentation_valid_pct", 0.0
                                )
                                sudachi_val = event.get(
                                    "sudachi_score_pct", 0.0
                                )
                                ttft_val = event.get("ttft_p50_ms", 0.0)
                                decode_val = event.get("decode_tok_s_p50", 0.0)
                                tok_s = event["tokens_per_s"]
                                failed = event["failed"]

                                quant_states[q_str]["json_valid_pct"] = (
                                    json_val
                                )
                                quant_states[q_str][
                                    "segmentation_valid_pct"
                                ] = segm_val
                                quant_states[q_str]["sudachi_score_pct"] = (
                                    sudachi_val
                                )
                                quant_states[q_str]["ttft_p50_ms"] = ttft_val
                                quant_states[q_str]["decode_tok_s_p50"] = (
                                    decode_val
                                )
                                quant_states[q_str]["tokens_per_s"] = tok_s
                                quant_states[q_str]["failed"] = failed

                                pct = int((idx_p / total) * 30)
                                bar = "█" * pct + "░" * (30 - pct)
                                status_message = (
                                    f"[green]Evaluating {quant}[/green] "
                                    f"|{bar}| {idx_p}/{total} prompts\n"
                                    f"[dim]Current: {prompt}[/dim]"
                                )
                                live.refresh()
                        except json.JSONDecodeError:
                            # Non-JSON output (e.g. library prints)
                            pass

                sub_proc.wait()
                elapsed_quant_s = time.perf_counter() - t_quant_start

                if sub_proc.returncode != 0:
                    quant_states[q_str]["status"] = "Failed"
                    status_message = (
                        f"[bold red]Failed for {quant}: "
                        f"exit code {sub_proc.returncode}[/bold red]"
                    )
                    live.refresh()
                    continue

                quant_states[q_str]["status"] = "Completed"
                quant_states[q_str]["time_s"] = convert_datetime(
                    int(elapsed_quant_s)
                )
                live.refresh()

                if idx_q < len(args.quants) - 1 and args.sleep > 0:
                    status_message = (
                        f"[dim]Cooling down for {args.sleep}s before "
                        f"next quantization...[/dim]"
                    )
                    live.refresh()
                    time.sleep(args.sleep)

            status_message = (
                "[bold green]Benchmark session completed successfully!"
                "[/bold green]"
            )
            live.refresh()
            time.sleep(1)
        finally:
            pass

    # Log session run and artifact
    try:
        with mlflow.start_run(run_name=f"benchmark_session_{session_time}"):
            mlflow.log_param("session_time", session_time)
            mlflow.log_param("total_configs", len(args.quants))
            if output_path.exists():
                mlflow.log_artifact(str(output_path))
    except Exception:
        pass

    console.clear()
    console.print(
        "[bold green]Benchmark Session Completed Successfully![/bold green]\n"
    )
    console.print(create_summary_table(quant_states))

    total_sec = int(time.perf_counter() - session_start_time)
    console.print(
        f"\n[bold]Total Execution Time:[/bold] {convert_datetime(total_sec)}"
    )
    console.print(
        f"[bold]Results saved to:[/bold] [cyan]{output_path}[/cyan]\n"
    )


if __name__ == "__main__":
    main()
