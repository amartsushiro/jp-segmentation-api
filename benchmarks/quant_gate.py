"""Comprehensive Quantization & Temperature Prompt Benchmark Runner.

Evaluates prompts across quantization configurations:
- Fixed Summary Table at the top that never scrolls.
- Dynamic status and chunky progress bar at the bottom updating in-place.
- Real-time time tracking in HH:MM:SS format via a dedicated ticker thread.
- Final summary table and total duration printed upon completion.
"""

import argparse
import gc
import io
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

import torch
from loguru import logger
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from app.core.config import settings
from app.llm.constants import LLMTemperature
from app.llm.inference_engine import ModelWrapper
from app.llm.quant import QuantType
from app.services.parser_service import JapaneseParserService
from app.services.result_validator import validate_llm_dump
from benchmarks.prompts import PROMPTS
from training.utils import latest_version

# Completely disable loguru across all modules to prevent output spam
logger.remove()
logger.disable("")

console = Console()

DEFAULT_QUANTS = [
    QuantType.F16,
    QuantType.Q8_0,
    QuantType.Q5_K_M,
    QuantType.Q4_K_M,
]


class QuantState(TypedDict):
    """State tracking for a quantization configuration benchmark."""

    status: str
    success: int
    failed: int
    time_s: str


def convert_datetime(elapsed_sec: int = 0) -> str:
    """Convert seconds to a formatted datatime string."""
    hours = elapsed_sec // 3600
    minutes = (elapsed_sec % 3600) // 60
    seconds = elapsed_sec % 60
    elapsed_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return elapsed_str


def create_summary_table(quant_states: dict[str, QuantState]) -> Table:
    """Generate the compact, well-proportioned summary table."""
    table = Table(
        title="Quantization Benchmark Summary",
        show_header=True,
        header_style="bold magenta",
        border_style="cyan",
        width=80,
    )
    table.add_column("Quantization", style="cyan", width=18)
    table.add_column("Status", style="yellow", width=14)
    table.add_column("Success", style="green", justify="right", width=10)
    table.add_column("Failed", style="red", justify="right", width=10)
    table.add_column("Time", style="blue", justify="right", width=18)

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
            str(state["success"]),
            str(state["failed"]),
            str(state["time_s"]),
        )

    return table


def main() -> None:
    """Execute benchmark suite with a fixed summary table."""
    parser = argparse.ArgumentParser(
        description="Comprehensive Quantization & Temperature Prompt Benchmark"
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
        default=3,
        help="Cooldown sleep seconds between quantizations.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Custom output JSONL filename or path.",
    )

    args = parser.parse_args()

    quant_results_dir = Path("results/quant")
    quant_results_dir.mkdir(parents=True, exist_ok=True)

    session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            if "quant" not in output_path.parts:
                if output_path.parts and output_path.parts[0] == "results":
                    output_path = (
                        Path("results")
                        / "quant"
                        / Path(*output_path.parts[1:])
                    )
                else:
                    output_path = quant_results_dir / output_path
    else:
        output_path = quant_results_dir / f"{session_time}_quant.jsonl"

    quant_states: dict[str, QuantState] = {
        q: {
            "status": "Pending",
            "success": 0,
            "failed": 0,
            "time_s": "-",
        }
        for q in args.quants
    }

    console.clear()

    status_message = (
        "[bold yellow]Loading weights...[/bold yellow]\n"
        "[dim]Initializing benchmark session...[/dim]"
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
                width=85,
            ),
        )

    class _Dashboard:
        """Re-renders each frame."""

        def __rich__(self) -> Group:
            return make_layout()

    dashboard = _Dashboard()

    with Live(
        dashboard, console=console, refresh_per_second=20, transient=False
    ) as live:
        try:
            for q_str in args.quants:
                quant = QuantType(q_str)

                # 1. Export GGUF and load weights
                quant_states[q_str]["status"] = "Quantizing |"
                status_message = (
                    f"[bold yellow]Exporting & Quantizing GGUF ({quant}) "
                    f"|[/bold yellow]\nQuantization type: [cyan]{q_str}[/cyan]"
                )
                live.refresh()

                # Reset ModelWrapper singleton state
                ModelWrapper._instance = None
                ModelWrapper._initialized = False

                t_start = time.perf_counter()
                spinner_chars = [
                    "⠋",
                    "⠙",
                    "⠹",
                    "⠸",
                    "⠼",
                    "⠴",
                    "⠦",
                    "⠧",
                    "⠇",
                    "⠏",
                ]
                spinner_idx = 0

                try:
                    proc = subprocess.Popen(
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
                    while proc.poll() is None:
                        char = spinner_chars[spinner_idx % len(spinner_chars)]
                        spinner_idx += 1
                        quant_states[q_str]["status"] = f"Quantizing {char}"
                        status_message = (
                            f"[bold yellow]Export & Quantizing GGUF ({quant}) "
                            f"{char}[/bold yellow]\nQuant type: "
                            f"[cyan]{q_str}[/cyan]"
                        )
                        live.refresh()
                        time.sleep(0.1)

                    if proc.returncode != 0:
                        raise RuntimeError(
                            f"Subprocess exited with code {proc.returncode}"
                        )

                    quant_states[q_str]["status"] = "Loading"
                    status_message = (
                        f"[bold yellow]Loading weights ({quant})"
                        f"...[/bold yellow]\n"
                        f"Quantization type: [cyan]{q_str}[/cyan]"
                    )
                    live.refresh()

                    version_dir = latest_version()
                    gguf_path = (
                        version_dir
                        / "gguf"
                        / (
                            f"qwen-qwen2.5-1.5b-instruct-"
                            f"{version_dir.name}-{q_str}.gguf"
                        )
                    )
                    settings.model_path = str(gguf_path)

                    old_stderr = sys.stderr
                    old_stdout = sys.stdout
                    sys.stderr = io.StringIO()
                    sys.stdout = io.StringIO()
                    try:
                        parser_service = JapaneseParserService()
                    finally:
                        sys.stderr = old_stderr
                        sys.stdout = old_stdout
                except Exception as e:
                    quant_states[q_str]["status"] = "Failed"
                    status_message = (
                        f"[bold red]Failed to load model for {quant}: "
                        f"{e}[/bold red]"
                    )
                    live.refresh()
                    continue

                load_duration = time.perf_counter() - t_start
                quant_states[q_str]["status"] = "Running"

                wrapper = parser_service.llm.local_model_instance
                results: list[dict[str, Any]] = []

                t_sweep_start = time.perf_counter()

                total_prompts = len(PROMPTS)
                for idx, prompt in enumerate(PROMPTS, start=1):
                    cleaned_sentence = prompt.strip()
                    passed_temp = "failed"
                    status = "failed"
                    last_error = None
                    tokens_count = 0
                    gen_duration = 0.0

                    # Update bottom status with chunky ASCII progress bar
                    pct = int((idx / total_prompts) * 30)
                    bar = "█" * pct + "░" * (30 - pct)
                    status_message = (
                        f"[green]Evaluating {quant}[/green] |{bar}| "
                        f"{idx}/{total_prompts} prompts\n"
                        f"[dim]Current: {prompt}[/dim]"
                    )
                    live.refresh()
                    live.refresh()

                    for temp in LLMTemperature:
                        t_prompt_start = time.perf_counter()
                        try:
                            out = parser_service.analyze(
                                cleaned_sentence, temperature=temp
                            )
                            out_str = out.model_dump_json()
                            gen_duration = time.perf_counter() - t_prompt_start

                            if validate_llm_dump(
                                reference=cleaned_sentence, llm_out=out
                            ):
                                passed_temp = str(float(temp.value))
                                status = "success"
                                tokens_count = len(
                                    wrapper.tokenizer(out_str)["input_ids"]
                                )
                                quant_states[q_str]["success"] += 1
                                break
                            else:
                                last_error = "Validation failed"
                        except Exception as e:
                            gen_duration = time.perf_counter() - t_prompt_start
                            last_error = str(e)

                    if status == "failed":
                        quant_states[q_str]["failed"] += 1

                    record = {
                        "prompt": prompt,
                        "quant": str(quant),
                        "temperature_passed": passed_temp,
                        "status": status,
                        "error": last_error if status == "failed" else None,
                        "tokens": tokens_count,
                        "gen_s": round(gen_duration, 2),
                        "timestamp": datetime.now().isoformat(),
                    }

                    results.append(record)

                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    with output_path.open("a") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        f.flush()

                    # Refresh table stats live
                    live.refresh()

                sweep_duration = time.perf_counter() - t_sweep_start
                elapsed_quant_s = load_duration + sweep_duration
                quant_states[q_str]["status"] = "Completed"
                quant_states[q_str]["time_s"] = convert_datetime(
                    int(elapsed_quant_s),
                )
                live.refresh()

                # Clean up memory
                del parser_service
                del wrapper
                gc.collect()
                if torch.backends.mps.is_available():
                    torch.mps.synchronize()
                    torch.mps.empty_cache()

                if q_str != args.quants[-1] and args.sleep > 0:
                    status_message = (
                        f"[dim]Cooling down for {args.sleep}s before "
                        f"next quantization...[/dim]"
                    )
                    live.refresh()
                    time.sleep(args.sleep)

            status_message = (
                "[bold green]Benchmark session completed "
                "successfully![/bold green]"
            )
            live.refresh()
            time.sleep(1)
        finally:
            pass

    console.clear()
    console.print(
        "[bold green]Benchmark Session Completed Successfully![/bold green]\n"
    )
    console.print(create_summary_table(quant_states))

    total_sec = int(time.perf_counter() - session_start_time)
    th = total_sec // 3600
    tm = (total_sec % 3600) // 60
    ts = total_sec % 60
    console.print(
        f"\n[bold]Total Execution Time:[/bold] {th:02d}:{tm:02d}:{ts:02d}"
    )
    console.print(
        f"[bold]Results saved to:[/bold] [cyan]{output_path}[/cyan]\n"
    )


if __name__ == "__main__":
    main()
