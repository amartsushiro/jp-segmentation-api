"""Numerical noise and inference consistency measurements for GGUF/Metal.

Commands:

  uv run -m benchmarks.numerics kernel
      Model-free microtest: repeated f16 matmul on the device (MPS/CPU).
      Answers: Are the device kernels deterministic?

  uv run -m benchmarks.numerics run <quant> [--prompt "..."]
      Loads the GGUF model with the given quantization using ModelWrapper
      and evaluates inference consistency (repeated runs of the same prompt).

  uv run -m benchmarks.numerics compare <a.json> <b.json>
      Compares results saved by two different runs.

Writes directly to results/numerics/YYYYMMDD_HHMMSS_numerics.jsonl.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from app.core.config import settings
from app.llm.inference_engine import ModelWrapper
from app.services.parser_service import JapaneseParserService
from benchmarks.utils.diagnostics import max_abs_diff
from training.utils import latest_version

RESULTS_DIR = Path("results/numerics")
session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
RESULTS_FILE = RESULTS_DIR / f"{session_time}_numerics.jsonl"

DEFAULT_PROMPT = "これはあお車です"
N_REPEATS = 5

# Standard dimensions for Qwen2.5-1.5B (MLP layer) for kernel microtests
HIDDEN = 1536
INTERMEDIATE = 8960


def _default_device() -> str:
    """Return default computing device (MPS or CPU)."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _sync(device: str) -> None:
    """Synchronize MPS device if active."""
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


@torch.inference_mode()
def kernel_matmul_test(
    device: str, repeats: int = N_REPEATS
) -> dict[str, Any]:
    """f16 matmul with the same input to measure kernel determinism."""
    gen = torch.Generator().manual_seed(0)
    w_cpu = torch.randn(
        INTERMEDIATE, HIDDEN, generator=gen, dtype=torch.float16
    )
    w = w_cpu.to(device)

    out: dict[str, Any] = {}
    for name, t in (("decode_T1", 1), ("prefill_T128", 128)):
        x_cpu = torch.randn(t, HIDDEN, generator=gen, dtype=torch.float16)
        x = x_cpu.to(device)

        first = x @ w.T
        _sync(device)
        worst = 0.0
        for _ in range(repeats):
            again = x @ w.T
            _sync(device)
            worst = max(worst, max_abs_diff(first, again))

        ref = x_cpu.float() @ w_cpu.float().T
        out[name] = {
            "repeat_noise": worst,
            "err_vs_fp32_cpu": max_abs_diff(first, ref),
        }
    return out


def _append_result(result: dict[str, Any]) -> None:
    """Append result dict to results file."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with RESULTS_FILE.open("a") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush()


def cmd_kernel(args: argparse.Namespace) -> None:
    """Run kernel matmul determinism test."""
    device = args.device or _default_device()
    result = {
        "test": "kernel_matmul",
        "device": device,
        "torch": torch.__version__,
        **kernel_matmul_test(device),
    }
    _append_result(result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


def cmd_run(args: argparse.Namespace) -> None:
    """Run model inference consistency test."""
    version_dir = latest_version()
    gguf_path = (
        version_dir
        / "gguf"
        / f"qwen-qwen2.5-1.5b-instruct-{version_dir.name}-{args.quant}.gguf"
    )
    if not gguf_path.exists():
        raise SystemExit(
            f"GGUF model not found at {gguf_path}. Run training first."
        )

    settings.model_path = str(gguf_path)

    # Reset ModelWrapper singleton state
    ModelWrapper._instance = None
    ModelWrapper._initialized = False

    parser_service = JapaneseParserService()

    t_start = time.perf_counter()
    outputs = []
    for i in range(N_REPEATS):
        res = parser_service.analyze(args.prompt)
        outputs.append(res.model_dump_json())
    duration = time.perf_counter() - t_start

    # Check stability of output across repeats
    all_identical = all(o == outputs[0] for o in outputs)

    result = {
        "test": "model_inference_consistency",
        "config": args.quant,
        "model_path": str(gguf_path),
        "prompt": args.prompt,
        "repeats": N_REPEATS,
        "all_identical": all_identical,
        "duration_s": round(duration, 2),
        "outputs": outputs,
    }

    # Save artifact
    output_json_path = (
        RESULTS_DIR / f"run_{args.quant}_{int(time.time())}.json"
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with output_json_path.open("w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    result["saved_file"] = str(output_json_path)

    _append_result(result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


def cmd_compare(args: argparse.Namespace) -> None:
    """Compare two inference result files."""
    p_a = Path(args.a)
    p_b = Path(args.b)
    if not p_a.exists() or not p_b.exists():
        raise SystemExit("One or both comparison files do not exist.")

    with p_a.open("r") as f:
        a = json.load(f)
    with p_b.open("r") as f:
        b = json.load(f)

    identical = a.get("outputs") == b.get("outputs")
    result = {
        "test": "comparison",
        "files": [args.a, args.b],
        "outputs_identical": identical,
    }
    _append_result(result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_kernel = sub.add_parser("kernel", help="Model-free matmul microtest")
    p_kernel.add_argument("--device", default=None)
    p_kernel.set_defaults(func=cmd_kernel)

    p_run = sub.add_parser(
        "run", help="Inference consistency test with GGUF model"
    )
    p_run.add_argument("quant", help="f16, q8_0, q5_k_m, q4_k_m, etc.")
    p_run.add_argument("--prompt", default=DEFAULT_PROMPT)
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser(
        "compare", help="Compare two inference JSON result files"
    )
    p_cmp.add_argument("a")
    p_cmp.add_argument("b")
    p_cmp.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
