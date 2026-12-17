"""Convert fused HF model checkpoint to GGUF format for llama.cpp using uv."""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

import llama_cpp
from loguru import logger

from training.utils import fix_tokenizer_config, latest_version

CACHE = Path(".cache/llama-cpp")
LLAMA = CACHE / "llama.cpp"
LLAMA_REF = "master"

# Mapping of quant types to llama_ftype integer codes for llama_model_quantize
FTYPE_MAP = {
    "f16": 1,
    "q8_0": 7,
    "q4_0": 2,
    "q4_1": 3,
    "q4_k_m": 12,
    "q5_k_m": 14,
}


def run(*cmd: Any) -> None:
    """Execute a subprocess command with logging.

    Args:
        *cmd: Command parts to execute.
    """
    cmd_str = " ".join(str(c) for c in cmd)
    logger.info("Running command: $ {}", cmd_str)
    subprocess.run([str(c) for c in cmd], check=True)


def setup_llama() -> None:
    """Clone llama.cpp repository if not already present."""
    CACHE.mkdir(parents=True, exist_ok=True)
    if not LLAMA.exists():
        logger.info(
            "Cloning llama.cpp repository from branch '{}'...", LLAMA_REF
        )
        run(
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            LLAMA_REF,
            "https://github.com/ggml-org/llama.cpp",
            LLAMA,
        )
    else:
        logger.info("llama.cpp repository already exists at {}", LLAMA)


def main(outtype: str = "f16") -> Path:
    """Run GGUF export and optional post-quantization pipeline.

    Args:
        outtype: GGUF quantization type (e.g. f16, q8_0, q5_k_m, q4_k_m).

    Returns:
        Path to the exported .gguf file.
    """
    version = latest_version()
    src = version / "fused"
    if not src.is_dir():
        logger.error("Fused model directory not found: {}", src)
        sys.exit(1)

    # Ensure tokenizer config is normalized at the root checkpoint level
    fix_tokenizer_config(src)

    out_dir = version / "gguf"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"qwen-qwen2.5-1.5b-instruct-{version.name}-{outtype}.gguf"

    logger.info("Ensuring llama.cpp repository is available...")
    setup_llama()

    req_file = LLAMA / "requirements" / "requirements-convert_hf_to_gguf.txt"
    gguf_py = LLAMA / "gguf-py"
    script_path = LLAMA / "convert_hf_to_gguf.py"

    # convert_hf_to_gguf.py supports f16 and q8_0 natively
    base_outtype = outtype if outtype in ["f16", "f32", "q8_0"] else "f16"
    base_out = (
        out
        if base_outtype == outtype
        else out_dir / f"qwen-qwen2.5-1.5b-instruct-{version.name}-f16.gguf"
    )

    logger.info(
        "Converting fused model from {} to GGUF format ({}) using uv -> {}",
        src,
        base_outtype,
        base_out,
    )
    run(
        "uv",
        "run",
        "--with-requirements",
        str(req_file),
        "--with",
        str(gguf_py),
        "python",
        str(script_path),
        str(src),
        "--outfile",
        str(base_out),
        "--outtype",
        base_outtype,
    )

    # If a specific K-quant, post-quant using llama_model_quantize
    if base_outtype != outtype:
        if outtype not in FTYPE_MAP:
            logger.error("Unsupported quantization outtype: {}", outtype)
            sys.exit(1)

        logger.info(
            "Post-quantizing {} to {} using llama_model_quantize -> {}",
            base_out,
            outtype,
            out,
        )
        params = llama_cpp.llama_model_quantize_default_params()
        params.ftype = FTYPE_MAP[outtype]
        res = llama_cpp.llama_model_quantize(
            str(base_out).encode("utf-8"),
            str(out).encode("utf-8"),
            params,
        )
        if res != 0:
            logger.error("Failed to quantize model, return code: {}", res)
            sys.exit(1)

    logger.success("GGUF export successfully completed: {}", out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert fused HF model checkpoint to GGUF format."
    )
    parser.add_argument(
        "--outtype",
        default="f16",
        help="GGUF output quantization type (f16, q8_0, q5_k_m, q4_k_m, etc.)",
    )
    args = parser.parse_args()
    main(outtype=args.outtype)
