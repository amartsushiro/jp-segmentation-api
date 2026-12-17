"""GGUF Quantization types by llama.cpp and Metal (MPS) acceleration."""

from enum import Enum


class QuantType(str, Enum):
    """Supported GGUF quantization types for llama.cpp / Metal."""

    F16 = "f16"
    Q8_0 = "q8_0"
    Q5_K_M = "q5_k_m"
    Q4_K_M = "q4_k_m"
