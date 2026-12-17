"""Local causal LLM wrapper and generation engine using llama.cpp.

This module provides the ``ModelWrapper`` class to load GGUF models
and run structured inference using llama-cpp-python with Metal acceleration
and native grammar-based JSON schema constraints (GBNF) on Apple Silicon.
"""

import json
import threading
from typing import Any, cast

from llama_cpp import Llama, LlamaGrammar  # type: ignore[attr-defined]
from loguru import logger
from pydantic import ValidationError

from app.llm.constants import LLMTemperature
from app.schemas.llm import BodyResponse
from app.schemas.parser import JapaneseSentenceAnalysis


def get_model_wrapper(
    model_path: str,
    n_gpu_layers: int = -1,
    n_ctx: int = 2048,
) -> "ModelWrapper":
    """ModelWrapper Factory with cache to ensure singleton pattern."""
    return ModelWrapper(
        model_path=model_path,
        n_gpu_layers=n_gpu_layers,
        n_ctx=n_ctx,
    )


class ModelWrapper:
    """Wrap GGUF causal LLM via llama-cpp-python with grammar rules."""

    _instance: "ModelWrapper | None" = None
    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False

    model_path: str
    n_gpu_layers: int
    n_ctx: int
    _llm: Llama | None
    _schema: dict[str, Any]
    _grammar: LlamaGrammar | None

    def __new__(
        cls,
        model_path: str,
        n_gpu_layers: int = -1,
        n_ctx: int = 2048,
    ) -> "ModelWrapper":
        """Ensure singleton pattern and return the ModelWrapper instance.

        Args:
            model_path: Path to the GGUF model file.
            n_gpu_layers: Number of layers to offload to GPU (Metal).
            n_ctx: Context window size.

        Returns:
            ModelWrapper: The singleton instance of the wrapper.

        Raises:
            ValueError: If an instance already exists with different
                parameters.
        """
        if cls._instance is not None:
            if cls._instance.model_path != model_path:
                raise ValueError(
                    "ModelWrapper already implemented with other params."
                )
            return cls._instance
        cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        model_path: str,
        n_gpu_layers: int = -1,
        n_ctx: int = 2048,
    ):
        """Initialize the GGUF model wrapper lazily.

        Args:
            model_path: Path to the GGUF model file.
            n_gpu_layers: Number of layers to offload to GPU (Metal).
            n_ctx: Context window size.
        """
        if self._initialized:
            return

        self.model_path = model_path
        self.n_gpu_layers = n_gpu_layers
        self.n_ctx = n_ctx
        self._llm = None
        self._schema = JapaneseSentenceAnalysis.model_json_schema()
        self._grammar = LlamaGrammar.from_json_schema(json.dumps(self._schema))

        logger.info("Model Wrapper initialized (lazy load): {}", self)

        self._initialized = True

    @property
    def llm(self) -> Llama:
        """Retrieve or lazily initialize the Llama model instance."""
        if self._llm is None:
            logger.info(
                "Loading GGUF model from {} (n_gpu_layers={})...",
                self.model_path,
                self.n_gpu_layers,
            )
            self._llm = Llama(
                model_path=self.model_path,
                n_gpu_layers=self.n_gpu_layers,
                n_ctx=self.n_ctx,
                verbose=False,
            )
        return self._llm

    @property
    def model(self) -> Llama:
        """Alias for the underlying Llama instance."""
        return self.llm

    @property
    def tokenizer(self) -> Any:
        """Provide a tokenizer-compatible interface for llama.cpp."""

        class _LlamaTokenizer:
            def __init__(self, llm: Llama):
                self._llm = llm

            def __call__(
                self, text: str, **kwargs: Any
            ) -> dict[str, list[int]]:
                ids = self._llm.tokenize(text.encode("utf-8"))
                return {"input_ids": ids}

            def decode(self, token_ids: list[int]) -> str:
                return self._llm.detokenize(token_ids).decode(
                    "utf-8",
                    errors="ignore",
                )

        return _LlamaTokenizer(self.llm)

    def __str__(self) -> str:
        """Format model configuration details as an aligned text table.

        Returns:
            str: A human-readable table showing the model path, GPU layers,
               and context size.
        """
        rows = [
            ("Model Path:", self.model_path),
            ("GPU Layers:", str(self.n_gpu_layers)),
            ("Context Length:", str(self.n_ctx)),
            ("Backend:", "llama.cpp (Metal + GBNF Grammar)"),
        ]

        lines = [f"{'Parameter':<14} | {'Value':<18}"]
        lines.append("-" * 35)
        for params, value in rows:
            lines.append(f"{params:<14} | {value:<18}")

        return "\n".join(lines)

    def generate(
        self,
        params: BodyResponse,
        temperature: LLMTemperature = LLMTemperature.GREEDY,
    ) -> str:
        """Generate structured Japanese analysis safely with grammar rules.

        Args:
            params: Request parameters containing ``prompt`` and
                ``max_new_tokens``.
            temperature: Sampling temperature. Values greater than ``0.0``
                scale logits before sampling; ``0.0`` selects the highest
                probability token greedily.

        Returns:
            str: The validated and generated JSON string matching the schema.
        """
        with self._lock:
            logger.info(
                (
                    "Structured generation started: (temperature:{},"
                    " max_new_tokens:{})"
                ),
                temperature,
                params.max_new_tokens,
            )

            try:
                temp_val = float(temperature)
                response = cast(
                    dict[str, Any],
                    self.llm(
                        prompt=params.prompt,
                        temperature=temp_val,
                        max_tokens=params.max_new_tokens,
                        grammar=self._grammar,
                        stop=["<|im_end|>", "</s>", "<|endoftext|>"],
                    ),
                )

                raw_json = response["choices"][0]["text"]
                parsed = JapaneseSentenceAnalysis.model_validate_json(raw_json)
                return parsed.model_dump_json()

            except ValidationError as e:
                logger.error(
                    "Validation error: output does not match schema: {}",
                    e,
                )
                raise ValueError(
                    f"Generated output failed schema validation: {e}"
                ) from e
            except Exception as e:
                logger.error(
                    "Error during llama.cpp generation: {}",
                    e,
                )
                raise RuntimeError(
                    f"An error occurred during LLM generation: {e}"
                ) from e
