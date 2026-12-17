"""LangChain integration adapter for local causal language models.

This module bridges local model wrappers with LangChain's LLM interface
to enable standardized text generation within chains.
"""

from typing import Any

from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from loguru import logger

from app.llm.constants import LLMTemperature
from app.llm.inference_engine import ModelWrapper
from app.schemas.llm import BodyResponse


class LocalCausalModelAdapter(LLM):
    """LangChain LLM wrapper around a local causal language model.

    Attributes:
        wrapper: Underlying model wrapper used to generate.
        max_new_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperature used during generation.
    """

    wrapper: ModelWrapper
    max_new_tokens: int = 1000
    temperature: LLMTemperature = LLMTemperature.GREEDY

    @property
    def _llm_type(self) -> str:
        """Return a string identifier for this LLM implementation."""
        return "local_causal_lm"

    def _call(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        """Generate a response from the local modal for a given prompt.

        Args:
            prompt: Input prompt sent to the model.
            stop: Optional list of stop sequence.
            run_manager: Optional callback manager for the LLM run.
            **kwargs: Additional keyword arguments passed to the call.

        Return:
            Generated text with any leading prompt echo removed.
        """
        params = BodyResponse(
            prompt=prompt,
            max_new_tokens=self.max_new_tokens,
        )

        try:
            full_text = str(self.wrapper.generate(params, self.temperature))
        except (RuntimeError, ValueError) as e:
            logger.warning(f"Runtime error during generation: {e}")
            return ""

        if full_text.startswith(prompt):
            return full_text[len(prompt) :].strip()

        return full_text.strip()
