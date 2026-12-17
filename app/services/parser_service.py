"""Service module for parsing and analyzing Japanese sentences.

This module provides the JapaneseParserService class which leverages LangChain
and LLMs to parse and structure natural language text into Pydantic contracts.
"""

import threading
from typing import Any, cast

from cachetools import LRUCache
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import BaseMessage
from langchain_core.prompts import BasePromptTemplate
from langchain_core.runnables import Runnable
from loguru import logger

from app.core.exceptions import LLMValidationError
from app.llm.client import LLMClient
from app.llm.constants import LLMTemperature
from app.llm.prompts import get_parser_prompt, parser
from app.schemas.parser import JapaneseSentenceAnalysis
from app.services.result_validator import validate_llm_dump


class JapaneseParserService:
    """Casual LM service for parsing Japanese sentences.

    Attributes:
        llm: The underlying language model client instance.
        chain: The execution LCEL chain combining the prompt
               and the structured LLM.
    """

    llm: LLMClient
    chain: Runnable[dict[str, Any], JapaneseSentenceAnalysis] | None
    _cache: LRUCache[str, Any]
    _cache_lock: threading.Lock

    def __init__(self, quant: Any = None) -> None:
        self.llm = LLMClient()
        self.chain = None
        self._cache = LRUCache(maxsize=256)
        self._cache_lock = threading.Lock()

    def get_cache_stats(self) -> dict[str, int]:
        """Retrieve current LRU cache size statistics.

        Returns:
            Dict containing 'currsize' and 'maxsize'.
        """
        with self._cache_lock:
            return {
                "currsize": int(self._cache.currsize),
                "maxsize": int(self._cache.maxsize),
            }

    def _run_chain(
        self,
        temperature: LLMTemperature = LLMTemperature.GREEDY,
    ) -> None:
        """Build and store the LCEL chain used for inference.

        Composes the parser prompt, the language model runnable configured
        with the given temperature, and the output parser into a single
        LCEL pipeline using the ``|`` operator. The resulting chain is
        saved in ``self.chain`` for later invocation.

        Args:
            temperature: Sampling temperature passed to the language
                model when it is instantiated. Higher values produce
                more varied outputs, while lower values produce more
                deterministic ones.

        Returns:
            None. The chain is stored as a side effect on ``self.chain``.
        """
        prompt: BasePromptTemplate[Any] = get_parser_prompt()
        llm_runnable = cast(
            Runnable[LanguageModelInput, BaseMessage],
            self.llm.get_llm(temperature=temperature),
        )
        self.chain = prompt | llm_runnable | parser

    def analyze(
        self,
        sentence: str,
        temperature: LLMTemperature = LLMTemperature.GREEDY,
    ) -> JapaneseSentenceAnalysis:
        """Analyzes a Japanese sentence into linguistic data.

        Args:
            sentence: The japanese sentence to be analyzed.
            temperature: Sampling temperature values.

        Returns:
            JapaneseSentenceAnalysis:
                The structured analysis result matching the schema.
        """
        cleaned_sentence = sentence.strip()
        temp_val = float(temperature)
        cache_key = f"{cleaned_sentence}:{temp_val}"
        with self._cache_lock:
            if cache_key in self._cache:
                logger.info(
                    f"Cache hit for sentence: {cleaned_sentence} "
                    f"(temp: {temp_val})"
                )
                return cast(JapaneseSentenceAnalysis, self._cache[cache_key])

        self._run_chain(temperature)
        if self.chain is None:
            raise RuntimeError("chain has not initialized")

        result = self.chain.invoke({"sentence": cleaned_sentence})
        if isinstance(result, JapaneseSentenceAnalysis):
            result = JapaneseSentenceAnalysis.model_validate(result)

        with self._cache_lock:
            self._cache[cache_key] = result
        return result

    def analyze_with_retry(
        self,
        cleaned_sentence: str,
    ) -> JapaneseSentenceAnalysis:
        """Analyzes a Japanese sentence with retries for output parsing.

        Args:
            cleaned_sentence (str): The Japanese sentence to be analyzed.

        Returns:
            JapaneseSentenceAnalysis:
                The structured analysis result matching the schema.
        """
        for attempt, temperature in enumerate(LLMTemperature):
            try:
                llm_out = self.analyze(
                    cleaned_sentence,
                    temperature,
                )
                if validate_llm_dump(
                    reference=cleaned_sentence,
                    llm_out=llm_out,
                ):
                    return llm_out
            except OutputParserException as e:
                logger.warning(f"Attempt {attempt} failed: {e}")
                continue
        raise LLMValidationError
