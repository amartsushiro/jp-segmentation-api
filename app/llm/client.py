"""Client factory and credentials health checks."""

import time
from typing import Any

import google.auth
from google.auth.exceptions import DefaultCredentialsError, RefreshError
from google.auth.transport.requests import Request
from langchain_google_genai import ChatGoogleGenerativeAI
from loguru import logger

from app.core.config import settings
from app.llm.adapter import LocalCausalModelAdapter
from app.llm.constants import DEFAULT_MAX_TOKENS, LLMTemperature
from app.llm.inference_engine import ModelWrapper, get_model_wrapper


class LLMClient:
    """Manage LLM client initialization and provider selection.

    Attributes:
        local_model_instance: Instance of ``ModelWrapper`` managing the
            local causal language model and its tokenizer.
    """

    local_model_instance: ModelWrapper

    def __init__(self) -> None:
        self.local_model_instance = get_model_wrapper(
            model_path=settings.model_path,
            n_gpu_layers=settings.n_gpu_layers,
            n_ctx=settings.n_ctx,
        )

    def get_llm(
        self,
        temperature: LLMTemperature = LLMTemperature.GREEDY,
    ) -> LocalCausalModelAdapter | ChatGoogleGenerativeAI:
        """Return a cached LangChain chat model for the provider.

        Args:
            temperature: Sampling temperature for generation.
                Higher values produce more varied outputs, while lower
                values produce more deterministic ones.

        Returns:
            Configured `ChatGoogleGenerativeAI`
            or `LocalCausalModelAdapter` instance.
        """
        if settings.llm_provider == "gcp":
            return ChatGoogleGenerativeAI(
                **settings.gcp_config,
                max_tokens=DEFAULT_MAX_TOKENS,
                temperature=temperature,
            )
        return LocalCausalModelAdapter(
            wrapper=self.local_model_instance,
            max_new_tokens=DEFAULT_MAX_TOKENS,
            temperature=temperature,
        )


def check_gcp_status() -> dict[str, Any]:
    """Verify Google Cloud credentials and token refresh connectivity.

    Returns:
        Diagnostic status dictionary including readiness state, model and
        project metadata, round-trip latency in milliseconds, and any error
        details.
    """
    start_time = time.time()
    project_id = settings.gcp_project
    model_name = settings.gcp_model

    try:
        credentials, detected_project = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        credentials.refresh(Request())  # type: ignore[no-untyped-call]

        latency_ms = round((time.time() - start_time) * 1000, 2)
        logger.info(f"GCP Auth & Network check successful in {latency_ms}ms")

        return {
            "status": "ready",
            "model": model_name,
            "project": project_id or detected_project,
            "location": settings.location_llm,
            "auth_type": "Google Auth / ADC",
            "latency_ms": latency_ms,
            "error": None,
        }
    except (DefaultCredentialsError, RefreshError) as e:
        latency_ms = round((time.time() - start_time) * 1000, 2)
        logger.error(f"GCP Auth & Network check failed: {e}")
        return {
            "status": "error",
            "model": model_name,
            "project": project_id,
            "location": settings.location_llm,
            "auth_type": "Google Auth / ADC",
            "latency_ms": latency_ms,
            "error": str(e),
        }
