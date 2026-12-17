"""Application configuration management using Pydantic Settings.

This module loads environment variables and provides a cached settings
instance for the Japanese Segmentation API application.
"""

from functools import lru_cache
from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration settings loaded from environment variables.

    Attributes:
        app_title (str): The title of the API application.
        api_port (int): The port on which the API runs.
        gcp_project (str): Google Cloud Platform Project ID.
        gcp_model (str): Agent Platform LLM Model.
        location_llm (str): GCP region/location for the LLM service.
        model_id (str): Complete ID for local LLM service.
        device (str): Device used by LLM.
        llm_provider (str): LLM service.
        default_max_tokens (int): Max tokens per LLM context.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_title: str = "Structured-NLP-LLM"
    api_port: int = 8000
    internal_api_key: str = "internal_api_key"
    internal_base_url: str = "http://127.0.0.1:8000"
    database_url: str = "grammar-jobs"
    gcp_project: str = "GCP_PROJECT"
    gcp_model: str = "GCP_MODEL"
    location_llm: str = "LOCATION_LLM"
    model_id: str = "MODEL_ID"
    device: str = "DEVICE"
    llm_provider: str = "LLM_PROVIDER"
    adapter_path: str | None = "models/qwen-1.5b-japanese-parser-v15"
    model_path: str = "models/qwen-1.5b-japanese-parser.gguf"
    n_gpu_layers: int = -1
    n_ctx: int = 2048

    @property
    def gcp_config(self) -> dict[str, Any]:
        """Retrieve a dictionary with base configuration for GCP LLM."""
        return {
            "model": self.gcp_model,
            "vertexai": True,
            "location": self.location_llm,
            "project": self.gcp_project,
            "temperature": 0,
        }


@lru_cache
def get_settings() -> Settings:
    """Retrieve and cache the application settings.

    Uses lru_cache to ensure the configuration is loaded from
    the .env file only once, improving performance across requests.

    Returns:
        Settings: The application configuration instance.
    """
    return Settings()


settings = get_settings()
