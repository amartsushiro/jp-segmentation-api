"""HTTP endpoints for system metadata and model state diagnostics."""

from fastapi import APIRouter

from app.core.config import settings
from app.schemas.parser import LRUCacheStats, ModelInfoResponse
from app.services.parser_service import JapaneseParserService

router = APIRouter()
parser_service = JapaneseParserService()


@router.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Retrieve current inference engine and model wrapper metadata",
)
def get_model_info() -> ModelInfoResponse:
    """Expose model information.

    Current model path, GPU layers, context size, provider,
    and cache stats.

    Returns:
        ModelInfoResponse containing model configuration, backend details,
        and LRU cache statistics.
    """
    wrapper = parser_service.llm.local_model_instance
    cache_stats = parser_service.get_cache_stats()

    backend_desc = (
        "llama.cpp (Metal + GBNF Grammar)"
        if settings.llm_provider == "local"
        else "Google GenAI (Agent Platform)"
    )

    return ModelInfoResponse(
        llm_provider=settings.llm_provider,
        model_path=wrapper.model_path,
        n_gpu_layers=wrapper.n_gpu_layers,
        n_ctx=wrapper.n_ctx,
        backend_details=backend_desc,
        cache_stats=LRUCacheStats(
            currsize=cache_stats["currsize"],
            maxsize=cache_stats["maxsize"],
        ),
    )
