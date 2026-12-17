"""Internal HTTP endpoints for single and batch segmentation pipeline."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.exceptions import LLMValidationError
from app.core.security import verify_internal_key
from app.schemas.parser import (
    BatchSentenceRequest,
    BatchSentencesResponse,
    JapaneseSentenceAnalysis,
    SentenceRequest,
)
from app.services.parser_service import JapaneseParserService

router = APIRouter(dependencies=[Depends(verify_internal_key)])

parser_service = JapaneseParserService()


@router.post(
    "/infer",
    response_model=JapaneseSentenceAnalysis,
    summary="Internal single Japanese sentence segmentation",
)
def infer(payload: SentenceRequest) -> JapaneseSentenceAnalysis:
    """Execute internal single sentence parsing and segmentation."""
    cleaned_sentence = payload.sentence.strip()
    if not cleaned_sentence:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Sentence must not be empty.",
        )

    try:
        return parser_service.analyze_with_retry(
            cleaned_sentence=cleaned_sentence,
        )
    except LLMValidationError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="LLM validation error during segmentation.",
        )


@router.post(
    "/infer-batch",
    response_model=BatchSentencesResponse,
    summary="Internal batch Japanese sentence segmentation",
)
def infer_batch(
    payload: BatchSentenceRequest,
) -> BatchSentencesResponse:
    """Execute internal batch sentence parsing and segmentation."""
    response_items: list[JapaneseSentenceAnalysis] = []

    for sentence in payload.sentences:
        cleaned_sentence = sentence.strip()
        if not cleaned_sentence:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Sentence must not be empty.",
            )
        try:
            item = parser_service.analyze_with_retry(
                cleaned_sentence=cleaned_sentence,
            )
            response_items.append(item)
        except LLMValidationError:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="LLM validation error during batch segmentation.",
            )

    return BatchSentencesResponse(results=response_items)
