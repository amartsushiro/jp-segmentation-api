"""Request schemas for the text generation endpoints."""

from dataclasses import dataclass

from app.llm.constants import DEFAULT_MAX_TOKENS


@dataclass(slots=True)
class BodyResponse:
    """Request body for generating a response from the model.

    Attributes:
        prompt: The input text the model should continue or respond to.
        max_new_tokens: The maximum number of tokens to generate in the
            response. Defaults to 100.
    """

    prompt: str
    max_new_tokens: int = DEFAULT_MAX_TOKENS
