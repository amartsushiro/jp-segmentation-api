"""Custom exception definitions for the applications."""


class LLMValidationError(Exception):
    """Raised when an LLM response fails validation after retries."""

    def __init__(self) -> None:
        """Initialize the error with the number of attempts made."""
        super().__init__(
            "LLM output failed validation after retries",
        )
