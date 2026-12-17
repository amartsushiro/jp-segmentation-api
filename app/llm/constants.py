"""LLM generation constants for configuration."""

from enum import Enum

DEFAULT_MAX_TOKENS = 800
THRESHOLD_RATIO = 0.85


class LLMTemperature(float, Enum):
    """Predefinied temperature settings for LLM generation."""

    GREEDY = 0.0
    BALANCED = 0.5
    CREATIVE = 0.8
