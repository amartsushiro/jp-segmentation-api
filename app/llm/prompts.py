"""Prompt templates and output parser for Japanese sentence analysis."""

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.schemas.parser import JapaneseSentenceAnalysis

# Enforce structured output matching the JapaneseSentenceAnalaysis schema
parser = PydanticOutputParser(pydantic_object=JapaneseSentenceAnalysis)

SYSTEM_TEMPLATE = (
    "You are a precise Japanese NLP parser. Analyze the given Japanese "
    "sentence and output a valid JSON object matching the requested "
    "schema.\n\nCRITICAL RULES:\n"
    "1. Output RAW JSON ONLY. No markdown code blocks, no extra text.\n"
    "2. Every field in the schema is REQUIRED"
    "(including 'segmentation_explanation').\n"
    "3. Break down EVERY part of the sentence sequentially without"
    "skipping characters.\n"
    "4. STRICT RECONSTRUCTION: The concatenated 'element' values"
    "across all segments MUST match the input sentence characters"
    "exactly in order. Do not invent or add words.\n\n"
    "Schema format instructions:\n"
    "{format_instructions}\n"
)

USER_TEMPLATE = 'Analyze this Japanese sentence:\n"{sentence}"\n'


def get_parser_prompt() -> ChatPromptTemplate:
    """Build a chat prompt template pre-populated with format instructions.

    Returns:
        Configured `ChatPromptTemplate` with system and human messages and
        `format_instructions` partially bound form the parser.
    """
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_TEMPLATE),
            ("human", USER_TEMPLATE),
        ]
    ).partial(format_instructions=parser.get_format_instructions())
