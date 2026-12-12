"""Choose an LLM client from settings."""

from __future__ import annotations

from documind.config import Settings
from documind.llm.base import LLMClient, LLMError
from documind.llm.groq_client import DEFAULT_MODEL as GROQ_DEFAULT_MODEL
from documind.llm.groq_client import GroqClient
from documind.llm.mistral_client import DEFAULT_MODEL as MISTRAL_DEFAULT_MODEL
from documind.llm.mistral_client import MistralClient

PROVIDERS = ("mistral", "groq")


def get_llm_client(settings: Settings) -> LLMClient:
    """Build the client for ``settings.llm_provider`` (``mistral`` or ``groq``)."""
    provider = settings.llm_provider
    if provider == "mistral":
        if not settings.mistral_api_key:
            raise LLMError("MISTRAL_API_KEY is not set. Add it to your .env file.")
        return MistralClient(
            settings.mistral_api_key,
            settings.llm_model or MISTRAL_DEFAULT_MODEL,
            settings.mistral_base_url,
        )
    if provider == "groq":
        if not settings.groq_api_key:
            raise LLMError("GROQ_API_KEY is not set. Add it to your .env file.")
        return GroqClient(
            settings.groq_api_key,
            settings.llm_model or GROQ_DEFAULT_MODEL,
            settings.groq_base_url,
        )
    raise LLMError(f"Unknown LLM_PROVIDER {provider!r}; choose one of {', '.join(PROVIDERS)}.")
