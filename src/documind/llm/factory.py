"""Choose an LLM client from settings."""

from __future__ import annotations

from documind.config import Settings
from documind.llm.base import LLMClient, LLMError
from documind.llm.grok_client import GrokClient
from documind.llm.mistral_client import DEFAULT_MODEL as MISTRAL_DEFAULT_MODEL
from documind.llm.mistral_client import MistralClient

PROVIDERS = ("mistral", "grok")


def get_llm_client(settings: Settings) -> LLMClient:
    """Build the client for ``settings.llm_provider`` (``mistral`` or ``grok``)."""
    provider = settings.llm_provider
    if provider == "mistral":
        if not settings.mistral_api_key:
            raise LLMError("MISTRAL_API_KEY is not set. Add it to your .env file.")
        return MistralClient(
            settings.mistral_api_key,
            settings.llm_model or MISTRAL_DEFAULT_MODEL,
            settings.mistral_base_url,
        )
    if provider == "grok":
        if not settings.xai_api_key:
            raise LLMError("XAI_API_KEY is not set. Add it to your .env file.")
        if not settings.llm_model:
            raise LLMError("Set LLM_MODEL to a Grok model name to use the Grok provider.")
        return GrokClient(settings.xai_api_key, settings.llm_model, settings.xai_base_url)
    raise LLMError(f"Unknown LLM_PROVIDER {provider!r}; choose one of {', '.join(PROVIDERS)}.")
