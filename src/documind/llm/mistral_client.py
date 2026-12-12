"""Mistral chat client (default provider)."""

from __future__ import annotations

from documind.llm.openai_compat import OpenAICompatibleClient

DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL = "mistral-small-latest"


class MistralClient(OpenAICompatibleClient):
    provider = "Mistral"
