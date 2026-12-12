"""Grok (xAI) chat client, via xAI's OpenAI-compatible endpoint."""

from __future__ import annotations

from documind.llm.openai_compat import OpenAICompatibleClient

DEFAULT_BASE_URL = "https://api.x.ai/v1"


class GrokClient(OpenAICompatibleClient):
    provider = "Grok"
