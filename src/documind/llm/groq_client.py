"""Groq chat client, via Groq's OpenAI-compatible endpoint."""

from __future__ import annotations

from documind.llm.openai_compat import OpenAICompatibleClient

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"


class GroqClient(OpenAICompatibleClient):
    provider = "Groq"
