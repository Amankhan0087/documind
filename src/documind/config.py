"""Application settings, read from environment variables (and a local ``.env``)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from documind.net import repair_ssl_env


def _int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """All runtime configuration for DocuMind."""

    llm_provider: str = "mistral"
    llm_model: str = ""
    mistral_api_key: str = ""
    mistral_base_url: str = "https://api.mistral.ai/v1"
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_backend: str = "auto"  # auto | sentence-transformers | hashing
    chunk_size: int = 180
    chunk_overlap: int = 30
    top_k: int = 5
    cache_capacity: int = 128
    search_api_key: str = ""
    max_agent_steps: int = 5


def load_settings() -> Settings:
    """Build :class:`Settings` from the environment, loading ``.env`` if present."""
    load_dotenv()
    repair_ssl_env()
    defaults = Settings()
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", defaults.llm_provider).strip().lower(),
        llm_model=os.getenv("LLM_MODEL", defaults.llm_model).strip(),
        mistral_api_key=os.getenv("MISTRAL_API_KEY", "").strip(),
        mistral_base_url=os.getenv("MISTRAL_BASE_URL", defaults.mistral_base_url).strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_base_url=os.getenv("GROQ_BASE_URL", defaults.groq_base_url).strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", defaults.embedding_model).strip(),
        embedding_backend=os.getenv(
            "EMBEDDING_BACKEND", defaults.embedding_backend
        ).strip().lower(),
        chunk_size=_int("CHUNK_SIZE", defaults.chunk_size),
        chunk_overlap=_int("CHUNK_OVERLAP", defaults.chunk_overlap),
        top_k=_int("TOP_K", defaults.top_k),
        cache_capacity=_int("CACHE_CAPACITY", defaults.cache_capacity),
        search_api_key=os.getenv("SEARCH_API_KEY", "").strip(),
        max_agent_steps=_int("MAX_AGENT_STEPS", defaults.max_agent_steps),
    )
