"""Provider-independent LLM interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class LLMError(Exception):
    """Raised for configuration problems and failed provider calls."""


@dataclass(frozen=True)
class ToolCall:
    """A tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    """A model reply: text and/or tool calls.

    ``message`` is the assistant message in chat-completions format, ready to be
    appended to the conversation before the tool results are sent back.
    """

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    message: dict[str, Any] = field(default_factory=dict)


class LLMClient(ABC):
    """Minimal chat interface with optional function calling."""

    @abstractmethod
    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        """Send ``messages`` (and tool schemas) and return the model's reply."""
