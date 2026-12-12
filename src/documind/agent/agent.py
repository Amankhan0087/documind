"""The agent loop: model -> tool calls -> tool results -> ... -> final answer."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from documind.agent.prompts import SYSTEM_PROMPT
from documind.agent.tools import ToolRegistry
from documind.llm.base import LLMClient
from documind.models import SearchResult

logger = logging.getLogger(__name__)

_PREVIEW_CHARS = 300


@dataclass(frozen=True)
class AgentStep:
    """One tool call made while answering."""

    tool: str
    arguments: dict[str, Any]
    result_preview: str


@dataclass
class AgentResult:
    """The final answer plus everything the UI wants to show about how it was produced."""

    answer: str
    steps: list[AgentStep] = field(default_factory=list)
    sources: list[SearchResult] = field(default_factory=list)
    cache_hit: bool | None = None  # None when no document search happened
    latency_ms: float = 0.0


class Agent:
    """Runs the tool-calling loop with a hard cap on the number of steps."""

    def __init__(self, llm: LLMClient, tools: ToolRegistry, max_steps: int = 5) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps

    def run(self, question: str, history: list[dict[str, str]] | None = None) -> AgentResult:
        """Answer ``question``. ``history`` holds earlier ``user``/``assistant`` text turns."""
        start = time.perf_counter()
        self.tools.reset()
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history or [])
        messages.append({"role": "user", "content": question})
        schemas = self.tools.schemas()
        steps: list[AgentStep] = []
        answer = ""

        for _ in range(self.max_steps):
            reply = self.llm.chat(messages, schemas)
            if not reply.tool_calls:
                answer = reply.content
                break
            messages.append(reply.message)
            for call in reply.tool_calls:
                result = self.tools.execute(call.name, call.arguments)
                steps.append(AgentStep(call.name, call.arguments, result[:_PREVIEW_CHARS]))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": result,
                    }
                )
        else:
            # Step limit reached: ask for a final answer without offering tools.
            logger.warning("agent hit the %d-step limit", self.max_steps)
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Stop using tools. Give your best final answer from what you have found."
                    ),
                }
            )
            answer = self.llm.chat(messages).content

        hits = self.tools.cache_hits
        return AgentResult(
            answer=answer.strip() or "I could not produce an answer.",
            steps=steps,
            sources=list(self.tools.sources),
            cache_hit=all(hits) if hits else None,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
