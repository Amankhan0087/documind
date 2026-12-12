"""Tool schemas and implementations the agent can call."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from documind.agent.prompts import QUIZ_PROMPT, SUMMARIZE_PROMPT
from documind.llm.base import LLMClient
from documind.models import SearchResult
from documind.net import ssl_context
from documind.retrieval.engine import RetrievalEngine

logger = logging.getLogger(__name__)

MAX_SUMMARY_CHARS = 12_000
MAX_TOP_K = 10
TAVILY_URL = "https://api.tavily.com/search"


def _schema(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


class ToolRegistry:
    """Holds the tools, runs them, and records which sources they used."""

    def __init__(
        self,
        engine: RetrievalEngine,
        llm: LLMClient,
        *,
        default_top_k: int = 5,
        search_api_key: str = "",
    ) -> None:
        self.engine = engine
        self.llm = llm
        self.default_top_k = default_top_k
        self.search_api_key = search_api_key
        self.sources: list[SearchResult] = []
        self.cache_hits: list[bool] = []

    def reset(self) -> None:
        """Clear per-question bookkeeping."""
        self.sources = []
        self.cache_hits = []

    # ---- schemas --------------------------------------------------------

    def schemas(self) -> list[dict[str, Any]]:
        tools = [
            _schema(
                "search_documents",
                "Search the uploaded documents and return the most relevant passages with "
                "their [doc_name, p.N] citations.",
                {
                    "query": {"type": "string", "description": "What to look for."},
                    "top_k": {"type": "integer", "description": "Passages to return (1-10)."},
                },
                ["query"],
            ),
            _schema(
                "summarize_document",
                "Summarize one whole uploaded document.",
                {"doc_name": {"type": "string", "description": "Exact name of the document."}},
                ["doc_name"],
            ),
            _schema(
                "generate_quiz",
                "Create practice questions about a topic, grounded in the uploaded documents.",
                {
                    "topic": {"type": "string", "description": "Topic to quiz on."},
                    "n": {"type": "integer", "description": "Number of questions (1-10)."},
                },
                ["topic"],
            ),
        ]
        if self.search_api_key:
            tools.append(
                _schema(
                    "web_search",
                    "Search the web for information that is not in the uploaded documents.",
                    {"query": {"type": "string", "description": "Search query."}},
                    ["query"],
                )
            )
        return tools

    # ---- execution ------------------------------------------------------

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Run a tool by name. Errors become text so the model can recover."""
        handlers = {
            "search_documents": self._search_documents,
            "summarize_document": self._summarize_document,
            "generate_quiz": self._generate_quiz,
        }
        if self.search_api_key:
            handlers["web_search"] = self._web_search
        handler = handlers.get(name)
        if handler is None:
            return f"Error: unknown tool '{name}'."
        try:
            return handler(**arguments)
        except TypeError as exc:
            return f"Error: invalid arguments for {name}: {exc}"
        except Exception as exc:
            logger.exception("tool %s failed", name)
            return f"Error: {name} failed: {exc}"

    # ---- tools ----------------------------------------------------------

    def _record(self, results: list[SearchResult]) -> None:
        seen = {r.chunk.id for r in self.sources}
        self.sources.extend(r for r in results if r.chunk.id not in seen)

    @staticmethod
    def _format(results: list[SearchResult]) -> str:
        blocks = [
            f"[{i}] {r.chunk.citation}\n{r.chunk.text}" for i, r in enumerate(results, start=1)
        ]
        return "\n\n".join(blocks)

    @staticmethod
    def _clamp(value: Any, default: int, high: int) -> int:
        try:
            return max(1, min(int(value), high))
        except (TypeError, ValueError):
            return default

    def _search_documents(self, query: str, top_k: int | None = None) -> str:
        if not len(self.engine):
            return "No documents have been uploaded yet."
        k = self._clamp(top_k, self.default_top_k, MAX_TOP_K)
        outcome = self.engine.search(query, k=k)
        self.cache_hits.append(outcome.cache_hit)
        if not outcome.results:
            return "No relevant passages found."
        self._record(outcome.results)
        return self._format(outcome.results)

    def _summarize_document(self, doc_name: str) -> str:
        chunks = self.engine.chunks_for_document(doc_name)
        if not chunks:
            available = ", ".join(self.engine.documents()) or "none"
            return f"Document '{doc_name}' not found. Available documents: {available}."
        parts, size = [], 0
        for chunk in chunks:
            line = f"(p.{chunk.page}) {chunk.text}"
            if size + len(line) > MAX_SUMMARY_CHARS:
                break
            parts.append(line)
            size += len(line)
        document_text = f"Document: {chunks[0].doc_name}\n\n" + "\n".join(parts)
        reply = self.llm.chat(
            [
                {"role": "system", "content": SUMMARIZE_PROMPT},
                {"role": "user", "content": document_text},
            ]
        )
        return reply.content or "The summary came back empty."

    def _generate_quiz(self, topic: str, n: int | None = 5) -> str:
        if not len(self.engine):
            return "No documents have been uploaded yet."
        count = self._clamp(n, 5, 10)
        outcome = self.engine.search(topic, k=self.default_top_k)
        self.cache_hits.append(outcome.cache_hit)
        if not outcome.results:
            return "No relevant passages found to build a quiz from."
        self._record(outcome.results)
        reply = self.llm.chat(
            [
                {"role": "system", "content": QUIZ_PROMPT.format(n=count, topic=topic)},
                {"role": "user", "content": self._format(outcome.results)},
            ]
        )
        return reply.content or "The quiz came back empty."

    def _web_search(self, query: str) -> str:
        response = httpx.post(
            TAVILY_URL,
            json={"api_key": self.search_api_key, "query": query, "max_results": 5},
            timeout=20.0,
            verify=ssl_context(),
        )
        response.raise_for_status()
        items = response.json().get("results", [])
        if not items:
            return "No web results."
        return "\n\n".join(
            f"{item.get('title', '')} ({item.get('url', '')})\n{item.get('content', '')[:500]}"
            for item in items
        )
