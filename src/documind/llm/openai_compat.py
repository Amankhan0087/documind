"""Client for chat-completions style APIs (Mistral and xAI Grok both speak this)."""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Callable
from typing import Any

import httpx

from documind.llm.base import LLMClient, LLMError, LLMResponse, ToolCall
from documind.net import ssl_context

logger = logging.getLogger(__name__)

_RETRY_STATUS = {429, 500, 502, 503, 504}


class OpenAICompatibleClient(LLMClient):
    """HTTP client with retries and exponential backoff."""

    provider = "openai-compatible"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        *,
        timeout: float = 60.0,
        max_retries: int = 4,
        temperature: float = 0.2,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise LLMError(f"No API key configured for {self.provider}.")
        if not model:
            raise LLMError(f"No model configured for {self.provider}; set LLM_MODEL.")
        self.model = model
        self.max_retries = max_retries
        self.temperature = temperature
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
            verify=ssl_context(),
        )

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        return self._parse(self._post(payload))

    # ---- internals ------------------------------------------------------

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_error = "unknown error"
        for attempt in range(self.max_retries + 1):
            try:
                response = self._http.post("/chat/completions", json=payload)
            except httpx.TransportError as exc:
                last_error = f"network error: {exc}"
            else:
                if response.status_code == 200:
                    return response.json()
                last_error = f"HTTP {response.status_code}: {_error_text(response)}"
                if response.status_code not in _RETRY_STATUS:
                    raise LLMError(f"{self.provider} request failed ({last_error})")
            if attempt < self.max_retries:
                delay = min(2**attempt, 30) + random.uniform(0, 0.25)
                logger.warning(
                    "%s call failed (%s); retrying in %.1fs", self.provider, last_error, delay
                )
                self._sleep(delay)
        raise LLMError(f"{self.provider} request failed after retries ({last_error})")

    @staticmethod
    def _parse(body: dict[str, Any]) -> LLMResponse:
        try:
            message = body["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("Unexpected response format from the LLM provider.") from exc

        content = message.get("content") or ""
        if isinstance(content, list):  # some providers return content chunks
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))

        tool_calls: list[ToolCall] = []
        for raw in message.get("tool_calls") or []:
            fn = raw.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    args = {}
            tool_calls.append(ToolCall(raw.get("id", ""), fn.get("name", ""), args or {}))

        assistant: dict[str, Any] = {"role": "assistant", "content": content}
        if message.get("tool_calls"):
            assistant["tool_calls"] = message["tool_calls"]
        return LLMResponse(content=content, tool_calls=tool_calls, message=assistant)


def _error_text(response: httpx.Response) -> str:
    try:
        data = response.json()
        err = data.get("error", data)
        return str(err.get("message", err)) if isinstance(err, dict) else str(err)
    except ValueError:
        return response.text[:200]
