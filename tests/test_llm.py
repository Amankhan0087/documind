import json
import os
from pathlib import Path

import httpx
import pytest

from documind.config import Settings
from documind.llm.base import LLMError
from documind.llm.factory import get_llm_client
from documind.llm.groq_client import GroqClient
from documind.llm.mistral_client import MistralClient
from documind.net import repair_ssl_env


def client_with(handler, **kwargs):
    return MistralClient(
        "key",
        "model-x",
        "https://example.test/v1",
        transport=httpx.MockTransport(handler),
        sleep=lambda _s: None,
        **kwargs,
    )


def ok(message):
    return httpx.Response(200, json={"choices": [{"message": message}]})


def test_plain_text_reply_and_request_shape():
    seen = {}

    def handler(request: httpx.Request):
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        seen["path"] = request.url.path
        return ok({"role": "assistant", "content": "hi"})

    reply = client_with(handler).chat([{"role": "user", "content": "yo"}])
    assert reply.content == "hi" and reply.tool_calls == []
    assert seen["auth"] == "Bearer key"
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["model"] == "model-x"
    assert "tools" not in seen["body"]


def test_tool_calls_are_parsed():
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "abc",
                "type": "function",
                "function": {"name": "search_documents", "arguments": '{"query": "heap"}'},
            }
        ],
    }
    reply = client_with(lambda r: ok(message)).chat([], tools=[{"type": "function"}])
    assert reply.tool_calls[0].name == "search_documents"
    assert reply.tool_calls[0].arguments == {"query": "heap"}
    assert reply.message["tool_calls"] == message["tool_calls"]


def test_bad_tool_arguments_become_empty_dict():
    message = {
        "content": "",
        "tool_calls": [{"id": "1", "function": {"name": "t", "arguments": "{not json"}}],
    }
    reply = client_with(lambda r: ok(message)).chat([])
    assert reply.tool_calls[0].arguments == {}


def test_retries_on_rate_limit_then_succeeds():
    attempts = {"n": 0}

    def handler(request):
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        return ok({"content": "done"})

    assert client_with(handler).chat([]).content == "done"
    assert attempts["n"] == 3


def test_gives_up_after_retries():
    attempts = {"n": 0}

    def handler(request):
        attempts["n"] += 1
        return httpx.Response(503, text="down")

    with pytest.raises(LLMError, match="after retries"):
        client_with(handler, max_retries=2).chat([])
    assert attempts["n"] == 3


def test_client_error_is_not_retried():
    attempts = {"n": 0}

    def handler(request):
        attempts["n"] += 1
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    with pytest.raises(LLMError, match="bad key"):
        client_with(handler).chat([])
    assert attempts["n"] == 1


def test_malformed_response():
    with pytest.raises(LLMError, match="Unexpected response"):
        client_with(lambda r: httpx.Response(200, json={"nope": 1})).chat([])


def test_factory_selects_provider_and_validates():
    mistral = get_llm_client(Settings(llm_provider="mistral", mistral_api_key="k"))
    assert isinstance(mistral, MistralClient)
    groq = get_llm_client(Settings(llm_provider="groq", groq_api_key="k"))
    assert isinstance(groq, GroqClient)
    assert groq.model == "openai/gpt-oss-20b"
    with pytest.raises(LLMError, match="MISTRAL_API_KEY"):
        get_llm_client(Settings(llm_provider="mistral"))
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        get_llm_client(Settings(llm_provider="groq"))
    with pytest.raises(LLMError, match="Unknown"):
        get_llm_client(Settings(llm_provider="other"))


def test_stale_ssl_cert_file_is_repaired(monkeypatch, tmp_path):
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.pem"))
    repair_ssl_env()
    assert Path(os.environ["SSL_CERT_FILE"]).is_file()
