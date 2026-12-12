"""Smoke test for the Streamlit app using Streamlit's headless AppTest runner."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch):
    monkeypatch.setenv("EMBEDDING_BACKEND", "hashing")
    monkeypatch.setenv("LLM_PROVIDER", "mistral")
    monkeypatch.setenv("MISTRAL_API_KEY", "")
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)


def test_app_renders_without_errors():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Chat with your documents" in h.value for h in at.header)


def test_missing_api_key_shows_clear_error_instead_of_crashing():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("What is a heap?").run()
    assert not at.exception
    assert any("MISTRAL_API_KEY" in e.value for e in at.error)
