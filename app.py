"""DocuMind Streamlit app. Run with: streamlit run app.py"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from documind.agent import Agent, ToolRegistry  # noqa: E402
from documind.config import load_settings  # noqa: E402
from documind.ingestion.embedder import BackgroundEmbedder, get_embedder  # noqa: E402
from documind.ingestion.loader import DocumentLoadError  # noqa: E402
from documind.ingestion.pipeline import ingest_bytes  # noqa: E402
from documind.llm import LLMError, get_llm_client  # noqa: E402
from documind.llm.factory import PROVIDERS  # noqa: E402
from documind.retrieval.engine import RetrievalEngine  # noqa: E402

st.set_page_config(page_title="DocuMind", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner=False)
def _embedder(model: str, backend: str) -> BackgroundEmbedder:
    """Start loading once per server; the page renders without waiting."""
    return BackgroundEmbedder(lambda: get_embedder(model, backend))


def _engine(settings) -> RetrievalEngine:
    if "engine" not in st.session_state:
        embedder = _embedder(settings.embedding_model, settings.embedding_backend)
        st.session_state.engine = RetrievalEngine(embedder, settings.cache_capacity)
    return st.session_state.engine


def _render_details(message: dict) -> None:
    steps, sources = message.get("steps", []), message.get("sources", [])
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for src in sources:
                st.markdown(f"**{src.chunk.citation}**")
                st.caption(src.chunk.text)
    if steps:
        with st.expander("Agent steps"):
            for step in steps:
                st.markdown(f"`{step.tool}` {step.arguments}")
                st.caption(step.result_preview)
    if "latency_ms" in message:
        cache = {True: "cache hit", False: "cache miss", None: "no search"}[message["cache_hit"]]
        st.caption(f"{message['latency_ms'] / 1000:.2f}s · {cache}")


def main() -> None:
    settings = load_settings()
    engine = _engine(settings)
    st.session_state.setdefault("messages", [])

    with st.sidebar:
        st.title("📄 DocuMind")
        st.caption("Ask questions about your documents.")
        uploads = st.file_uploader(
            "Upload PDF or TXT files", type=["pdf", "txt", "md"], accept_multiple_files=True
        )
        for upload in uploads or []:
            try:
                label = f"Indexing {upload.name}..."
                if not engine.embedder.ready:
                    label = "Search model is still loading (up to a minute), then indexing..."
                with st.spinner(label):
                    result = ingest_bytes(
                        engine,
                        upload.name,
                        upload.getvalue(),
                        settings.chunk_size,
                        settings.chunk_overlap,
                    )
                if result.status == "added":
                    st.toast(f"Indexed {upload.name} ({result.chunks} chunks)")
            except (DocumentLoadError, RuntimeError) as exc:
                st.error(str(exc))

        docs = engine.documents()
        st.subheader("Indexed documents")
        if docs:
            for name, count in docs.items():
                st.write(f"• {name} ({count} chunks)")
        else:
            st.caption("Nothing indexed yet.")

        provider = st.selectbox(
            "LLM provider", PROVIDERS, index=PROVIDERS.index(settings.llm_provider)
            if settings.llm_provider in PROVIDERS else 0,
        )
        top_k = st.slider("Passages per search (top_k)", 1, 10, settings.top_k)
        if st.button("Clear index and chat", use_container_width=True):
            engine.clear()
            st.session_state.messages = []
            st.rerun()
        st.caption(f"Search model: {engine.embedder.name}")

    st.header("Chat with your documents")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_details(message)

    question = st.chat_input("Ask something about your documents")
    if not question:
        return
    with st.chat_message("user"):
        st.markdown(question)

    history = [
        {"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-6:]
    ]
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        try:
            llm = get_llm_client(replace(settings, llm_provider=provider))
            tools = ToolRegistry(
                engine, llm, default_top_k=top_k, search_api_key=settings.search_api_key
            )
            agent = Agent(llm, tools, max_steps=settings.max_agent_steps)
            with st.spinner("Thinking..."):
                result = agent.run(question, history)
        except LLMError as exc:
            st.error(f"LLM error: {exc}")
            st.session_state.messages.pop()
            return
        message = {
            "role": "assistant",
            "content": result.answer,
            "steps": result.steps,
            "sources": result.sources,
            "cache_hit": result.cache_hit,
            "latency_ms": result.latency_ms,
        }
        st.markdown(result.answer)
        _render_details(message)
    st.session_state.messages.append(message)


main()
