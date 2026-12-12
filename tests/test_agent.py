from documind.agent.agent import Agent
from documind.agent.tools import ToolRegistry
from documind.ingestion.embedder import HashingEmbedder
from documind.ingestion.pipeline import ingest_bytes
from documind.llm.base import LLMClient, LLMResponse, ToolCall
from documind.retrieval.engine import RetrievalEngine

DOC = (
    b"A min-heap keeps the smallest element at the root and supports priority queues.\n"
    b"[[page]]\n"
    b"A trie stores strings character by character for fast prefix search."
)


class ScriptedLLM(LLMClient):
    """Returns pre-scripted replies and records every call (no network)."""

    def __init__(self, replies: list[LLMResponse]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[list[dict], list[dict] | None]] = []

    def chat(self, messages, tools=None):
        self.calls.append((list(messages), tools))
        return self.replies.pop(0)


def tool_reply(name: str, **arguments) -> LLMResponse:
    call = ToolCall("call_1", name, arguments)
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": name, "arguments": "{}"}}
        ],
    }
    return LLMResponse("", [call], message)


def text_reply(text: str) -> LLMResponse:
    return LLMResponse(text, [], {"role": "assistant", "content": text})


def make_agent(replies, max_steps=5, search_api_key=""):
    engine = RetrievalEngine(HashingEmbedder())
    ingest_bytes(engine, "notes.txt", DOC, 50, 5)
    llm = ScriptedLLM(replies)
    tools = ToolRegistry(engine, llm, search_api_key=search_api_key)
    return Agent(llm, tools, max_steps=max_steps), llm, tools


def test_search_then_answer_with_sources():
    agent, llm, _ = make_agent(
        [
            tool_reply("search_documents", query="prefix search trie"),
            text_reply("A trie supports prefix search [notes.txt, p.2]."),
        ]
    )
    result = agent.run("What is a trie good for?")
    assert "[notes.txt, p.2]" in result.answer
    assert [s.tool for s in result.steps] == ["search_documents"]
    assert result.sources and result.sources[0].chunk.page == 2
    assert result.cache_hit is False
    # the tool result was fed back to the model as a tool message
    last_messages = llm.calls[-1][0]
    assert last_messages[-1]["role"] == "tool"
    assert "notes.txt" in last_messages[-1]["content"]


def test_second_identical_question_reports_cache_hit():
    script = [
        tool_reply("search_documents", query="heap"),
        text_reply("one"),
        tool_reply("search_documents", query="heap"),
        text_reply("two"),
    ]
    agent, _, _ = make_agent(script)
    assert agent.run("q").cache_hit is False
    assert agent.run("q").cache_hit is True


def test_direct_answer_without_tools():
    agent, _, _ = make_agent([text_reply("Hello!")])
    result = agent.run("hi")
    assert result.answer == "Hello!"
    assert result.steps == [] and result.cache_hit is None


def test_unknown_tool_is_reported_not_raised():
    agent, llm, _ = make_agent([tool_reply("delete_everything"), text_reply("Sorry.")])
    result = agent.run("x")
    assert "unknown tool" in result.steps[0].result_preview
    assert result.answer == "Sorry."


def test_step_limit_forces_final_answer():
    replies = [tool_reply("search_documents", query="heap")] * 2 + [text_reply("Final.")]
    agent, llm, _ = make_agent(replies, max_steps=2)
    result = agent.run("loop forever")
    assert result.answer == "Final."
    assert len(result.steps) == 2
    assert llm.calls[-1][1] is None  # final call offers no tools


def test_missing_arguments_do_not_crash():
    agent, _, _ = make_agent([tool_reply("search_documents"), text_reply("ok")])
    result = agent.run("x")
    assert result.steps[0].result_preview.startswith("Error: invalid arguments")


def test_web_search_only_offered_with_key():
    _, _, no_key = make_agent([text_reply("x")])
    _, _, with_key = make_agent([text_reply("x")], search_api_key="k")
    assert "web_search" not in [t["function"]["name"] for t in no_key.schemas()]
    assert "web_search" in [t["function"]["name"] for t in with_key.schemas()]
    assert no_key.execute("web_search", {"query": "q"}).startswith("Error: unknown tool")


def test_summarize_and_quiz_use_the_llm():
    replies = [text_reply("- point one"), text_reply("Q1 ... [notes.txt, p.1]")]
    _, _, tools = make_agent(replies)
    assert tools.execute("summarize_document", {"doc_name": "NOTES.txt"}) == "- point one"
    assert "Q1" in tools.execute("generate_quiz", {"topic": "heap", "n": 1})
    assert "not found" in tools.execute("summarize_document", {"doc_name": "nope.pdf"})
