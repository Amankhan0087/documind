# DocuMind — Agentic RAG Assistant with a Custom Retrieval Engine

Upload PDFs or text files, ask questions in plain language, and get answers grounded in your documents with **source citations** (`[doc_name, p.N]`).

An LLM agent decides which tool to use (search, summarize, quiz, optional web search). Retrieval runs on a **search engine written from scratch** with an inverted index, BM25, vector search, min-heap top-k, and an LRU cache, and is benchmarked against FAISS.

![DocuMind answering a question with a cited source](docs/screenshot.png)

## The problem

Teams lose time searching long documents (policies, manuals, reports) and cannot easily check where an answer came from. General chatbots answer from memory and may make things up.

## The solution

DocuMind answers only from the documents you give it, shows the exact page behind each claim, and says so when the answer is not there.

| Capability | What you get |
|---|---|
| Grounded answers | Retrieval-augmented generation with page-level citations |
| Agent workflow | Search, summarize and quiz tools, with a step limit and visible steps |
| Own search engine | Hybrid keyword and semantic retrieval with query caching, verified against FAISS |
| Provider choice | Mistral or Groq, switched by configuration |

## Architecture

```mermaid
flowchart TD
    UI[Streamlit UI] -->|question| A[Agent loop<br/>LLM picks a tool]
    A --> T1[search_documents]
    A --> T2[summarize_document]
    A --> T3[generate_quiz]
    A --> T4[web_search - optional]
    T1 --> E
    T3 --> E
    subgraph E[Custom retrieval engine]
        C[LRU cache] --> H[Hybrid fusion - RRF]
        H --> B[BM25 over inverted index]
        H --> V[Cosine vector search]
        B --> K[Min-heap top-k]
        V --> K
    end
    I[Ingestion<br/>parse - chunk - embed] --> E
    A -->|chat + tools| L[LLM: Mistral or Groq]
```

## Features

- **Hybrid retrieval**: BM25 keyword search + embedding similarity, merged with Reciprocal Rank Fusion.
- **Hand-written data structures**: no `functools.lru_cache`, no `heapq`, no FAISS in the search path.
- **Cited answers**: every claim points to `[document, page]`; if the documents don't contain the answer the agent says so.
- **Swappable LLM**: Mistral by default, Groq as the second option. Switch with one environment variable.
- **Safe by design**: tool errors are returned to the model instead of crashing; a hard step limit stops runaway loops; uploaded text is treated as data, not instructions.
- **Duplicate-safe uploads**: files are hashed, so re-uploading the same document does nothing.
- **Transparent UI**: expandable *Sources* and *Agent steps* panels, latency, and cache-hit indicator.

## Quick start

Requires Python 3.11+ and an API key for [Mistral](https://console.mistral.ai) (default) or Groq.

**Windows (PowerShell)**

```powershell
git clone https://github.com/Amankhan0087/documind.git
cd documind
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

Copy-Item .env.example .env     # then open .env and set MISTRAL_API_KEY
streamlit run app.py
```

**macOS / Linux**

```bash
git clone https://github.com/Amankhan0087/documind.git
cd documind
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env            # then open .env and set MISTRAL_API_KEY
streamlit run app.py
```

Open http://localhost:8501, upload the files in `data/sample_docs/` (or your own PDFs), and start asking questions.

The first run downloads the embedding model (about 90 MB). To skip it and run fully offline with a simpler embedder, set `EMBEDDING_BACKEND=hashing` in `.env`.

### Try these questions

With the three sample documents uploaded:

- *How is an LRU cache built to get O(1) operations?*
- *How do you find the k largest items in a stream efficiently?*
- *What does reciprocal rank fusion do?*
- *Summarize ai_retrieval_notes.txt* (uses the summarize tool)
- *Give me 3 practice questions on graph algorithms* (uses the quiz tool)
- *Who won the 2022 World Cup?* (not in the documents: the agent should say it cannot find it)

Ask the same question twice to see the **cache hit** indicator.

### Docker

```bash
docker build -t documind .
docker run --rm -p 8501:8501 --env-file .env documind
```

## Configuration

All settings come from environment variables (see [`.env.example`](.env.example)).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `mistral` | `mistral` or `groq` |
| `LLM_MODEL` | *(empty)* | Chat model name. Mistral falls back to `mistral-small-latest`; Groq falls back to `openai/gpt-oss-20b` |
| `MISTRAL_API_KEY` / `GROQ_API_KEY` | | Provider API keys |
| `EMBEDDING_BACKEND` | `auto` | `auto`, `sentence-transformers` or `hashing` (offline fallback) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `180` / `30` | Words per chunk / shared words between chunks |
| `TOP_K` | `5` | Passages returned per search |
| `CACHE_CAPACITY` | `128` | Entries in the query LRU cache |
| `MAX_AGENT_STEPS` | `5` | Tool-calling rounds before the agent must answer |
| `SEARCH_API_KEY` | | Optional [Tavily](https://tavily.com) key; enables `web_search` |

Model names are never hard-coded: check your provider's console for the names available to your account.

## How it works

1. **Ingest**: PDF/TXT → per-page text → sentence-aware overlapping chunks → embeddings. Each chunk keeps `{document, page}` for citations.
2. **Index**: chunks go into an inverted index (`dict[term, dict[chunk_id, tf]]`) and a normalised vector matrix.
3. **Retrieve**: BM25 and cosine rankings are merged with RRF; a size-*k* min-heap selects the top results in O(n log k); an LRU cache answers repeated queries in O(1).
4. **Agent**: the model receives tool schemas, calls `search_documents`, reads the passages, and writes a cited answer.

| Component | File | Complexity |
|---|---|---|
| LRU cache (hash map + doubly linked list) | `retrieval/lru_cache.py` | get/put O(1) |
| Min-heap and top-k | `retrieval/topk.py` | O(n log k) |
| Inverted index | `retrieval/inverted_index.py` | add O(L), lookup O(1) |
| BM25 | `retrieval/bm25.py` | O(sum of query-term postings) |
| Cosine vector search | `retrieval/vector_store.py` | O(n·d) + O(n log k) |
| Reciprocal rank fusion | `retrieval/hybrid.py` | O(m log m) |

## Project structure

```
app.py                      Streamlit UI
src/documind/
  config.py                 Settings from the environment
  ingestion/                loader, chunker, embedder, pipeline
  retrieval/                tokenizer, inverted index, BM25, vector store,
                            top-k heap, LRU cache, hybrid fusion, engine
  llm/                      LLMClient interface, Mistral and Groq clients
  agent/                    tools, prompts, tool-calling loop
  evaluation/               labelled questions, metrics, benchmark script
tests/                      pytest suite (LLM calls are mocked)
data/sample_docs/           demo documents
docs/benchmark_results.md   benchmark output
```

## Testing

```bash
pytest          # unit tests: data structures, chunker, engine, agent, LLM client
ruff check .    # lint
```

The agent and LLM-client tests use mocked responses, so the suite runs offline and needs no API key.

## Evaluation

```bash
python -m documind.evaluation.benchmark --output docs/benchmark_results.md
```

The script measures Recall@k and MRR for BM25 vs vector vs hybrid retrieval on 21 labelled questions, and compares the custom vector store with FAISS (`pip install faiss-cpu`) at several corpus sizes. Results: [docs/benchmark_results.md](docs/benchmark_results.md). Analysis: [docs/benchmark_analysis.md](docs/benchmark_analysis.md).

Headline findings (MiniLM embeddings, sample corpus):

- The custom vector store returns **identical top-10 results to FAISS** `IndexFlatIP`, but is roughly 5–10x slower because the top-k loop runs in Python.
- All retrieval modes reach Recall@1 = 1.00 on the small sample set, so it does not separate them; with the offline hashing embedder hybrid (0.95) beats vector-only (0.86). A harder, paraphrased evaluation set is the next step.

## Troubleshooting

| Problem | Fix |
|---|---|
| `MISTRAL_API_KEY is not set` | Create `.env` from `.env.example` and add the key, then restart the app. |
| Model not found | Provider model lists change. Set `LLM_MODEL` to a model your account lists, or leave it empty for the default. |
| `FileNotFoundError` while downloading the embedding model | A broken `SSL_CERT_FILE` is repaired automatically by the app. If a download still fails (proxy, offline), set `EMBEDDING_BACKEND=hashing`. |
| `ModuleNotFoundError: documind` when running scripts | Run from the project root with `$env:PYTHONPATH = "src"` (PowerShell) or `PYTHONPATH=src` (bash). The app and `pytest` set this up automatically. |
| PDF rejected: "no extractable text" | The PDF is scanned images. OCR is not supported; use a PDF with a text layer. |
| Slow first answer | The embedding model loads once per session; later questions are faster, and repeated ones come from the cache. |

## Limitations

- The in-memory index is rebuilt each session; nothing is persisted.
- Vector search is exact (O(n)), which is fine for thousands of chunks but not millions; FAISS/HNSW is the right tool at that scale.
- Scanned PDFs without a text layer are rejected (no OCR).
- The offline `hashing` embedder only captures word overlap, not meaning; use `sentence-transformers` for real semantic search.
- The "I don't know" behaviour depends on the model following the system prompt.

## Future work

- Cross-encoder re-ranking
- Persistent index storage
- Multi-document comparison tools
- Streaming responses
- Stronger prompt-injection defences for uploaded content

## Authors

- **Aman Khan** ([@Amankhan0087](https://github.com/Amankhan0087)), designed and developed the project
- **Shahzaib Ansari** ([@shahzaibansari5670-jpg](https://github.com/shahzaibansari5670-jpg)), team member
