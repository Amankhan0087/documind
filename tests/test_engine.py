import threading

import pytest

from documind.ingestion.embedder import BackgroundEmbedder, HashingEmbedder
from documind.ingestion.loader import DocumentLoadError, load_document, load_text
from documind.ingestion.pipeline import ingest_bytes
from documind.retrieval.engine import RetrievalEngine

DOC = (
    b"A min-heap keeps the smallest element at the root and supports priority queues.\n"
    b"[[page]]\n"
    b"Dijkstra finds shortest paths in a weighted graph using a priority queue.\n"
    b"[[page]]\n"
    b"A trie stores strings character by character for fast prefix search."
)


@pytest.fixture
def engine():
    eng = RetrievalEngine(HashingEmbedder(), cache_capacity=8)
    ingest_bytes(eng, "notes.txt", DOC, chunk_size=50, overlap=5)
    return eng


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_modes_find_the_right_page(engine, mode):
    outcome = engine.search("prefix search with a trie", k=2, mode=mode)
    top = outcome.results[0].chunk
    assert (top.doc_name, top.page) == ("notes.txt", 3)


def test_repeated_query_hits_cache(engine):
    first = engine.search("shortest path graph", k=3)
    second = engine.search("  Shortest   PATH graph ", k=3)
    assert not first.cache_hit
    assert second.cache_hit
    assert [r.chunk.id for r in first.results] == [r.chunk.id for r in second.results]


def test_cache_invalidated_when_index_changes(engine):
    engine.search("heap", k=3)
    ingest_bytes(engine, "more.txt", b"Another heap note about heap sort.", 50, 5)
    assert not engine.search("heap", k=3).cache_hit


def test_duplicate_upload_is_ignored(engine):
    before = len(engine)
    result = ingest_bytes(engine, "copy.txt", DOC, 50, 5)
    assert result.status == "duplicate"
    assert len(engine) == before


def test_empty_engine_and_blank_query():
    eng = RetrievalEngine(HashingEmbedder())
    assert eng.search("anything").results == []
    eng.add_chunks("a.txt", [(1, "some text")])
    assert eng.search("   ").results == []


def test_documents_and_clear(engine):
    assert engine.documents() == {"notes.txt": 3}
    assert len(engine.chunks_for_document("NOTES.txt")) == 3
    engine.clear()
    assert len(engine) == 0


def test_loader_pages_and_errors():
    pages = load_text("n.txt", DOC)
    assert [p.page for p in pages] == [1, 2, 3]
    with pytest.raises(DocumentLoadError):
        load_text("empty.txt", b"   ")
    with pytest.raises(DocumentLoadError):
        load_document("file.docx", b"x")
    with pytest.raises(DocumentLoadError):
        load_document("broken.pdf", b"not a pdf")


def test_background_embedder_does_not_block_engine_creation():
    release = threading.Event()

    def slow_factory():
        release.wait(5)
        return HashingEmbedder()

    embedder = BackgroundEmbedder(slow_factory)
    eng = RetrievalEngine(embedder)  # must return while the model is still loading
    assert not embedder.ready
    assert eng.search("anything").results == []
    release.set()
    eng.add_chunks("a.txt", [(1, "a heap is a tree")])
    assert embedder.ready and embedder.name == "hashing"
    assert eng.search("heap").results


def test_background_embedder_reports_load_failure():
    def broken():
        raise OSError("no model")

    with pytest.raises(RuntimeError, match="no model"):
        BackgroundEmbedder(broken).embed(["x"])
