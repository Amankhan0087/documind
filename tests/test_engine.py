import pytest

from documind.ingestion.embedder import HashingEmbedder
from documind.ingestion.loader import DocumentLoadError, load_document, load_text
from documind.ingestion.pipeline import ingest_bytes
from documind.retrieval.engine import RetrievalEngine

DOC = (
    "A min-heap keeps the smallest element at the root and supports priority queues.\n"
    "[[page]]\n"
    "Dijkstra finds shortest paths in a weighted graph using a priority queue.\n"
    "[[page]]\n"
    "A trie stores strings character by character for fast prefix search."
).encode()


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
