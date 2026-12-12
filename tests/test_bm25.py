import pytest

from documind.retrieval.bm25 import BM25
from documind.retrieval.inverted_index import InvertedIndex


def _index():
    index = InvertedIndex()
    index.add_document(0, ["heap", "heap", "priority", "queue"])
    index.add_document(1, ["tree", "search", "balanced"])
    index.add_document(2, ["graph", "search", "queue"])
    return index


def test_matching_document_ranks_first():
    bm25 = BM25(_index())
    ranked = bm25.search(["heap"], 3)
    assert [doc for doc, _ in ranked] == [0]


def test_more_matching_terms_rank_higher():
    bm25 = BM25(_index())
    ranked = bm25.search(["graph", "search", "queue"], 3)
    assert ranked[0][0] == 2


def test_rare_terms_get_higher_idf():
    bm25 = BM25(_index())
    assert bm25.idf("heap") > bm25.idf("search")


def test_unknown_query_returns_nothing():
    assert BM25(_index()).search(["zzz"], 5) == []


def test_repeated_query_terms_count_once():
    bm25 = BM25(_index())
    assert bm25.score(["heap", "heap"]) == bm25.score(["heap"])


def test_invalid_parameters():
    with pytest.raises(ValueError):
        BM25(_index(), b=1.5)
