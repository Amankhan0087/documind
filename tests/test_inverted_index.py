import pytest

from documind.retrieval.inverted_index import InvertedIndex
from documind.retrieval.tokenizer import tokenize


def test_postings_and_stats():
    index = InvertedIndex()
    index.add_document(0, ["heap", "tree", "heap"])
    index.add_document(1, ["tree", "graph"])
    assert index.postings("heap") == {0: 2}
    assert index.postings("tree") == {0: 1, 1: 1}
    assert index.postings("nothing") == {}
    assert index.doc_freq("tree") == 2
    assert index.num_docs == 2
    assert index.doc_length(0) == 3
    assert index.avg_doc_length == pytest.approx(2.5)


def test_duplicate_id_rejected():
    index = InvertedIndex()
    index.add_document(0, ["a"])
    with pytest.raises(ValueError):
        index.add_document(0, ["b"])


def test_clear():
    index = InvertedIndex()
    index.add_document(0, ["a"])
    index.clear()
    assert index.num_docs == 0
    assert index.postings("a") == {}


def test_tokenizer_drops_stopwords_and_strips_plurals():
    assert tokenize("The heaps and the Trees!") == ["heap", "tree"]
    assert tokenize("Queries") == ["query"]
    assert tokenize("class") == ["class"]
